import argparse
import json
import logging
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image as PILImage
from tqdm import tqdm

import corrector_views
import frame_selection
from corrector import TrackingVerifier
from detector.closed_loop_detector import ABSENCE_W, ClosedLoopDetector, SelfCheckProbe, restore_tracker
from detector.failure_trigger import FailureTrigger
from sam3_tracker import (
    FrameRecord,
    SequenceResult,
    apply_vlm_correction,
    apply_vlm_negative_prompt,
    build_tracker,
    get_gt_frame_indices_sav,
    iou,
    load_frame_paths,
    load_sav_annotations,
    load_vos_annotations,
    make_sav_mask_loader,
    make_vos_mask_loader,
    mask_quality_signals,
    objectness,
    pred_to_bbox,
    save_masks_sav_format,
    save_sequence_masks,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
logger = logging.getLogger(__name__)

OBJECTNESS_THRESHOLD = 0.0
EVERY_FRAME_ANNOTATED = ("lvos", "secvos", "cutvos")
SIZE_HISTORY = 300
SFD_POLL_FRAMES = {"sav": 12, "lvos": 3, "secvos": 3, "cutvos": 3}

# Reference thresholds of the per-call gate-score record; they never block a correction.
GATE_REF_IDENTITY_THR = 0.627
GATE_REF_SIZE_LO = 0.5
GATE_REF_SIZE_HI = 2.0
GATE_REF_SIZE_MIN_HISTORY = 3
GATE_REF_SIZE_WINDOW = 10
GATE_REF_SHORT_SIDE = 80.0
GATE_REF_VIS_LOGPROB = -0.009
GATE_REF_EFF_IOU = 0.7

GATE_SCORE_KEYS = (
    "identity_would_block",
    "size_would_block",
    "short_side_would_block",
    "vis_logprob_would_block",
    "verdict_logprob_would_block",
    "neg_prompt_eff_iou_would_block",
    "assessor_eff_iou_would_shortcircuit",
)


def _eff_iou_score(inference_state, obj_scores, frame_idx: int, obj_idx: int) -> Optional[float]:
    """max(2 * sigmoid(object score) - 1, 0) times the decoder's predicted IoU."""
    if obj_scores is None:
        return None
    output_dict = inference_state.get("output_dict", {})
    consolidated = inference_state.get("consolidated_frame_inds", {})
    if frame_idx in consolidated.get("cond_frame_outputs", set()):
        storage_key = "cond_frame_outputs"
    else:
        storage_key = "non_cond_frame_outputs"
    current_out = output_dict.get(storage_key, {}).get(frame_idx)
    if current_out is None or "iou_score" not in current_out:
        return None
    if isinstance(obj_scores, torch.Tensor):
        score_t = obj_scores.flatten()[obj_idx]
    else:
        score_t = torch.tensor(float(obj_scores[obj_idx]) if hasattr(obj_scores, "__getitem__") else float(obj_scores))
    object_score_norm = (score_t.sigmoid() * 2 - 1).clamp(min=0)
    iou_score = current_out["iou_score"].float().flatten()[obj_idx]
    return float((object_score_norm * iou_score).item())


def _bbox_area(bbox) -> int:
    if bbox is None or len(bbox) != 4:
        return 0
    return int(max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1]))


def _short_side_block(bbox, min_short_side: float):
    if bbox is None or len(bbox) != 4:
        return False, None
    ss = min(max(0, bbox[2] - bbox[0]), max(0, bbox[3] - bbox[1]))
    return ss < min_short_side, ss


def _size_gate_block(bbox, history, lo: float, hi: float, min_history: int, window: int):
    if bbox is None:
        return False, None
    cb_area = _bbox_area(bbox)
    if cb_area <= 0:
        return False, None
    valid = [a for a in history[-SIZE_HISTORY:] if a > 0]
    if len(valid) < min_history:
        return False, None
    median_area = float(np.median(valid[-window:]))
    if median_area <= 0:
        return False, None
    ratio = cb_area / median_area
    return (ratio < lo or ratio > hi), ratio


def _pooled_memory(maskmem, bin_mask):
    m = bin_mask.flatten()
    if m.sum() == 0:
        return None
    return maskmem.float().flatten(2)[0][:, m].mean(dim=1)


def _clone_state(d):
    if isinstance(d, OrderedDict):
        return OrderedDict((k, _clone_state(v)) for k, v in d.items())
    if isinstance(d, dict):
        return {k: _clone_state(v) for k, v in d.items()}
    if isinstance(d, set):
        return set(d)
    return d


def _future_masks(tracker, inference_state, obj_id, query_frame, target_frames, video_w, video_h):
    """Tracker predictions after the query frame, from a copy of the inference state."""
    want = set(int(tf) for tf in target_frames)
    out = {tf: (None, None, float("nan")) for tf in want}
    if not want:
        return out
    last = max(want)
    clone = _clone_state(inference_state)
    for fidx, obj_ids, _, video_res, obj_scores in tracker.propagate_in_video(
        clone,
        start_frame_idx=query_frame + 1,
        max_frame_num_to_track=(last - query_frame - 1),
        reverse=False,
        propagate_preflight=False,
        tqdm_disable=True,
    ):
        if fidx not in want:
            continue
        oil = [int(x) for x in obj_ids]
        if obj_id not in oil:
            continue
        oi = oil.index(obj_id)
        p_logit = objectness(obj_scores, oi)
        raw_m = (video_res[oi, 0] if video_res.ndim == 4 else video_res[oi]).cpu().numpy()
        if raw_m.shape != (video_h, video_w):
            raw_m = cv2.resize(raw_m.astype(np.float32), (video_w, video_h), interpolation=cv2.INTER_LINEAR)
        bin_m = (raw_m > 0).astype(np.uint8)
        p_bbox = None
        if bin_m.any() and p_logit > OBJECTNESS_THRESHOLD:
            ys, xs = np.nonzero(bin_m)
            p_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        else:
            bin_m = None
        out[fidx] = (p_bbox, bin_m, p_logit)
        if fidx == last:
            break
    del clone
    return out


def _eff_iou_ref_thr(flag_value):
    if flag_value is None:
        return GATE_REF_EFF_IOU, "banked_constant_flag_none"
    if flag_value > 1.0:
        return GATE_REF_EFF_IOU, "banked_constant_flag_disabled"
    return float(flag_value), "flag"


def _mean_or_none(rounds, key):
    vals = [r.get(key) for r in (rounds or []) if r.get(key) is not None]
    return (sum(vals) / len(vals)) if vals else None


def _record_gate_scores(rec, args, proposal_bbox, sam3_bbox, logprob_rounds, area_history, correction_visible, eff_iou):
    """Scores of the corrector proposal under reference gates (recorded only)."""
    if proposal_bbox is not None and sam3_bbox is not None:
        rec.iou_corrector_vs_sam3 = float(iou(proposal_bbox, sam3_bbox))
    elif proposal_bbox is not None:
        rec.iou_corrector_vs_sam3 = 0.0
    isim = getattr(rec, "identity_sim", None)
    rec.identity_would_block = None if isim is None else bool(isim < GATE_REF_IDENTITY_THR)
    sblock, sratio = _size_gate_block(
        proposal_bbox, area_history, GATE_REF_SIZE_LO, GATE_REF_SIZE_HI, GATE_REF_SIZE_MIN_HISTORY, GATE_REF_SIZE_WINDOW
    )
    if getattr(rec, "size_gate_ratio", None) is None and sratio is not None:
        rec.size_gate_ratio = float(sratio)
    rec.size_would_block = None if sratio is None else bool(sblock)
    ssblock, ssval = _short_side_block(proposal_bbox, GATE_REF_SHORT_SIDE)
    if getattr(rec, "short_side_val", None) is None and ssval is not None:
        rec.short_side_val = float(ssval)
    rec.short_side_would_block = None if ssval is None else bool(ssblock)
    vis = _mean_or_none(logprob_rounds, "vis_token_logprob")
    if getattr(rec, "corrector_vis_logprob", None) is None and vis is not None:
        rec.corrector_vis_logprob = vis
    rec.vis_logprob_would_block = None if vis is None else bool(vis < GATE_REF_VIS_LOGPROB)
    vd = _mean_or_none(logprob_rounds, "verdict_mean_logprob")
    if getattr(rec, "corrector_verdict_logprob", None) is None and vd is not None:
        rec.corrector_verdict_logprob = vd
    rec.corrector_box_logprob = _mean_or_none(logprob_rounds, "box_mean_logprob")
    rec.corrector_visible_logprob = _mean_or_none(logprob_rounds, "visible_mean_logprob")
    vthr = args.corrector_verdict_logprob_min
    rec.verdict_logprob_would_block = None if (vthr is None or vd is None) else bool(vd < vthr)
    if correction_visible is False:
        nthr_used, nthr_src = _eff_iou_ref_thr(args.neg_prompt_max_eff_iou)
        rec.neg_prompt_eff_iou = None if eff_iou is None else float(eff_iou)
        rec.neg_prompt_eff_iou_thr_used = float(nthr_used)
        rec.neg_prompt_eff_iou_thr_source = nthr_src
        rec.neg_prompt_eff_iou_would_block = None if eff_iou is None else bool(eff_iou > nthr_used)


def eval_sequence(tracker, corrector, frame_paths, gt, obj_id, seq_id, args, init_mask_fn) -> Optional[SequenceResult]:
    """Track one object from its first annotated frame; the failure detector decides when the corrector is called."""
    every_frame_annotated = args.dataset in EVERY_FRAME_ANNOTATED

    init_frame, init_bbox = None, None
    for fidx in sorted(gt.keys()):
        bbox = gt[fidx].get(obj_id)
        if bbox is not None:
            init_frame, init_bbox = fidx, bbox
            break
    if init_frame is None:
        logger.warning(f"  obj {obj_id}: no annotated frame, skipping")
        return None

    try:
        inference_state = tracker.init_state(
            video_path=str(Path(frame_paths[0]).parent), offload_video_to_cpu=True, offload_state_to_cpu=False
        )
    except Exception as e:
        logger.error(f"  tracker.init_state failed: {e}")
        return None

    video_h = inference_state["video_height"]
    video_w = inference_state["video_width"]

    seed_mask = None
    raw = init_mask_fn(init_frame, obj_id)
    if raw is not None:
        if raw.shape != (video_h, video_w):
            raw = cv2.resize(raw.astype(np.uint8), (video_w, video_h), interpolation=cv2.INTER_NEAREST)
        seed_mask = raw.astype(np.float32)
    if seed_mask is None:
        x1, y1, x2, y2 = [max(0, v) for v in init_bbox]
        norm_box = torch.tensor(
            [x1 / video_w, y1 / video_h, min(x2 + 1, video_w) / video_w, min(y2 + 1, video_h) / video_h],
            dtype=torch.float32,
        )
        tracker.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=init_frame,
            obj_id=obj_id,
            box=norm_box,
            rel_coordinates=True,
            clear_old_points=True,
            use_prev_mem_frame=False,
        )
    else:
        tracker.add_new_mask(
            inference_state=inference_state, frame_idx=init_frame, obj_id=obj_id, mask=torch.from_numpy(seed_mask)
        )

    num_frames = len(frame_paths)
    result = SequenceResult(sequence_id="", obj_id=obj_id)
    pred_masks: Dict[int, np.ndarray] = {}
    recorded_frames: set = set()

    # The first two annotated frames; only the first one (the initial frame) is shown to the corrector.
    exemplar_paths: List[str] = []
    exemplar_bboxes: List[List[int]] = []
    exemplar_fidxs: List[int] = []
    for fidx in sorted(gt.keys()):
        gt_box = gt[fidx].get(obj_id)
        if gt_box is not None and fidx < num_frames:
            exemplar_paths.append(frame_paths[fidx])
            exemplar_bboxes.append(gt_box)
            exemplar_fidxs.append(fidx)
            if len(exemplar_paths) >= 2:
                break

    ex_norm_min_side = None
    if exemplar_bboxes:
        eb = exemplar_bboxes[0]
        ex1 = int(round(eb[0] * 1000 / video_w))
        ex2 = int(round(eb[2] * 1000 / video_w))
        ey1 = int(round(eb[1] * 1000 / video_h))
        ey2 = int(round(eb[3] * 1000 / video_h))
        ex_norm_min_side = min(ex2 - ex1, ey2 - ey1)
    result.exemplar_norm_min_side = ex_norm_min_side

    window = frame_selection.exemplar_window(args.dataset)
    grid = frame_selection.dataset_grid(args.dataset)
    seed_desc = (
        frame_selection.mask_desc((seed_mask > 0).astype(np.uint8), video_w, video_h) if seed_mask is not None else None
    )
    seed_area_panel = seed_desc["area_panel"] if seed_desc is not None else None
    exemplar_cands: Dict[int, tuple] = {}
    first_commit = None
    ctx_frames: Dict[int, dict] = {}

    buffer: List[int] = []
    frames_since_reappearance = 10**9

    det = ClosedLoopDetector(absence_w=ABSENCE_W)
    sfd = FailureTrigger(
        commission="C1", absence="A2", wait_frames=args.sfd_wait_frames, poll_frames=args.sfd_poll_frames
    )
    result.sfd_events = []
    probe = SelfCheckProbe(
        tracker=tracker,
        inference_state=inference_state,
        anchor_frame=init_frame,
        prompt_mask=(np.asarray(seed_mask) > 0) if seed_mask is not None else None,
        num_frames=num_frames,
    )
    anchor_memvec = None
    det_pending = False
    det_reason = None
    sfd_fire_fidx = None
    sfd_fire_rule = None

    was_occluded = False
    occluded_frames = 0
    prev_bin_mask: Optional[np.ndarray] = None
    sam3_bbox_area_history: List[int] = []

    start_frame = int(init_frame)
    while start_frame < num_frames:
        correction_pending = None

        for frame_idx, obj_ids, _, video_res_masks, obj_scores in tracker.propagate_in_video(
            inference_state,
            start_frame_idx=start_frame,
            max_frame_num_to_track=num_frames,
            reverse=False,
            propagate_preflight=True,
        ):
            obj_id_list = [int(x) for x in obj_ids]
            if obj_id not in obj_id_list:
                start_frame = frame_idx + 1
                continue
            oi = obj_id_list.index(obj_id)

            logit = objectness(obj_scores, oi)
            eff_iou = _eff_iou_score(inference_state, obj_scores, frame_idx, oi)
            sam3_bbox = pred_to_bbox(video_res_masks, oi, video_h, video_w) if logit > OBJECTNESS_THRESHOLD else None
            gt_bbox = gt.get(frame_idx, {}).get(obj_id)
            if sam3_bbox is not None:
                bx_area = _bbox_area(sam3_bbox)
                if bx_area > 0:
                    sam3_bbox_area_history.append(bx_area)
                    if len(sam3_bbox_area_history) > SIZE_HISTORY:
                        del sam3_bbox_area_history[:-SIZE_HISTORY]

            mask_logit_mean = float("nan")
            mask_logit_margin = float("nan")
            mask_logit_global_max = float("nan")
            n_components = -1
            pred_mask_area = 0
            boundary_entropy = float("nan")
            energy_separation = float("nan")
            temporal_mask_iou = float("nan")
            bin_m: Optional[np.ndarray] = None

            if video_res_masks is not None:
                raw_m = (video_res_masks[oi, 0] if video_res_masks.ndim == 4 else video_res_masks[oi]).cpu().numpy()
                if raw_m.shape != (video_h, video_w):
                    raw_m = cv2.resize(raw_m.astype(np.float32), (video_w, video_h), interpolation=cv2.INTER_LINEAR)
                bin_m = (raw_m > 0).astype(np.uint8)
                pred_masks[frame_idx] = bin_m
                pred_mask_area = int(bin_m.sum())
                try:
                    mask_logit_global_max = float(raw_m.max())
                except Exception:
                    mask_logit_global_max = float("nan")
                if pred_mask_area > 0:
                    pos = raw_m[bin_m > 0]
                    mask_logit_mean = float(pos.mean())
                    mask_logit_margin = float(pos.min())
                    try:
                        n_components = int(cv2.connectedComponents(bin_m, connectivity=8)[0]) - 1
                    except Exception:
                        n_components = -1
                    try:
                        energy_separation, boundary_entropy = mask_quality_signals(raw_m, bin_m)
                    except Exception:
                        boundary_entropy = float("nan")
                        energy_separation = float("nan")
                if pred_mask_area > 0 and prev_bin_mask is not None and prev_bin_mask.shape == bin_m.shape:
                    inter = int(np.logical_and(bin_m, prev_bin_mask).sum())
                    union = int(np.logical_or(bin_m, prev_bin_mask).sum())
                    if union > 0:
                        temporal_mask_iou = float(inter) / float(union)
            prev_bin_mask = bin_m if (bin_m is not None and bin_m.sum() > 0) else None
            if frame_idx >= init_frame and frame_idx % grid == 0:
                ctx_frames[frame_idx] = frame_selection.frame_record(frame_idx, bin_m, eff_iou)
            if frame_selection.in_exemplar_window(frame_idx, init_frame, args.dataset):
                r = frame_selection.frame_record(frame_idx, bin_m, eff_iou)
                exemplar_cands[frame_idx] = (
                    (frame_selection.mask_desc(bin_m, video_w, video_h) if r["has_prediction"] else None),
                    r["eff_iou_score"],
                    r["has_prediction"],
                )

            rec = FrameRecord(
                frame_idx=frame_idx,
                sam3_bbox=sam3_bbox,
                vlm_bbox=sam3_bbox,
                gt_bbox=gt_bbox,
                frame_annotated=(every_frame_annotated or obj_id in gt.get(frame_idx, {})),
                objectness=logit,
            )
            rec.eff_iou = float(eff_iou) if eff_iou is not None else float("nan")
            rec.mask_logit_mean = mask_logit_mean
            rec.mask_logit_margin = mask_logit_margin
            rec.mask_logit_global_max = mask_logit_global_max
            rec.n_components = n_components
            rec.boundary_entropy = boundary_entropy
            rec.energy_separation = energy_separation
            rec._pred_mask_area = pred_mask_area
            rec.temporal_mask_iou = temporal_mask_iou

            # Failure detector: evidence s1 and self-checks on frames with a mask.
            det_s1 = 0.0
            det_rec = {"pred_area": 0}
            if pred_mask_area > 0:
                obj_n = float(1.0 / (1.0 + np.exp(-float(logit))))
                mid_cos = None
                output_dict = inference_state.get("output_dict", {})
                cons = inference_state.get("consolidated_frame_inds", {})
                sk = (
                    "cond_frame_outputs"
                    if frame_idx in cons.get("cond_frame_outputs", set())
                    else "non_cond_frame_outputs"
                )
                cur = output_dict.get(sk, {}).get(frame_idx)
                if cur is not None and bin_m is not None and bin_m.sum() > 0:
                    mm = cur.get("maskmem_features")
                    if mm is not None:
                        try:
                            mm_c = mm.cuda().float()
                            m_small = (
                                torch.nn.functional.interpolate(
                                    torch.from_numpy(bin_m[None, None].astype(np.float32)),
                                    size=mm_c.shape[-2:],
                                    mode="nearest",
                                )[0, 0]
                                .bool()
                                .cuda()
                            )
                            pv = _pooled_memory(mm_c, m_small)
                            if anchor_memvec is None and pv is not None:
                                anchor_memvec = pv.clone()
                            if pv is not None and anchor_memvec is not None:
                                mid_cos = float(
                                    torch.nn.functional.cosine_similarity(
                                        pv.unsqueeze(0), anchor_memvec.unsqueeze(0), dim=1
                                    )[0]
                                )
                        except Exception:
                            mid_cos = None
                bank_eff = None
                if getattr(tracker, "use_memory_selection", False):
                    try:
                        valid = tracker.frame_filter(
                            output_dict, False, frame_idx, num_frames, tracker.memory_temporal_stride_for_eval
                        )
                        slots = list(valid[-(tracker.num_maskmem - 1) :]) if valid else []
                        effs = []
                        for t in slots:
                            o = output_dict.get("non_cond_frame_outputs", {}).get(t)
                            if o is not None and o.get("eff_iou_score") is not None:
                                es = o["eff_iou_score"]
                                effs.append(float(es.item() if hasattr(es, "item") else es))
                        bank_eff = float(np.mean(effs)) if effs else None
                    except Exception:
                        bank_eff = None
                vals = []
                if eff_iou is not None and not np.isnan(float(eff_iou)):
                    vals.append(1.0 - float(eff_iou))
                vals.append(1.0 - obj_n)
                if mid_cos is not None:
                    vals.append(1.0 - mid_cos)
                if bank_eff is not None:
                    vals.append(1.0 - bank_eff)
                det_s1 = float(np.mean(vals)) if vals else 0.0

                probe.snapshot_main()
                s2sig = probe.compute(fidx=frame_idx, pred_bin=bin_m, objness=float(logit), cur=cur)
                det_rec = {
                    "eff_iou": (None if eff_iou is None or not np.isfinite(float(eff_iou)) else float(eff_iou)),
                    "objectness_n": obj_n,
                    "objectness_logit": float(logit),
                    "mid_cos_anchor": mid_cos,
                    "bank_eff_mean": bank_eff,
                    "pred_area": pred_mask_area,
                }
                det_rec.update(s2sig)

            verdict = det.step(frame_idx, det_rec)
            sfd_obj = float(logit) if sfd.is_poll_frame(pred_mask_area) else None
            sfd_out = sfd.step(
                frame_idx,
                pred_mask_area,
                (det_s1 if pred_mask_area > 0 else None),
                verdict == "layer1_commission",
                None,
                sfd_obj,
            )
            rec._sfd = {
                "sfd_rule": sfd_out["fire"],
                "sfd_s1": (det_s1 if pred_mask_area > 0 else None),
                "sfd_confirm": sfd_out["confirm"],
                "sfd_swallowed": sfd_out["swallowed"],
                "sfd_wait_check": sfd_out["wait_check"],
                "sfd_scheduled": sfd_out["scheduled"],
                "sfd_poll": sfd_out["poll"],
                "sfd_ptr_cos": None,
                "sfd_objectness_logit": sfd_obj,
                "sfd_missing_signal": sfd_out["missing_signal"],
                "sfd_l1_verdict": verdict,
            }
            if sfd_out["fire"] is not None:
                if det_pending:
                    logger.info(f"  f{frame_idx}: {sfd_out['fire']} replaces the pending call from f{sfd_fire_fidx}")
                det_reason = "detector_commission" if sfd_out["channel"] == "commission" else "detector_absence"
                det_pending = True
                sfd_fire_fidx = frame_idx
                sfd_fire_rule = sfd_out["fire"]
                result.sfd_events.append((frame_idx, sfd_out["fire"]))

            if frame_idx in recorded_frames:
                start_frame = frame_idx + 1
                continue

            if frame_idx % args.frame_stride == 0 and sam3_bbox is not None and frame_idx not in exemplar_fidxs:
                buffer.append(frame_idx)

            is_occluded = logit <= OBJECTNESS_THRESHOLD
            occluded_frames = occluded_frames + 1 if is_occluded else 0
            if was_occluded and not is_occluded:
                frames_since_reappearance = 0
            else:
                frames_since_reappearance += 1
            rec._is_occluded = bool(is_occluded)
            rec._occluded_frames = int(occluded_frames)
            rec._frames_since_reappearance = int(frames_since_reappearance)

            trigger_vlm = False
            trigger_reason = None
            if det_pending:
                det_pending = False
                trigger_vlm = True
                trigger_reason = det_reason
                det_reason = None
                if sfd_fire_fidx is not None:
                    channel = "detector_commission" if sfd_fire_rule in ("C1", "C2") else "detector_absence"
                    if trigger_reason == channel:
                        rec._sfd_latency = int(frame_idx - sfd_fire_fidx)
                        rec._sfd_fire_rule = sfd_fire_rule
                        rec._sfd_fire_fidx = int(sfd_fire_fidx)
                    sfd_fire_fidx = None
                    sfd_fire_rule = None

            if trigger_vlm:
                thr_used, thr_src = _eff_iou_ref_thr(args.assessor_max_eff_iou)
                rec.assessor_eff_iou_thr_used = float(thr_used)
                rec.assessor_eff_iou_thr_source = thr_src
                rec.assessor_eff_iou_would_shortcircuit = None if eff_iou is None else bool(eff_iou > thr_used)
                rec.trigger_reason_proposed = trigger_reason

            has_history = len(exemplar_paths) > 0 and (
                len(buffer) >= 2 or (trigger_reason == "detector_absence" and len(buffer) >= 1)
            )
            if trigger_vlm and not has_history:
                logger.info(f"  f{frame_idx}: {trigger_reason} dropped (too little tracking history)")

            if trigger_vlm and has_history:
                query_idx = frame_idx
                query_sam3 = sam3_bbox
                n_ex = min(1, len(exemplar_paths))
                ex_b = exemplar_bboxes[:n_ex]
                ex_f = exemplar_fidxs[:n_ex]
                ex_frames = [PILImage.open(p).convert("RGB") for p in exemplar_paths[:n_ex]]
                query_pil = PILImage.open(frame_paths[query_idx]).convert("RGB")

                # Exemplar: the largest clean tracked view shortly after the initial frame, else the initial frame.
                ex_src, ex_t, _ = frame_selection.pick_exemplar(
                    init_frame, seed_desc, exemplar_cands, query_idx, first_commit, args.dataset
                )
                ex_box = None
                if ex_src == "sam3":
                    ex_box = frame_selection.frame_record(ex_t, pred_masks[ex_t], None)["pred_bbox"]
                    assert ex_box is not None, (seq_id, obj_id, ex_t)

                ann_set = set(ctx_frames.keys()) | {init_frame}
                ctx_fidxs, dense_n_new, dense_n_dropped, ctx_info = frame_selection.select_context(
                    ctx_frames, query_idx, ex_t, init_frame, args.dataset, ann_set
                )
                ctx_boxes = [ctx_frames[fi]["pred_bbox"] if ctx_frames.get(fi) else None for fi in ctx_fidxs]
                cor_ctx_frames = ex_frames + [PILImage.open(frame_paths[fi]).convert("RGB") for fi in ctx_fidxs]
                cor_ctx_bboxes = list(ex_b) + ctx_boxes
                cor_fidxs = list(ex_f) + list(ctx_fidxs) + [query_idx]
                rec._context_selection = {
                    "selector": "fps1c32",
                    "fidxs": list(ctx_fidxs),
                    "n_pool": ctx_info.get("n_cand"),
                    "n_selected": len(ctx_fidxs),
                    "exemplar_excluded": int(ex_t),
                    "ctx_log": ctx_info,
                }
                if dense_n_new > 0 or dense_n_dropped > 0:
                    rec._dense_recent = {"n_new": dense_n_new, "n_dropped": dense_n_dropped}

                assert ex_f, (seq_id, obj_id)
                if ex_src == "sam3":
                    cor_ctx_frames = [PILImage.open(frame_paths[ex_t]).convert("RGB")] + list(cor_ctx_frames[1:])
                    cor_ctx_bboxes = [list(ex_box)] + list(cor_ctx_bboxes[1:])
                    cor_fidxs = [ex_t] + list(cor_fidxs[1:])
                if ex_src == "seed_fallback" and seed_area_panel is not None:
                    relaxed = frame_selection.relaxed_exemplar(
                        ctx_frames, pred_masks, init_frame, seed_area_panel, query_idx, video_w, video_h, args.dataset
                    )
                    if relaxed is not None:
                        ex_src = "relaxed24"
                        ex_t = relaxed
                        ex_box = ctx_frames[relaxed]["pred_bbox"]
                        cor_ctx_frames = [PILImage.open(frame_paths[relaxed]).convert("RGB")] + list(cor_ctx_frames[1:])
                        cor_ctx_bboxes = [list(ex_box)] + list(cor_ctx_bboxes[1:])
                        cor_fidxs = [relaxed] + list(cor_fidxs[1:])
                rec._context_selection["v1_exemplar"] = {
                    "src": ex_src,
                    "t": int(ex_t),
                    "first_commit": first_commit,
                    "window": window,
                }

                rec.exemplar_norm_min_side = ex_norm_min_side
                rec.query_pred_area_px = _bbox_area(query_sam3) if query_sam3 else None
                rec.n_context_used = max(0, len(cor_fidxs) - 1 - len(ex_f))

                cor_query_mask = pred_masks.get(query_idx)
                cor_ctx_masks = [pred_masks.get(fi) for fi in cor_fidxs[:-1]]
                if seed_mask is not None:
                    cor_ctx_masks = [
                        (seed_mask if (i < len(ex_f) and fi == init_frame) else m)
                        for i, (fi, m) in enumerate(zip(cor_fidxs[:-1], cor_ctx_masks))
                    ]

                eb0 = cor_ctx_bboxes[0]
                rec.exemplar_min_side_render640 = round(min(eb0[2] - eb0[0], eb0[3] - eb0[1]) * (640.0 / video_w), 1)
                query_area = int(cor_query_mask.sum()) if cor_query_mask is not None else 0
                if query_area > 0:
                    rec.query_mask_area_frac = round(query_area / float(video_h * video_w), 6)

                rec.vlm_triggered = True
                verdict = "INCORRECT"
                corrector_called = False
                if query_sam3 is not None and eff_iou is not None and eff_iou > args.assessor_max_eff_iou:
                    verdict = "CORRECT"
                    rec._layer_vetos = ["eff_iou"]

                correction_bbox = None
                correction_visible = None
                rec._proposal_bbox = None
                logprob_rounds = []
                if verdict == "INCORRECT":
                    if len(cor_ctx_frames) - len(ex_f) < args.min_context:
                        rec._corr_skip_minctx = True
                        logger.info(
                            f"  f{query_idx}: corrector not called ({len(cor_ctx_frames) - len(ex_f)} context frames "
                            f"< {args.min_context})"
                        )
                    else:
                        corrector_called = True
                        rec._corrector_future_fidxs = []
                        targets = [
                            query_idx + o
                            for o in frame_selection.dense_offsets(args.dataset)
                            if query_idx + o < num_frames
                        ]
                        future_pils, future_fidxs, future_has_pred, future_bbox = [], [], [], []
                        if targets:
                            fut = _future_masks(tracker, inference_state, obj_id, query_idx, targets, video_w, video_h)
                            for fi in targets:
                                f_bbox, f_mask, _ = fut[fi]
                                f_arr = np.asarray(PILImage.open(frame_paths[fi]).convert("RGB"))
                                future_pils.append(corrector_views.future_panel(f_arr, f_mask, resize=1000))
                                future_has_pred.append(bool(f_mask is not None and f_mask.any()))
                                future_fidxs.append(fi)
                                future_bbox.append(list(f_bbox) if f_bbox else None)
                        rec._future_fidxs = future_fidxs
                        rec._future_bbox = future_bbox
                        rec._future_has_pred = future_has_pred
                        rec._query_has_pred = bool(cor_query_mask is not None and cor_query_mask.any())

                        corrector.set_call_identity(seq_id, obj_id, query_idx, "corr0")
                        closeups = None
                        ex_t0 = cor_fidxs[0]
                        if ex_t0 == init_frame:
                            ex_mask = (seed_mask > 0).astype(np.uint8) if seed_mask is not None else None
                        else:
                            ex_mask = pred_masks.get(ex_t0)
                        if ex_mask is not None and ex_mask.any():
                            ex_arr = np.asarray(PILImage.open(frame_paths[ex_t0]).convert("RGB"))
                            reg = corrector_views.closeup_region(
                                corrector_views.mask_box(ex_mask),
                                video_w,
                                video_h,
                                corrector_views.fed_scale(video_w, video_h),
                            )
                            closeups = [corrector_views.closeup(ex_arr, reg, ex_mask, corrector_views.GREEN)]

                        cr = corrector.verify(
                            context_frames=cor_ctx_frames,
                            context_bboxes=cor_ctx_bboxes,
                            query_frame=query_pil,
                            query_bbox=query_sam3,
                            video_frame_indices=cor_fidxs,
                            future_frames=future_pils or None,
                            future_frame_indices=future_fidxs or None,
                            future_has_pred=future_has_pred or None,
                            context_masks=cor_ctx_masks,
                            query_mask=cor_query_mask,
                            closeup_images=closeups,
                            dense_clause=dense_n_new > 0,
                            source_size=(int(video_w), int(video_h)),
                        )
                        correction_bbox = cr.predicted_bbox
                        correction_visible = cr.visible
                        rec._proposal_bbox = cr.predicted_bbox
                        rec._corrector_raw_output = cr.raw_output
                        rec._corrector_visible = cr.visible
                        rec._active_zoom = corrector.last_zoom
                        rec._corrector_verdict = cr.assessment
                        if str(cr.assessment or "").upper() != "INCORRECT":
                            correction_bbox = None
                            correction_visible = None
                            rec._verdict_gated = True
                        if cr.logprob_stats is not None:
                            logprob_rounds.append(dict(cr.logprob_stats))
                        if cr.abstained:
                            rec._abstained = True
                            correction_bbox = None
                            correction_visible = None

                    # Confidence-aware commitment: no commit when the verdict is not confident enough.
                    if args.corrector_verdict_logprob_min is not None and corrector_called:
                        vlps = [
                            r.get("verdict_mean_logprob")
                            for r in logprob_rounds
                            if r.get("verdict_mean_logprob") is not None
                        ]
                        if vlps:
                            mean_vlp = sum(vlps) / len(vlps)
                            rec.corrector_verdict_logprob = mean_vlp
                            if mean_vlp < args.corrector_verdict_logprob_min:
                                rec.verdict_logprob_gate_blocked = True
                                correction_bbox = None
                                correction_visible = None
                    if corrector_called:
                        _record_gate_scores(
                            rec,
                            args,
                            rec._proposal_bbox,
                            query_sam3,
                            logprob_rounds,
                            sam3_bbox_area_history,
                            correction_visible=correction_visible,
                            eff_iou=eff_iou,
                        )
                    if correction_bbox is not None:
                        corr_iou = iou(correction_bbox, query_sam3) if query_sam3 else 0.0
                        if corr_iou < args.correction_iou_threshold:
                            rec.vlm_bbox = correction_bbox
                            rec.vlm_corrected = True
                            correction_pending = (query_idx, correction_bbox)
                    elif correction_visible is False and query_sam3 is not None:
                        if eff_iou is not None and eff_iou > args.neg_prompt_max_eff_iou:
                            logger.info(f"  f{query_idx}: 'not visible' ignored (eff_iou {eff_iou:.3f})")
                        else:
                            rec.vlm_bbox = None
                            rec.vlm_corrected = True
                            correction_pending = (query_idx, None)
                    if corrector_called and logprob_rounds:
                        rec.corrector_logprob_stats = {
                            "rounds": logprob_rounds,
                            "n_rounds": len(logprob_rounds),
                            "recheck_accepted": False,
                        }

                rec._assessor_verdict = verdict
                rec.trigger_reason = trigger_reason
                rec._corrector_called = corrector_called
                rec._vote_verdicts = [verdict]
                rec._vote_logprobs = [None]

            was_occluded = is_occluded
            result.frames.append(rec)
            recorded_frames.add(frame_idx)
            start_frame = frame_idx + 1
            if correction_pending is not None:
                break

        if correction_pending is None:
            break
        corr_frame, corr_bbox = correction_pending
        if first_commit is None:
            first_commit = corr_frame
        ctx_frames = {fi: f for fi, f in ctx_frames.items() if fi < corr_frame}
        if corr_bbox is not None:
            apply_vlm_correction(tracker, inference_state, corr_frame, obj_id, corr_bbox, video_w, video_h)
        else:
            apply_vlm_negative_prompt(tracker, inference_state, corr_frame, obj_id, video_w, video_h)
        buffer = [fi for fi in buffer if fi < corr_frame]
        was_occluded = corr_bbox is None
        occluded_frames = 0
        det.reset()
        det_pending = False
        det_reason = None
        sfd.reset()
        sfd_fire_fidx = None
        sfd_fire_rule = None
        start_frame = corr_frame

    result.pred_masks = pred_masks
    probe.close()
    logger.info(f"  detector {det.stats()}, self-check errors {probe.n_errors}")
    result.sfd_stats = sfd.stats()
    result.sfd_config = sfd.config()
    logger.info(f"  trigger {result.sfd_stats}")
    return result


def _safe_float(x):
    if x is None:
        return None
    try:
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else v
    except Exception:
        return None


def _serialize_seq_result(res: SequenceResult) -> dict:
    corrector_calls = sum(1 for fr in res.frames if getattr(fr, "_corrector_called", False))
    corrector_abstentions = sum(1 for fr in res.frames if getattr(fr, "_abstained", False))
    obj_ex_nms = getattr(res, "exemplar_norm_min_side", None)
    called = [fr for fr in res.frames if getattr(fr, "_corrector_called", False)]
    n_below_500 = sum(
        1 for fr in called if getattr(fr, "query_pred_area_px", None) is not None and int(fr.query_pred_area_px) < 500
    )
    n_no_query_box = sum(1 for fr in called if getattr(fr, "query_pred_area_px", None) is None)
    entry = {
        "sequence_id": res.sequence_id,
        "obj_id": res.obj_id,
        "assessor_calls": res.vlm_calls,
        "corrector_calls": corrector_calls,
        "corrector_abstentions": corrector_abstentions,
        "corrections_applied": res.vlm_corrections,
        "exemplar_norm_min_side": obj_ex_nms,
        "init_exemplar_ge40": (None if obj_ex_nms is None else bool(obj_ex_nms >= 40)),
        "n_calls_below_500px": n_below_500,
        "n_calls_no_query_box": n_no_query_box,
        "n_calls_query_ge_500px": len(called) - n_below_500 - n_no_query_box,
        "n_skipped_min_context": sum(1 for fr in res.frames if getattr(fr, "_corr_skip_minctx", False)),
        "n_skipped_exemplar_below_floor": 0,
        "n_skipped_query_below_floor": 0,
        "n_skipped_query_area_below_floor": 0,
        "frames": [],
    }
    entry["sfd"] = {
        "stats": res.sfd_stats,
        "config": res.sfd_config,
        "events": [list(e) for e in res.sfd_events],
    }
    vlg_scored = sum(1 for fr in res.frames if getattr(fr, "corrector_verdict_logprob", None) is not None)
    vlg_blocked = sum(1 for fr in res.frames if getattr(fr, "verdict_logprob_gate_blocked", False))
    if vlg_scored or vlg_blocked:
        entry["verdict_logprob_gate"] = {"n_scored": vlg_scored, "n_blocked": vlg_blocked}
    gs = {}
    for k in GATE_SCORE_KEYS:
        scored = sum(1 for fr in res.frames if getattr(fr, k, None) is not None)
        would = sum(1 for fr in res.frames if getattr(fr, k, None) is True)
        if scored:
            gs[k] = {"n_scored": scored, "n_would_block": would}
    if gs:
        gs["n_corrector_calls"] = corrector_calls
        entry["gate_score_census"] = gs

    for fr in res.frames:
        fd = {
            "frame_idx": fr.frame_idx,
            "sam3_bbox": fr.sam3_bbox,
            "vlm_bbox": fr.vlm_bbox,
            "corrector_proposal_bbox": getattr(fr, "_proposal_bbox", None),
            "gt_bbox": fr.gt_bbox,
            "frame_annotated": fr.frame_annotated,
            "objectness": _safe_float(fr.objectness),
            "vlm_triggered": fr.vlm_triggered,
            "vlm_corrected": fr.vlm_corrected,
            "trigger_reason": fr.trigger_reason or None,
            "eff_iou": _safe_float(getattr(fr, "eff_iou", None)),
            "mask_logit_mean": _safe_float(getattr(fr, "mask_logit_mean", None)),
            "mask_logit_margin": _safe_float(getattr(fr, "mask_logit_margin", None)),
            "mask_logit_global_max": _safe_float(getattr(fr, "mask_logit_global_max", None)),
            "n_components": int(getattr(fr, "n_components", -1)),
            "boundary_entropy": _safe_float(getattr(fr, "boundary_entropy", None)),
            "energy_separation": _safe_float(getattr(fr, "energy_separation", None)),
            "temporal_mask_iou": _safe_float(getattr(fr, "temporal_mask_iou", None)),
            "pred_mask_area": int(getattr(fr, "_pred_mask_area", 0)),
            "is_occluded": bool(getattr(fr, "_is_occluded", False)),
            "occluded_frames": int(getattr(fr, "_occluded_frames", 0)),
            "frames_since_reappearance": int(getattr(fr, "_frames_since_reappearance", 0)),
        }
        if fr.vlm_triggered and hasattr(fr, "_assessor_verdict"):
            fd["assessor_verdict"] = fr._assessor_verdict
        for k, v in fr._sfd.items():
            fd[k] = _safe_float(v) if isinstance(v, float) else v
        if getattr(fr, "_sfd_latency", None) is not None:
            fd["sfd_latency"] = int(fr._sfd_latency)
            fd["sfd_fire_rule"] = fr._sfd_fire_rule
            fd["sfd_fire_fidx"] = int(fr._sfd_fire_fidx)
        if getattr(fr, "_layer_vetos", None):
            fd["layer_vetos"] = list(fr._layer_vetos)
        if hasattr(fr, "_vote_verdicts"):
            fd["vote_verdicts"] = list(fr._vote_verdicts)
        if hasattr(fr, "_vote_logprobs"):
            fd["vote_logprobs"] = [
                ({k: _safe_float(v) for k, v in lp.items()} if isinstance(lp, dict) else None)
                for lp in fr._vote_logprobs
            ]
            fd["corrector_called"] = getattr(fr, "_corrector_called", False)
        if getattr(fr, "exemplar_norm_min_side", None) is not None:
            fd["exemplar_norm_min_side"] = int(fr.exemplar_norm_min_side)
        if getattr(fr, "query_pred_area_px", None) is not None:
            fd["query_pred_area_px"] = int(fr.query_pred_area_px)
        if getattr(fr, "n_context_used", None) is not None:
            fd["n_context_used"] = int(fr.n_context_used)
        if getattr(fr, "_context_selection", None) is not None:
            fd["v5curated"] = fr._context_selection
        if getattr(fr, "_corr_skip_minctx", False):
            fd["corr_skip_minctx"] = True
        if getattr(fr, "query_mask_area_frac", None) is not None:
            fd["query_mask_area_frac"] = float(fr.query_mask_area_frac)
        if getattr(fr, "_abstained", False):
            fd["abstained"] = True
        if getattr(fr, "corrector_logprob_stats", None):
            fd["corrector_logprob_stats"] = fr.corrector_logprob_stats
        if getattr(fr, "corrector_vis_logprob", None) is not None:
            fd["corrector_vis_logprob"] = _safe_float(fr.corrector_vis_logprob)
        if getattr(fr, "corrector_verdict_logprob", None) is not None:
            fd["corrector_verdict_logprob"] = _safe_float(fr.corrector_verdict_logprob)
        if getattr(fr, "verdict_logprob_gate_blocked", False):
            fd["verdict_logprob_gate_blocked"] = True
        for k in ("iou_corrector_vs_sam3", "corrector_box_logprob", "corrector_visible_logprob"):
            if getattr(fr, k, None) is not None:
                fd[k] = _safe_float(getattr(fr, k))
        for k in ("neg_prompt_eff_iou", "neg_prompt_eff_iou_thr_used", "assessor_eff_iou_thr_used"):
            if getattr(fr, k, None) is not None:
                fd[k] = _safe_float(getattr(fr, k))
        for k in ("neg_prompt_eff_iou_thr_source", "assessor_eff_iou_thr_source", "trigger_reason_proposed"):
            if getattr(fr, k, None) is not None:
                fd[k] = getattr(fr, k)
        for k in GATE_SCORE_KEYS:
            if hasattr(fr, k):
                v = getattr(fr, k)
                fd[k] = None if v is None else bool(v)
        if hasattr(fr, "_corrector_future_fidxs"):
            fd["corrector_future_fidxs"] = list(fr._corrector_future_fidxs)
        if hasattr(fr, "_future_fidxs"):
            fd["bcz_future_fidxs"] = [int(x) for x in fr._future_fidxs]
        if hasattr(fr, "_future_has_pred"):
            fd["bcz_future_has_pred"] = [bool(x) for x in fr._future_has_pred]
        if hasattr(fr, "_future_bbox"):
            fd["bcz_future_bbox"] = fr._future_bbox
        if hasattr(fr, "_query_has_pred"):
            fd["bcz_query_has_pred"] = bool(fr._query_has_pred)
        if getattr(fr, "_dense_recent", None) is not None:
            fd["bcz_dense"] = fr._dense_recent
        if getattr(fr, "_corrector_verdict", None) is not None:
            fd["corrector_verdict"] = fr._corrector_verdict
        if getattr(fr, "_active_zoom", None) is not None:
            fd["zoom_v3"] = fr._active_zoom
        if getattr(fr, "_corrector_raw_output", None) is not None:
            fd["corrector_raw_output"] = fr._corrector_raw_output
            fd["corrector_visible"] = getattr(fr, "_corrector_visible", None)
        if getattr(fr, "exemplar_min_side_render640", None) is not None:
            fd["exemplar_min_side_render640"] = float(fr.exemplar_min_side_render640)
        if getattr(fr, "_verdict_gated", False):
            fd["verdict_gated"] = True
        entry["frames"].append(fd)
    return entry


def _run_sequences(tracker, corrector, seq_ids, args, masks_output_dir):
    masks_root = Path(args.masks_root)
    frames_root = Path(args.frames_root)
    all_results: List[SequenceResult] = []

    for seq_id in tqdm(seq_ids, desc="Sequences", position=0):
        frame_paths = load_frame_paths(str(frames_root), seq_id)
        if not frame_paths:
            logger.warning(f"No frames for {seq_id}, skipping")
            continue
        if args.dataset in ("sav", "secvos"):
            gt = load_sav_annotations(str(masks_root), seq_id)
            gt_fidxs = get_gt_frame_indices_sav(str(masks_root), seq_id)
            init_mask_fn = make_sav_mask_loader(str(masks_root), seq_id)
        else:
            ann_dir = str(masks_root / seq_id)
            gt = load_vos_annotations(ann_dir, frame_paths)
            gt_fidxs = None
            init_mask_fn = make_vos_mask_loader(ann_dir, frame_paths)
        if not gt:
            logger.warning(f"No annotations for {seq_id}, skipping")
            continue

        seq_results: Dict[int, SequenceResult] = {}
        for obj_id in sorted({oid for fgt in gt.values() for oid in fgt}):
            logger.info(f"  {seq_id} obj={obj_id}")
            try:
                res = eval_sequence(tracker, corrector, frame_paths, gt, obj_id, seq_id, args, init_mask_fn)
            finally:
                restore_tracker(tracker)
            if res is not None:
                res.sequence_id = seq_id
                all_results.append(res)
                seq_results[obj_id] = res

        if seq_results:
            first_res = next(iter(seq_results.values()))
            if first_res.pred_masks:
                vh, vw = next(iter(first_res.pred_masks.values())).shape[:2]
            else:
                vw, vh = PILImage.open(frame_paths[0]).size
            if args.dataset in ("sav", "secvos"):
                save_masks_sav_format(
                    seq_results, masks_output_dir, seq_id, frame_paths, vh, vw, gt_frame_indices=gt_fidxs
                )
            else:
                save_sequence_masks(seq_results, masks_output_dir, seq_id, frame_paths, vh, vw)
            n_calls = sum(fr.vlm_triggered for res in seq_results.values() for fr in res.frames)
            n_corr = sum(fr.vlm_corrected for res in seq_results.values() for fr in res.frames)
            logger.info(f"  [{seq_id}] objects={len(seq_results)} corrector_triggers={n_calls} corrections={n_corr}")
            for res in seq_results.values():
                res.pred_masks = {}

    return [_serialize_seq_result(r) for r in all_results]


def _official_sav_scores(masks_root, masks_output_dir, n_seqs):
    """Official SA-V evaluator (utils/sav_benchmark.py of the SAM 2 repository, at SAV_BENCH_ROOT)."""
    root = os.environ.get("SAV_BENCH_ROOT", "")
    if not (Path(root) / "utils" / "sav_benchmark.py").is_file():
        raise FileNotFoundError("SAV_BENCH_ROOT must point to the sav_dataset directory of the SAM 2 repository")
    sys.path.insert(0, root)
    from utils.sav_benchmark import benchmark as sav_benchmark

    return sav_benchmark(
        [str(masks_root)],
        [masks_output_dir],
        strict=False,
        num_processes=min(16, n_seqs),
        verbose=True,
        skip_first_and_last=True,
    )


def _per_sequence_scores(all_obj_metrics, per_seq_jf):
    """Fills per_seq_jf in place, so a failure keeps the sequences already parsed."""
    if all_obj_metrics:
        for seq_id, om in all_obj_metrics[0].items():
            if not (isinstance(om, (tuple, list)) and len(om) == 2):
                raise TypeError(f"Unexpected per-object scores for {seq_id!r}: {type(om).__name__}")
            iou_d, bf_d = om
            per_obj = {}
            for oid in sorted(set(iou_d) | set(bf_d)):
                jv = iou_d.get(oid)
                fv = bf_d.get(oid)
                if jv is None and fv is None:
                    continue
                vals = [float(x) for x in (jv, fv) if x is not None]
                per_obj[str(oid)] = {
                    "J": float(jv) if jv is not None else None,
                    "F": float(fv) if fv is not None else None,
                    "J_and_F": float(np.mean(vals)),
                }
            if not per_obj:
                continue
            j_vals = [o["J"] for o in per_obj.values() if o["J"] is not None]
            f_vals = [o["F"] for o in per_obj.values() if o["F"] is not None]
            sj = float(np.mean(j_vals)) if j_vals else None
            sf = float(np.mean(f_vals)) if f_vals else None
            sjf = float(np.mean([x for x in [sj, sf] if x is not None]))
            per_seq_jf[seq_id] = {"J": sj, "F": sf, "J_and_F": sjf, "per_object": per_obj}


def main():
    parser = argparse.ArgumentParser(description="VIGIL: SAM 3 with failure detection and VLM correction.")
    parser.add_argument("--dataset", choices=["sav", "lvos", "secvos", "cutvos"], default="sav")
    parser.add_argument("--frames_root", required=True, help="one directory of JPEG frames per video")
    parser.add_argument("--masks_root", required=True, help="ground-truth annotations")
    parser.add_argument("--video_ids_file", default=None, help="optional list of video ids, one per line")
    parser.add_argument("--corrector_model_path", required=True, help="corrector LoRA adapter")
    parser.add_argument("--vlm_resize", type=int, default=1000)
    parser.add_argument("--corrector_max_pixels", type=int, default=602112)
    parser.add_argument("--frame_stride", type=int, default=8)
    parser.add_argument("--min_context", type=int, default=2, help="minimum context frames for a corrector call")
    parser.add_argument("--correction_iou_threshold", type=float, default=0.5)
    parser.add_argument("--corrector_verdict_logprob_min", type=float, default=None)
    parser.add_argument("--neg_prompt_max_eff_iou", type=float, default=0.7)
    parser.add_argument("--assessor_max_eff_iou", type=float, default=0.7)
    parser.add_argument("--sfd_wait_frames", type=int, default=12)
    parser.add_argument("--sfd_poll_frames", type=int, default=12)
    parser.add_argument("--tt_fps", type=float, required=True, choices=(24.0, 6.0), help="frame-index rate")
    parser.add_argument("--crop_dir", required=True, help="new directory for close-ups and corrector call records")
    parser.add_argument("--output_json", default="results.json")
    parser.add_argument("--masks_output_dir", default=None)
    args = parser.parse_args()

    if os.path.exists(args.crop_dir):
        sys.exit(f"--crop_dir {args.crop_dir} already exists")
    os.makedirs(args.crop_dir)
    poll = SFD_POLL_FRAMES[args.dataset]
    if args.sfd_wait_frames != poll or args.sfd_poll_frames != poll:
        sys.exit(f"--dataset {args.dataset} needs --sfd_wait_frames {poll} --sfd_poll_frames {poll}")

    masks_output_dir = args.masks_output_dir or os.path.join(str(Path(args.output_json).parent), "Predictions")
    os.makedirs(masks_output_dir, exist_ok=True)
    masks_root = Path(args.masks_root)
    frames_root = Path(args.frames_root)

    if args.dataset in ("sav", "secvos"):
        seq_ids = []
        for entry in sorted(masks_root.iterdir()):
            if not entry.is_dir() and entry.suffix != ".json":
                continue
            seq_ids.append(entry.stem if entry.suffix == ".json" else entry.name)
    else:
        seq_ids = sorted(d.name for d in frames_root.iterdir() if d.is_dir())
    if args.video_ids_file:
        with open(args.video_ids_file) as f:
            keep = {ln.strip() for ln in f if ln.strip()}
        seq_ids = [s for s in seq_ids if s in keep]
    logger.info(f"Dataset {args.dataset}: {len(seq_ids)} videos, masks -> {masks_output_dir}")

    corrector = TrackingVerifier(
        model_path=args.corrector_model_path,
        resize_size=args.vlm_resize,
        max_pixels=args.corrector_max_pixels,
        crop_dir=args.crop_dir,
        tt_fps=float(args.tt_fps),
    )
    tracker = build_tracker()
    per_seq_data = _run_sequences(tracker, corrector, seq_ids, args, masks_output_dir)

    official_jf, official_j, official_f = None, None, None
    per_seq_jf = {}
    if args.dataset in ("sav", "secvos"):
        logger.info("Running the official SA-V evaluator")
        try:
            all_jf, all_j, all_f, all_obj_metrics = _official_sav_scores(masks_root, masks_output_dir, len(seq_ids))
            official_j, official_f, official_jf = all_j[0], all_f[0], all_jf[0]
            _per_sequence_scores(all_obj_metrics, per_seq_jf)
        except Exception as e:
            logger.error(f"Official evaluation failed: {e}")

    total_calls = sum(e["assessor_calls"] for e in per_seq_data)
    total_corr = sum(e["corrections_applied"] for e in per_seq_data)
    total_corrector_calls = sum(e["corrector_calls"] for e in per_seq_data)

    tp = tn = fp = fn = no_gt = 0
    abs_tp = abs_tn = abs_fp = abs_fn = 0
    for e in per_seq_data:
        for fr in e["frames"]:
            if not fr["vlm_triggered"]:
                continue
            verdict = fr.get("assessor_verdict")
            if verdict is None:
                continue
            if not fr["frame_annotated"]:
                no_gt += 1
                continue
            if fr["gt_bbox"] is None:
                track_ok = fr["sam3_bbox"] is None
                if verdict == "CORRECT" and track_ok:
                    abs_tn += 1
                elif verdict == "CORRECT" and not track_ok:
                    abs_fn += 1
                elif verdict == "INCORRECT" and not track_ok:
                    abs_tp += 1
                else:
                    abs_fp += 1
                continue
            track_ok = (iou(fr["sam3_bbox"], fr["gt_bbox"]) if fr["sam3_bbox"] else 0.0) >= 0.5
            if verdict == "CORRECT" and track_ok:
                tn += 1
            elif verdict == "CORRECT" and not track_ok:
                fn += 1
            elif verdict == "INCORRECT" and not track_ok:
                tp += 1
            elif verdict == "INCORRECT" and track_ok:
                fp += 1
    abs_total = abs_tp + abs_tn + abs_fp + abs_fn
    all_tp, all_tn, all_fp, all_fn = tp + abs_tp, tn + abs_tn, fp + abs_fp, fn + abs_fn
    all_total = all_tp + all_tn + all_fp + all_fn

    def smean(xs):
        return float(np.mean(xs)) if xs else 0.0

    corr_types = {
        k: {"better": 0, "worse": 0, "neutral": 0, "sam3_ious": [], "vlm_ious": []}
        for k in ("sam3_missed", "sam3_drifted", "sam3_was_ok")
    }
    corr_no_gt = 0
    nocorr_types = {
        "correct_accept": {"count": 0, "sam3_ious": []},
        "missed_drift": {"count": 0, "sam3_ious": []},
        "missed_absence": {"count": 0},
        "correct_no_obj": {"count": 0},
    }
    nocorr_no_gt = 0
    for e in per_seq_data:
        for fr in e["frames"]:
            if not fr["vlm_triggered"]:
                continue
            if fr["gt_bbox"] is None:
                if fr["vlm_corrected"]:
                    corr_no_gt += 1
                else:
                    nocorr_no_gt += 1
                continue
            s_iou = iou(fr["sam3_bbox"], fr["gt_bbox"]) if fr["sam3_bbox"] else 0.0
            if fr["vlm_corrected"]:
                v_iou = iou(fr["vlm_bbox"], fr["gt_bbox"]) if fr["vlm_bbox"] else 0.0
                if fr["sam3_bbox"] is None:
                    bucket = corr_types["sam3_missed"]
                elif s_iou < 0.5:
                    bucket = corr_types["sam3_drifted"]
                else:
                    bucket = corr_types["sam3_was_ok"]
                bucket["sam3_ious"].append(s_iou)
                bucket["vlm_ious"].append(v_iou)
                if v_iou > s_iou + 1e-6:
                    bucket["better"] += 1
                elif v_iou < s_iou - 1e-6:
                    bucket["worse"] += 1
                else:
                    bucket["neutral"] += 1
            elif fr["sam3_bbox"] is None:
                nocorr_types["missed_absence"]["count"] += 1
            elif s_iou >= 0.5:
                nocorr_types["correct_accept"]["count"] += 1
                nocorr_types["correct_accept"]["sam3_ious"].append(s_iou)
            else:
                nocorr_types["missed_drift"]["count"] += 1
                nocorr_types["missed_drift"]["sam3_ious"].append(s_iou)

    corr_summary = {
        ctype: {
            "count": b["better"] + b["worse"] + b["neutral"],
            "better": b["better"],
            "worse": b["worse"],
            "neutral": b["neutral"],
            "mean_sam3_iou": smean(b["sam3_ious"]),
            "mean_vlm_iou": smean(b["vlm_ious"]),
        }
        for ctype, b in corr_types.items()
    }
    nocorr_summary = {}
    for ntype, b in nocorr_types.items():
        nocorr_summary[ntype] = {"count": b["count"]}
        if "sam3_ious" in b:
            nocorr_summary[ntype]["mean_sam3_iou"] = smean(b["sam3_ious"])

    n_scored = len({e["sequence_id"] for e in per_seq_data})
    if n_scored < len(seq_ids):
        logger.error(f"Only {n_scored} of {len(seq_ids)} videos were evaluated")

    summary = {
        "dataset": args.dataset,
        "partial_run": n_scored < len(seq_ids),
        "mode": "vigil",
        "trigger_mode": "failure_detector",
        "num_first_appearance": 1,
        "frame_stride": args.frame_stride,
        "num_sequences_requested": len(seq_ids),
        "num_sequences_scored": n_scored,
        "num_objects_evaluated": len(per_seq_data),
        "num_gpus": 1,
        "official_J": official_j,
        "official_F": official_f,
        "official_J_and_F": official_jf,
        "total_assessor_calls": total_calls,
        "total_corrector_calls": total_corrector_calls,
        "assessor_accuracy": (tp + tn) / max(1, tp + tn + fp + fn),
        "assessor_precision": tp / max(1, tp + fp),
        "assessor_recall": tp / max(1, tp + fn),
        "assessor_tp": tp,
        "assessor_tn": tn,
        "assessor_fp": fp,
        "assessor_fn": fn,
        "assessor_no_gt": no_gt,
        "assessor_abs_accuracy": (abs_tp + abs_tn) / max(1, abs_total),
        "assessor_abs_precision": abs_tp / max(1, abs_tp + abs_fp),
        "assessor_abs_recall": abs_tp / max(1, abs_tp + abs_fn),
        "assessor_abs_tp": abs_tp,
        "assessor_abs_tn": abs_tn,
        "assessor_abs_fp": abs_fp,
        "assessor_abs_fn": abs_fn,
        "assessor_abs_total": abs_total,
        "assessor_all_accuracy": (all_tp + all_tn) / max(1, all_total),
        "assessor_all_precision": all_tp / max(1, all_tp + all_fp),
        "assessor_all_recall": all_tp / max(1, all_tp + all_fn),
        "assessor_all_total": all_total,
        "total_corrections": total_corr,
        "correction_rate": total_corr / max(1, total_calls),
        "corrections_better": sum(c["better"] for c in corr_types.values()),
        "corrections_worse": sum(c["worse"] for c in corr_types.values()),
        "corrections_neutral": sum(c["neutral"] for c in corr_types.values()),
        "corrections_no_gt": corr_no_gt,
        "corrections_by_type": corr_summary,
        "no_correction_by_type": nocorr_summary,
        "no_correction_no_gt": nocorr_no_gt,
        "masks_dir": masks_output_dir,
        "args": vars(args),
    }

    n_below = sum(int(e.get("n_calls_below_500px", 0) or 0) for e in per_seq_data)
    n_nobox = sum(int(e.get("n_calls_no_query_box", 0) or 0) for e in per_seq_data)
    den_area = total_corrector_calls - n_nobox
    summary["min_context"] = args.min_context
    summary["calls_below_500px"] = n_below
    summary["calls_no_query_box"] = n_nobox
    summary["frac_calls_below_500px"] = (n_below / den_area) if den_area else None
    summary["calls_skipped_min_context"] = sum(int(e.get("n_skipped_min_context", 0) or 0) for e in per_seq_data)
    summary["n_objects_init_exemplar_ge40"] = sum(1 for e in per_seq_data if e.get("init_exemplar_ge40") is True)
    summary["n_objects_init_exemplar_lt40"] = sum(1 for e in per_seq_data if e.get("init_exemplar_ge40") is False)
    summary["n_objects_init_exemplar_unknown"] = sum(1 for e in per_seq_data if e.get("init_exemplar_ge40") is None)

    if per_seq_jf:
        matched = 0
        for e in per_seq_data:
            rec = per_seq_jf.get(e["sequence_id"])
            if not rec:
                continue
            e["seq_J"] = rec["J"]
            e["seq_F"] = rec["F"]
            e["seq_J_and_F"] = rec["J_and_F"]
            po = rec.get("per_object") or {}
            oid = e.get("obj_id")
            m = None
            for k in (str(oid), f"{int(oid):03d}" if str(oid).lstrip("-").isdigit() else None):
                if k is not None and k in po:
                    m = po[k]
                    break
            if m is None:
                continue
            matched += 1
            e["J"] = m["J"]
            e["F"] = m["F"]
            e["J_and_F"] = m["J_and_F"]
        if matched == 0:
            logger.error("No object received a per-object J&F; check the sequence and object ids")

    os.makedirs(Path(args.output_json).parent, exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump({"summary": summary, "per_sequence": per_seq_data}, f, indent=2)

    if official_jf is not None:
        logger.info(f"J&F {official_jf:.1f}  J {official_j:.1f}  F {official_f:.1f}")
    logger.info(
        f"Objects {len(per_seq_data)}, corrector calls {total_corrector_calls}, corrections applied {total_corr}"
    )
    logger.info(f"Results -> {args.output_json}, masks -> {masks_output_dir}")


if __name__ == "__main__":
    main()
