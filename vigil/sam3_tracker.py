import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image as PILImage

logger = logging.getLogger(__name__)


@dataclass
class FrameRecord:
    frame_idx: int
    sam3_bbox: Optional[List[int]]
    vlm_bbox: Optional[List[int]]
    gt_bbox: Optional[List[int]]
    frame_annotated: bool
    objectness: float
    vlm_triggered: bool = False
    vlm_corrected: bool = False
    mask_logit_mean: float = float("nan")
    mask_logit_margin: float = float("nan")
    n_components: int = -1
    trigger_reason: str = ""
    eff_iou: float = float("nan")
    energy_separation: float = float("nan")
    boundary_entropy: float = float("nan")
    temporal_mask_iou: float = float("nan")
    corrector_logprob_stats: Dict[str, float] = field(default_factory=dict)


@dataclass
class SequenceResult:
    sequence_id: str
    obj_id: int
    frames: List[FrameRecord] = field(default_factory=list)
    pred_masks: Optional[Dict[int, np.ndarray]] = field(default=None, repr=False)

    @property
    def vlm_calls(self):
        return sum(1 for fr in self.frames if fr.vlm_triggered)

    @property
    def vlm_corrections(self):
        return sum(1 for fr in self.frames if fr.vlm_corrected)


def _mask_to_bbox(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def load_sav_annotations(masks_root: str, seq_id: str) -> Dict[int, Dict[int, Optional[List[int]]]]:
    """Per-frame GT boxes {frame_idx: {obj_id: box or None}} from SA-V style annotations."""
    ann_json = Path(masks_root) / f"{seq_id}.json"
    ann_dir = Path(masks_root) / seq_id
    gt: Dict[int, Dict[int, Optional[List[int]]]] = defaultdict(dict)

    if ann_json.exists():
        import pycocotools.mask as mask_utils

        with open(ann_json) as f:
            data = json.load(f)
        annotations = data if isinstance(data, list) else data.get("annotations", [data])
        for ann in annotations:
            obj_id = int(ann.get("id", ann.get("object_id", 1)))
            frames_data = ann.get("frames", ann.get("segmentations", {}))
            if isinstance(frames_data, dict):
                for fkey, rle in frames_data.items():
                    fidx = int(fkey)
                    if rle is None or not rle.get("size", []) or not rle.get("counts", []):
                        gt[fidx][obj_id] = None
                        continue
                    mask = mask_utils.decode({"counts": rle["counts"], "size": rle["size"]}).astype(np.uint8)
                    gt[fidx][obj_id] = _mask_to_bbox(mask)
    elif ann_dir.exists():
        sub_entries = sorted(ann_dir.iterdir())
        if any(e.is_dir() for e in sub_entries):
            for obj_dir in sub_entries:
                if not obj_dir.is_dir():
                    continue
                oid = int(obj_dir.name)
                for png in sorted(obj_dir.glob("*.png")):
                    mask = np.array(PILImage.open(png))
                    if mask.ndim == 3:
                        mask = mask[:, :, 0]
                    gt[int(png.stem)][oid] = _mask_to_bbox((mask > 0).astype(np.uint8))
        else:
            for png in sorted(ann_dir.glob("*.png")):
                img = np.array(PILImage.open(png))
                for oid in np.unique(img):
                    if oid == 0:
                        continue
                    gt[int(png.stem)][int(oid)] = _mask_to_bbox((img == oid).astype(np.uint8))
    else:
        logger.warning(f"No annotations found for {seq_id}")
    return gt


def load_vos_annotations(ann_dir: str, frame_paths: List[str]) -> Dict[int, Dict[int, Optional[List[int]]]]:
    """Per-frame GT boxes from palette PNGs (one PNG per annotated frame)."""
    ann_path = Path(ann_dir)
    if not ann_path.exists():
        logger.warning(f"Annotation directory not found: {ann_dir}")
        return {}
    stem_to_idx = {Path(p).stem: i for i, p in enumerate(frame_paths)}
    gt: Dict[int, Dict[int, Optional[List[int]]]] = defaultdict(dict)
    for png in sorted(ann_path.glob("*.png")):
        idx = stem_to_idx.get(png.stem)
        if idx is None:
            continue
        img = np.array(PILImage.open(png))
        for oid in np.unique(img):
            if oid == 0:
                continue
            gt[idx][int(oid)] = _mask_to_bbox((img == oid).astype(np.uint8))
    return dict(gt)


def get_gt_frame_indices_sav(masks_root: str, seq_id: str) -> Dict[int, List[int]]:
    ann_dir = Path(masks_root) / seq_id
    result: Dict[int, List[int]] = {}
    if not ann_dir.exists():
        return result
    for obj_dir in sorted(ann_dir.iterdir()):
        if obj_dir.is_dir():
            result[int(obj_dir.name)] = sorted(int(p.stem) for p in obj_dir.glob("*.png"))
    return result


def load_frame_paths(frames_root: str, seq_id: str) -> List[str]:
    return sorted(str(p) for p in (Path(frames_root) / seq_id).glob("*.jpg"))


def make_vos_mask_loader(ann_dir: str, frame_paths: List[str]) -> Callable:
    def loader(frame_idx: int, obj_id: int) -> Optional[np.ndarray]:
        mask_path = Path(ann_dir) / f"{Path(frame_paths[frame_idx]).stem}.png"
        if not mask_path.exists():
            return None
        mask = (np.array(PILImage.open(mask_path)) == obj_id).astype(np.uint8)
        return mask if mask.any() else None

    return loader


def make_sav_mask_loader(masks_root: str, seq_id: str) -> Callable:
    ann_dir = Path(masks_root) / seq_id

    def loader(frame_idx: int, obj_id: int) -> Optional[np.ndarray]:
        png = ann_dir / f"{obj_id:03d}" / f"{frame_idx:05d}.png"
        if not png.exists():
            return None
        m = np.array(PILImage.open(png))
        if m.ndim == 3:
            m = m[:, :, 0]
        return (m > 0).astype(np.uint8)

    return loader


def _voc_palette() -> list:
    palette = []
    for i in range(256):
        r, g, b = 0, 0, 0
        c = i
        for j in range(8):
            r |= (c & 1) << (7 - j)
            g |= ((c >> 1) & 1) << (7 - j)
            b |= ((c >> 2) & 1) << (7 - j)
            c >>= 3
        palette.extend([r, g, b])
    return palette


def save_sequence_masks(results_by_obj, output_dir, seq_id, frame_paths, video_h, video_w):
    """One palette PNG per frame with all objects (DAVIS/LVOS format)."""
    seq_dir = os.path.join(output_dir, seq_id)
    os.makedirs(seq_dir, exist_ok=True)
    palette = _voc_palette()
    all_frames = set()
    for r in results_by_obj.values():
        if r.pred_masks:
            all_frames.update(r.pred_masks.keys())
    for fidx in sorted(all_frames):
        combined = np.zeros((video_h, video_w), dtype=np.uint8)
        for obj_id in sorted(results_by_obj.keys()):
            masks = results_by_obj[obj_id].pred_masks
            if masks and fidx in masks:
                m = masks[fidx]
                if m.shape != (video_h, video_w):
                    m = cv2.resize(m.astype(np.uint8), (video_w, video_h), interpolation=cv2.INTER_NEAREST)
                combined[m > 0] = obj_id
        img = PILImage.fromarray(combined, mode="P")
        img.putpalette(palette)
        img.save(os.path.join(seq_dir, f"{Path(frame_paths[fidx]).stem}.png"))


def save_masks_sav_format(seq_results, output_dir, seq_id, frame_paths, video_h, video_w, gt_frame_indices=None):
    """One binary PNG per object and annotated frame (SA-V format)."""
    for obj_id, res in seq_results.items():
        obj_dir = os.path.join(output_dir, seq_id, f"{obj_id:03d}")
        os.makedirs(obj_dir, exist_ok=True)
        if gt_frame_indices and obj_id in gt_frame_indices:
            frames_to_save = gt_frame_indices[obj_id]
        elif res.pred_masks:
            frames_to_save = sorted(res.pred_masks.keys())
        else:
            continue
        for fidx in frames_to_save:
            m = res.pred_masks.get(fidx)
            if m is None:
                m = np.zeros((video_h, video_w), dtype=np.uint8)
            elif m.shape != (video_h, video_w):
                m = cv2.resize(m.astype(np.uint8), (video_w, video_h), interpolation=cv2.INTER_NEAREST)
            mask_img = PILImage.fromarray((m > 0).astype(np.uint8) * 255, mode="L").convert("1")
            mask_img.save(os.path.join(obj_dir, f"{fidx:05d}.png"))


def build_tracker():
    from sam3.model_builder import build_sam3_video_model

    logger.info("Loading SAM 3")
    m = build_sam3_video_model()
    tracker = m.tracker
    tracker.backbone = m.detector.backbone
    tracker.eval()
    return tracker


def pred_to_bbox(video_res_masks, obj_idx: int, h: int, w: int) -> Optional[List[int]]:
    if video_res_masks is None:
        return None
    mask = (video_res_masks[obj_idx, 0] if video_res_masks.ndim == 4 else video_res_masks[obj_idx]).cpu().numpy()
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return _mask_to_bbox((mask > 0).astype(np.uint8))


def objectness(obj_scores, obj_idx: int) -> float:
    if isinstance(obj_scores, torch.Tensor):
        flat = obj_scores.flatten()
        return float(flat[obj_idx].item() if obj_idx < flat.numel() else flat[0].item())
    try:
        return float(obj_scores[obj_idx])
    except Exception:
        return float(obj_scores)


def mask_quality_signals(raw_logits: np.ndarray, bin_mask: np.ndarray):
    """(energy_separation, boundary_entropy) of the mask logits."""
    energy_separation = boundary_entropy = float("nan")
    pos = bin_mask > 0
    neg = ~pos
    if pos.any():
        vals = raw_logits[pos]
        if neg.any():
            energy_separation = float(vals.mean() - raw_logits[neg].mean())
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        band = (cv2.dilate(bin_mask.astype(np.uint8), kern) ^ cv2.erode(bin_mask.astype(np.uint8), kern)) > 0
        if band.any():
            bp = 1.0 / (1.0 + np.exp(-np.clip(raw_logits[band].astype(np.float32), -30.0, 30.0)))
            bp = np.clip(bp, 1e-7, 1.0 - 1e-7)
            boundary_entropy = float(-(bp * np.log(bp) + (1 - bp) * np.log(1 - bp)).mean())
    return energy_separation, boundary_entropy


def _drop_frame_outputs(inference_state, frame_idx):
    output_dict = inference_state["output_dict"]
    for storage_key in ("cond_frame_outputs", "non_cond_frame_outputs"):
        output_dict[storage_key].pop(frame_idx, None)
    for key_set in inference_state.get("consolidated_frame_inds", {}).values():
        key_set.discard(frame_idx)


def apply_vlm_correction(tracker, inference_state, frame_idx, obj_id, correction_bbox, video_w, video_h):
    """Re-prompt the tracker with the corrector's box on frame_idx."""
    x1, y1, x2, y2 = correction_bbox
    norm_box = torch.tensor([x1 / video_w, y1 / video_h, x2 / video_w, y2 / video_h], dtype=torch.float32)
    tracker.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=frame_idx,
        obj_id=obj_id,
        box=norm_box,
        rel_coordinates=True,
        clear_old_points=True,
        use_prev_mem_frame=False,
    )
    _drop_frame_outputs(inference_state, frame_idx)


def apply_vlm_negative_prompt(tracker, inference_state, frame_idx, obj_id, video_w, video_h):
    """Re-prompt the tracker with an empty mask on frame_idx (target not visible)."""
    empty_mask = torch.zeros((video_h, video_w), dtype=torch.float32)
    tracker.add_new_mask(inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id, mask=empty_mask)
    _drop_frame_outputs(inference_state, frame_idx)


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
