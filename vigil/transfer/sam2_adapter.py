from __future__ import annotations

import functools
import logging
import math
import os
from typing import Iterator, Optional, Tuple

import torch
from contextlib import nullcontext
from tqdm import tqdm

logger = logging.getLogger(__name__)


def _sam2_autocast(device):
    if isinstance(device, torch.device):
        device_type = device.type
    else:
        device_type = str(device).split(":")[0]
    if device_type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
_SAM2_DEVICE = "cuda"


def _patch_for_iou_capture(predictor):
    """Keep the best hypothesis IoU of each tracked frame as `iou` in the frame output."""
    import types

    predictor._adapter_iou_stash = None

    @functools.wraps(predictor.track_step)
    def _patched_track_step(self, **kwargs):
        current_out_raw, sam_outputs, _hrf, _pf = self._track_step(
            kwargs["frame_idx"],
            kwargs["is_init_cond_frame"],
            kwargs["current_vision_feats"],
            kwargs["current_vision_pos_embeds"],
            kwargs["feat_sizes"],
            kwargs["point_inputs"],
            kwargs["mask_inputs"],
            kwargs["output_dict"],
            kwargs["num_frames"],
            kwargs.get("track_in_reverse", False),
            kwargs.get("prev_sam_mask_logits", None),
        )
        (
            _low_res_multimasks,
            _high_res_multimasks,
            ious,
            low_res_masks,
            high_res_masks,
            obj_ptr,
            object_score_logits,
        ) = sam_outputs

        current_out_raw["pred_masks"] = low_res_masks
        current_out_raw["pred_masks_high_res"] = high_res_masks
        current_out_raw["obj_ptr"] = obj_ptr
        if not self.training:
            current_out_raw["object_score_logits"] = object_score_logits

        if ious.dim() >= 2 and ious.shape[1] >= 1:
            self._adapter_iou_stash = ious.max(dim=1).values
        else:
            self._adapter_iou_stash = ious

        self._encode_memory_in_output(
            kwargs["current_vision_feats"],
            kwargs["feat_sizes"],
            kwargs["point_inputs"],
            kwargs.get("run_mem_encoder", True),
            high_res_masks,
            object_score_logits,
            current_out_raw,
        )
        return current_out_raw

    predictor.track_step = types.MethodType(_patched_track_step, predictor)

    original_rsfi = predictor._run_single_frame_inference

    @functools.wraps(original_rsfi)
    def _patched_rsfi(*args, **kwargs):
        compact_out, pred_masks_gpu = original_rsfi(*args, **kwargs)
        if predictor._adapter_iou_stash is not None:
            compact_out["iou"] = predictor._adapter_iou_stash
            predictor._adapter_iou_stash = None
        return compact_out, pred_masks_gpu

    predictor._run_single_frame_inference = _patched_rsfi


class _ConsolidatedFrameIndsProxy:
    def __init__(self, output_dict_ref: dict):
        self._od = output_dict_ref

    def get(self, key: str, default=None):
        if key in ("cond_frame_outputs", "non_cond_frame_outputs"):
            sub = self._od.get(key)
            if sub is not None:
                return set(sub.keys())
        return default if default is not None else set()

    def values(self):
        return [
            set(self._od.get("cond_frame_outputs", {}).keys()),
            set(self._od.get("non_cond_frame_outputs", {}).keys()),
        ]


def _inject_iou_score(frame_out: dict) -> None:
    if frame_out is not None and "iou" in frame_out and "iou_score" not in frame_out:
        frame_out["iou_score"] = frame_out["iou"]


def _inject_iou_score_all(output_dict: dict) -> None:
    for storage_key in ("cond_frame_outputs", "non_cond_frame_outputs"):
        sub = output_dict.get(storage_key, {})
        for frame_out in sub.values():
            _inject_iou_score(frame_out)


def eff_iou_sam3_formula(obj_logit: float, iou: float) -> float:
    return max(2.0 / (1.0 + math.exp(-float(obj_logit))) - 1.0, 0.0) * float(iou)


def _inject_eff_iou_score(frame_out: Optional[dict]) -> None:
    if frame_out is None or frame_out.get("eff_iou_score") is not None:
        return
    iou = frame_out.get("iou_score")
    obj = frame_out.get("object_score_logits")
    if iou is None or obj is None:
        return
    frame_out["eff_iou_score"] = eff_iou_sam3_formula(
        float(torch.as_tensor(obj).float().flatten()[0]), float(torch.as_tensor(iou).float().flatten()[0])
    )


def sam2_bank_slots(frame_idx: int, num_maskmem: int, stride: int) -> list:
    slots = []
    for t_pos in range(1, num_maskmem):
        t_rel = num_maskmem - t_pos
        if t_rel == 1:
            prev_frame_idx = frame_idx - 1
        else:
            prev_frame_idx = ((frame_idx - 2) // stride) * stride
            prev_frame_idx = prev_frame_idx - (t_rel - 2) * stride
        if prev_frame_idx >= 0:
            slots.append(prev_frame_idx)
    return slots


class SAM2TrackerAdapter:
    """SAM 2.1 video predictor behind the SAM 3 tracker interface used by vigil/run.py (one object per state)."""

    _FORWARDED_SETATTR = ("_forward_sam_heads",)

    def __init__(self, sam2_predictor):
        self._sam2 = sam2_predictor
        self.device = getattr(sam2_predictor, "device", torch.device("cpu"))
        self.image_size = getattr(sam2_predictor, "image_size", 1024)
        self.use_memory_selection = True  # enables bank_eff_mean over the memory frames given by frame_filter

    def __getattr__(self, name):
        pred = self.__dict__.get("_sam2")
        if pred is None:
            raise AttributeError(name)
        return getattr(pred, name)

    def __setattr__(self, name, value):
        if name in SAM2TrackerAdapter._FORWARDED_SETATTR:
            setattr(self.__dict__["_sam2"], name, value)
        else:
            object.__setattr__(self, name, value)

    def track_step(self, **kw):
        kw.pop("image", None)
        pred = self.__dict__["_sam2"]
        stash_before = getattr(pred, "_adapter_iou_stash", None)
        try:
            with _sam2_autocast(self.device):
                return pred.track_step(**kw)
        finally:
            pred._adapter_iou_stash = stash_before

    def frame_filter(self, output_dict, track_in_reverse, frame_idx, num_frames, stride):
        assert not track_in_reverse, "forward tracking only"
        nm = int(self.__dict__["_sam2"].num_maskmem)
        return sam2_bank_slots(int(frame_idx), nm, int(stride))

    def init_state(
        self, video_path: str, offload_video_to_cpu: bool = False, offload_state_to_cpu: bool = False
    ) -> dict:
        with _sam2_autocast(self.device):
            state = self._sam2.init_state(
                video_path=video_path,
                offload_video_to_cpu=offload_video_to_cpu,
                offload_state_to_cpu=offload_state_to_cpu,
            )
        state["output_dict"] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        state["consolidated_frame_inds"] = _ConsolidatedFrameIndsProxy(state["output_dict"])
        return state

    def add_new_mask(self, inference_state: dict, frame_idx: int, obj_id: int, mask: torch.Tensor):
        with _sam2_autocast(self.device):
            result = self._sam2.add_new_mask(
                inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id, mask=mask
            )
        self._sync_output_dict(inference_state, obj_id)
        return result

    def add_new_points_or_box(
        self,
        inference_state: dict,
        frame_idx: int,
        obj_id: int,
        box: Optional[torch.Tensor] = None,
        points=None,
        labels=None,
        rel_coordinates: bool = False,
        clear_old_points: bool = True,
        use_prev_mem_frame: bool = False,
        normalize_coords: Optional[bool] = None,
        **kwargs,
    ):
        if normalize_coords is None:
            if rel_coordinates:
                normalize_coords = False
            else:
                normalize_coords = True

        sam2_kwargs = dict(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            box=box,
            clear_old_points=clear_old_points,
            normalize_coords=normalize_coords,
        )
        if points is not None:
            sam2_kwargs["points"] = points
        if labels is not None:
            sam2_kwargs["labels"] = labels
        sam2_kwargs.update(kwargs)

        with _sam2_autocast(self.device):
            result = self._sam2.add_new_points_or_box(**sam2_kwargs)
        self._sync_output_dict(inference_state, obj_id)
        return result

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state: dict,
        start_frame_idx: Optional[int] = None,
        max_frame_num_to_track: Optional[int] = None,
        reverse: bool = False,
        propagate_preflight: bool = True,
        tqdm_disable: bool = False,
    ) -> Iterator[Tuple[int, list, Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
        autocast_ctx = _sam2_autocast(self.device)

        if propagate_preflight:
            with autocast_ctx:
                self._sam2.propagate_in_video_preflight(inference_state)
            for obj_idx in inference_state.get("output_dict_per_obj", {}):
                _inject_iou_score_all(inference_state["output_dict_per_obj"][obj_idx])

        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        batch_size = self._sam2._get_obj_num(inference_state)
        assert batch_size == 1, f"one object per inference state (got {batch_size})"
        if inference_state["output_dict"] is not inference_state["output_dict_per_obj"][0]:
            inference_state["output_dict"] = inference_state["output_dict_per_obj"][0]
            inference_state["consolidated_frame_inds"] = _ConsolidatedFrameIndsProxy(inference_state["output_dict"])

        if start_frame_idx is None:
            start_frame_idx = min(
                t
                for obj_output_dict in inference_state["output_dict_per_obj"].values()
                for t in obj_output_dict["cond_frame_outputs"]
            )
        if max_frame_num_to_track is None:
            max_frame_num_to_track = num_frames

        if reverse:
            end_frame_idx = max(start_frame_idx - max_frame_num_to_track, 0)
            if start_frame_idx > 0:
                processing_order = range(start_frame_idx, end_frame_idx - 1, -1)
            else:
                processing_order = []
        else:
            end_frame_idx = min(start_frame_idx + max_frame_num_to_track, num_frames - 1)
            processing_order = range(start_frame_idx, end_frame_idx + 1)

        for frame_idx in tqdm(processing_order, desc="propagate in video", disable=tqdm_disable):
            pred_masks_per_obj = [None] * batch_size
            pred_occlusion_per_obj = [None] * batch_size

            with _sam2_autocast(self.device):
                for obj_idx in range(batch_size):
                    obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
                    if frame_idx in obj_output_dict["cond_frame_outputs"]:
                        storage_key = "cond_frame_outputs"
                        current_out = obj_output_dict[storage_key][frame_idx]
                        device = inference_state["device"]
                        pred_masks = current_out["pred_masks"].to(device, non_blocking=True)
                        if getattr(self._sam2, "clear_non_cond_mem_around_input", False):
                            self._sam2._clear_obj_non_cond_mem_around_input(inference_state, frame_idx, obj_idx)
                    else:
                        storage_key = "non_cond_frame_outputs"
                        current_out, pred_masks = self._sam2._run_single_frame_inference(
                            inference_state=inference_state,
                            output_dict=obj_output_dict,
                            frame_idx=frame_idx,
                            batch_size=1,
                            is_init_cond_frame=False,
                            point_inputs=None,
                            mask_inputs=None,
                            reverse=reverse,
                            run_mem_encoder=True,
                        )
                        obj_output_dict[storage_key][frame_idx] = current_out

                    _inject_iou_score(current_out)
                    _inject_eff_iou_score(current_out)

                    inference_state["frames_tracked_per_obj"][obj_idx][frame_idx] = {"reverse": reverse}
                    pred_masks_per_obj[obj_idx] = pred_masks

                    pred_occlusion_per_obj[obj_idx] = current_out.get("object_score_logits")

                if len(pred_masks_per_obj) > 1:
                    all_pred_masks = torch.cat(pred_masks_per_obj, dim=0)
                else:
                    all_pred_masks = pred_masks_per_obj[0]
                _, video_res_masks = self._sam2._get_orig_video_res_output(inference_state, all_pred_masks)

            video_res_masks = video_res_masks.float()

            compute_device = inference_state["device"]
            occ_tensors = []
            for occ in pred_occlusion_per_obj:
                if occ is None:
                    occ_tensors.append(torch.tensor(0.0, device=compute_device))
                elif isinstance(occ, torch.Tensor):
                    occ_tensors.append(occ.float().flatten())
                else:
                    occ_tensors.append(torch.tensor(float(occ), device=compute_device))
            obj_scores = torch.cat(occ_tensors)

            yield frame_idx, obj_ids, None, video_res_masks, obj_scores

    def _get_image_feature(self, inference_state: dict, frame_idx: int, batch_size: int):
        with _sam2_autocast(self.device):
            return self._sam2._get_image_feature(inference_state, frame_idx, batch_size)

    def _sync_output_dict(self, inference_state: dict, obj_id: int) -> None:
        obj_idx = inference_state["obj_id_to_idx"].get(obj_id)
        if obj_idx is None:
            return
        per_obj = inference_state.get("output_dict_per_obj", {}).get(obj_idx)
        if per_obj is None:
            return

        inference_state["output_dict"] = per_obj

        inference_state["consolidated_frame_inds"] = _ConsolidatedFrameIndsProxy(per_obj)

        _inject_iou_score_all(per_obj)


def build_sam2_tracker(
    config: str = _SAM2_CONFIG, checkpoint: Optional[str] = None, device: str = _SAM2_DEVICE
) -> SAM2TrackerAdapter:
    checkpoint = checkpoint or os.environ.get("SAM2_CHECKPOINT")
    if not checkpoint:
        raise RuntimeError("Set SAM2_CHECKPOINT to sam2.1_hiera_large.pt")
    logger.info(f"Loading SAM 2.1 from {checkpoint}")

    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        config_file=config, ckpt_path=checkpoint, device=device, mode="eval", apply_postprocessing=True
    )
    _patch_for_iou_capture(predictor)
    # A corrected frame stays a conditioning frame.
    predictor.add_all_frames_to_correct_as_cond = True
    adapter = SAM2TrackerAdapter(predictor)
    if str(device).startswith("cuda"):
        # bf16 autocast for the whole process, as the SAM 3 predictor does.
        _ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        _ctx.__enter__()
        adapter.__dict__["_process_autocast"] = _ctx
    return adapter
