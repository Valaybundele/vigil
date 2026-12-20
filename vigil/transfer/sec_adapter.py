from __future__ import annotations

import json
import logging
import math
import os
from contextlib import nullcontext
from typing import Iterator, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)


_SEC_DEVICE = "cuda"
_SEC_USE_FLASH_ATTN = False
_SEC_MLLM_MEMORY_SIZE = 7
_SEC_IOU_THRE = 0.3
_SEC_PROMPT = (
    "<image>Please segment the object in the last frame based on the object labeled in the first several images."
)


def _sec_autocast(device):
    device_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
    if device_type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _inject_iou_score(frame_out: Optional[dict]) -> None:
    if frame_out is None or "iou_score" in frame_out or "ious" not in frame_out:
        return
    ious = frame_out["ious"]
    if isinstance(ious, torch.Tensor) and ious.dim() >= 2 and ious.shape[-1] >= 1:
        frame_out["iou_score"] = ious.max(dim=-1).values.float()
    elif isinstance(ious, torch.Tensor):
        frame_out["iou_score"] = ious.float()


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


def sec_bank_valid_indices(
    ncf, frame_idx: int, start_frame_idx: int, num_frames: int, num_maskmem: int, max_obj_ptrs_in_encoder: int
) -> list:
    if frame_idx == start_frame_idx:
        return []
    max_mem = min(num_frames, max(max_obj_ptrs_in_encoder, num_maskmem))
    valid = []
    for i in range(frame_idx - 1, start_frame_idx, -1):
        o = ncf.get(i)
        if o is None:
            continue
        if float(o["ious"].max()) > _SEC_IOU_THRE and float(o["object_score_logits"]) > 0:
            valid.append(i)
    valid = valid[: max_mem - 1]
    valid.sort()
    if (frame_idx - 1) not in valid and (frame_idx - 1) != start_frame_idx:
        valid.append(frame_idx - 1)
    return valid


class _SafeNonCondDict(dict):
    """Missing frames read as a low-confidence placeholder, so SeC's memory-bank rule skips them."""

    _SENTINEL = None

    def __missing__(self, key):
        cls = type(self)
        if cls._SENTINEL is None:
            cls._SENTINEL = {"ious": torch.full((1, 1), -1.0), "object_score_logits": torch.full((1, 1), -1.0)}
        return cls._SENTINEL


def _wrap_noncond_dicts(inference_state: dict) -> None:
    od = inference_state.get("output_dict")
    if od is not None and not isinstance(od.get("non_cond_frame_outputs"), _SafeNonCondDict):
        od["non_cond_frame_outputs"] = _SafeNonCondDict(od["non_cond_frame_outputs"])
    for obj_od in inference_state.get("output_dict_per_obj", {}).values():
        if not isinstance(obj_od.get("non_cond_frame_outputs"), _SafeNonCondDict):
            obj_od["non_cond_frame_outputs"] = _SafeNonCondDict(obj_od["non_cond_frame_outputs"])


def _patch_add_output_per_object(ge):
    if getattr(ge, "_adapter_aopo_patched", False):
        return
    orig = ge._add_output_per_object

    def _patched(inference_state, frame_idx, current_out, storage_key):
        orig(inference_state, frame_idx, current_out, storage_key)
        ious = current_out.get("ious") if isinstance(current_out, dict) else None
        if ious is None:
            return
        for obj_idx, obj_od in inference_state["output_dict_per_obj"].items():
            entry = obj_od[storage_key].get(frame_idx)
            if entry is not None and "ious" not in entry:
                entry["ious"] = ious[obj_idx : obj_idx + 1]

    ge._add_output_per_object = _patched
    ge._adapter_aopo_patched = True


def _mask_to_anchor(video_res_masks: torch.Tensor) -> np.ndarray:
    return (video_res_masks[0] > 0.0).detach().cpu().numpy()


class SeCTrackerAdapter:
    """SeC behind the SAM 3 tracker interface used by vigil/run.py (one object per state)."""

    _FORWARDED_SETATTR = ("_forward_sam_heads",)

    def __init__(self, sec_model, tokenizer, mllm_memory_size: int = _SEC_MLLM_MEMORY_SIZE):
        self._sec = sec_model
        self._ge = sec_model.grounding_encoder
        self._tokenizer = tokenizer
        self._mllm_memory_size = mllm_memory_size
        self.device = next(sec_model.parameters()).device
        self.image_size = getattr(self._ge, "image_size", 1024)
        self.use_memory_selection = True  # enables bank_eff_mean over the memory frames given by frame_filter
        self._start_by_od = {}

    def __getattr__(self, name):
        ge = self.__dict__.get("_ge")
        if ge is None:
            raise AttributeError(name)
        return getattr(ge, name)

    def __setattr__(self, name, value):
        if name in SeCTrackerAdapter._FORWARDED_SETATTR:
            setattr(self.__dict__["_ge"], name, value)
        else:
            object.__setattr__(self, name, value)

    def track_step(self, **kw):
        kw.pop("image", None)
        kw.setdefault("start_frame_idx", kw["frame_idx"] - 1)
        with _sec_autocast(self.device):
            return self.__dict__["_ge"].track_step(**kw)

    def frame_filter(self, output_dict, track_in_reverse, frame_idx, num_frames, stride):
        assert not track_in_reverse, "forward tracking only"
        start = self._start_by_od.get(id(output_dict))
        if start is None:
            raise RuntimeError("frame_filter called before propagation started")
        ge = self.__dict__["_ge"]
        return sec_bank_valid_indices(
            output_dict["non_cond_frame_outputs"],
            int(frame_idx),
            int(start),
            int(num_frames),
            int(ge.num_maskmem),
            int(ge.max_obj_ptrs_in_encoder),
        )

    def init_state(
        self, video_path: str, offload_video_to_cpu: bool = False, offload_state_to_cpu: bool = False
    ) -> dict:
        with _sec_autocast(self.device):
            state = self._ge.init_state(
                video_path=video_path,
                offload_video_to_cpu=offload_video_to_cpu,
                offload_state_to_cpu=offload_state_to_cpu,
            )
        state["_adapter_mllm_memory"] = None
        state["_adapter_pending_anchor"] = None
        _wrap_noncond_dicts(state)
        return state

    def add_new_mask(self, inference_state: dict, frame_idx: int, obj_id: int, mask: torch.Tensor):
        nonzero = bool((mask > 0).any().item())
        with _sec_autocast(self.device):
            result = self._ge.add_new_mask(
                inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id, mask=mask
            )
        _wrap_noncond_dicts(inference_state)
        if nonzero:
            _, _, video_res_masks = result
            if inference_state.get("_adapter_mllm_memory") is None:
                _anchor = (torch.as_tensor(mask) > 0).detach().cpu().numpy()
            else:
                _anchor = _mask_to_anchor(video_res_masks)
            inference_state["_adapter_pending_anchor"] = (frame_idx, _anchor)
        else:
            inference_state["_adapter_pending_anchor"] = "keep"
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
            normalize_coords = not rel_coordinates

        sec_kwargs = dict(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            box=box,
            clear_old_points=clear_old_points,
            normalize_coords=normalize_coords,
        )
        if points is not None:
            sec_kwargs["points"] = points
        if labels is not None:
            sec_kwargs["labels"] = labels
        sec_kwargs.update(kwargs)

        with _sec_autocast(self.device):
            result = self._ge.add_new_points_or_box(**sec_kwargs)

        _wrap_noncond_dicts(inference_state)
        _, _, video_res_masks = result
        anchor = _mask_to_anchor(video_res_masks)
        if anchor.any():
            inference_state["_adapter_pending_anchor"] = (frame_idx, anchor)
        else:
            inference_state["_adapter_pending_anchor"] = "keep"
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
        from PIL import Image
        from inference.modeling_sec import is_scene_change_hsv, label_img_with_mask

        def autocast_ctx_factory():
            return _sec_autocast(self.device)

        if propagate_preflight:
            with autocast_ctx_factory():
                self._ge.propagate_in_video_preflight(inference_state)
        _wrap_noncond_dicts(inference_state)

        output_dict = inference_state["output_dict"]
        consolidated_frame_inds = inference_state["consolidated_frame_inds"]
        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        video_paths = inference_state["video_paths"]
        batch_size = self._ge._get_obj_num(inference_state)

        if len(output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please add points first")
        clear_non_cond_mem = self._ge.clear_non_cond_mem_around_input and (
            self._ge.clear_non_cond_mem_for_multi_obj or batch_size <= 1
        )

        if start_frame_idx is None:
            start_frame_idx = min(output_dict["cond_frame_outputs"])
        assert batch_size == 1, f"one object per inference state (got {batch_size})"
        _owner = inference_state.get("_adapter_owner_od_id")
        _is_clone = (
            _owner is not None
            and _owner != id(output_dict)
            and inference_state.get("_adapter_start_frame_idx") is not None
        )
        if _is_clone:
            mem_start_frame_idx = int(inference_state["_adapter_start_frame_idx"])
            assert mem_start_frame_idx <= int(start_frame_idx), (mem_start_frame_idx, start_frame_idx)
        else:
            mem_start_frame_idx = int(start_frame_idx)
            inference_state["_adapter_owner_od_id"] = id(output_dict)
            inference_state["_adapter_start_frame_idx"] = int(start_frame_idx)
        self._start_by_od[id(output_dict)] = mem_start_frame_idx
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

        pending = inference_state.get("_adapter_pending_anchor")
        _raw_mm = inference_state.get("_adapter_mllm_memory")
        mllm_memory = list(_raw_mm) if _raw_mm is not None else None
        if isinstance(pending, tuple):
            anchor_frame, anchor_mask = pending
            entry = (anchor_frame, Image.open(video_paths[anchor_frame]).convert("RGB"), anchor_mask)
            if mllm_memory is None:
                mllm_memory = [entry]
            else:
                mllm_memory.append(entry)
        elif mllm_memory is None:
            seed_frame = min(output_dict["cond_frame_outputs"])
            seed_out = output_dict["cond_frame_outputs"][seed_frame]
            _, seed_video_res = self._ge._get_orig_video_res_output(
                inference_state, seed_out["pred_masks"].to(inference_state["device"])
            )
            mllm_memory = [
                (seed_frame, Image.open(video_paths[seed_frame]).convert("RGB"), _mask_to_anchor(seed_video_res))
            ]
        inference_state["_adapter_pending_anchor"] = None
        inference_state["_adapter_mllm_memory"] = mllm_memory

        for frame_idx in tqdm(processing_order, desc="propagate in video (SeC)", disable=tqdm_disable):
            _update_flag = False
            with autocast_ctx_factory():
                if frame_idx in consolidated_frame_inds["cond_frame_outputs"]:
                    storage_key = "cond_frame_outputs"
                    current_out = output_dict[storage_key][frame_idx]
                    pred_masks = current_out["pred_masks"]
                    if clear_non_cond_mem:
                        self._ge._clear_non_cond_mem_around_input(inference_state, frame_idx)
                elif frame_idx in consolidated_frame_inds["non_cond_frame_outputs"]:
                    storage_key = "non_cond_frame_outputs"
                    current_out = output_dict[storage_key][frame_idx]
                    pred_masks = current_out["pred_masks"]
                else:
                    storage_key = "non_cond_frame_outputs"
                    inference_params = {
                        "inference_state": inference_state,
                        "output_dict": output_dict,
                        "frame_idx": frame_idx,
                        "batch_size": batch_size,
                        "is_init_cond_frame": False,
                        "point_inputs": None,
                        "mask_inputs": None,
                        "reverse": reverse,
                        "run_mem_encoder": True,
                        "start_frame_idx": mem_start_frame_idx,
                    }

                    current_img = Image.open(video_paths[frame_idx]).convert("RGB")
                    last_img = Image.open(video_paths[frame_idx - 1]).convert("RGB")
                    flags = [is_scene_change_hsv(current_img, last_img)]
                    if len(mllm_memory) > self._mllm_memory_size:
                        _mllm_memory = [mllm_memory[0]] + mllm_memory[-(self._mllm_memory_size - 1) :]
                    else:
                        _mllm_memory = mllm_memory

                    if False in flags:
                        _update_flag = False
                        language_embd = None
                    else:
                        _update_flag = True
                        video = [label_img_with_mask(img, mask) for _, img, mask in _mllm_memory]
                        video.append(current_img)
                        text = (
                            "<image>Please segment the object in the last frame "
                            "based on the object labeled in the first several images."
                        )
                        specific_language_embd = self._sec.predict_forward(video=video, text=text)
                        language_embd = specific_language_embd.unsqueeze(0)

                    current_out, pred_masks = self._ge._run_single_frame_inference(
                        **inference_params, language_embd=language_embd
                    )
                    for key, value in current_out.items():
                        if isinstance(value, torch.Tensor):
                            current_out[key] = value.to("cpu", non_blocking=True)
                    pred_masks = pred_masks.to("cpu", non_blocking=True)
                    output_dict[storage_key][frame_idx] = current_out
                    if torch.cuda.is_available():
                        torch.cuda.current_stream().synchronize()

                _inject_iou_score(current_out)
                _inject_eff_iou_score(current_out)

                self._ge._add_output_per_object(inference_state, frame_idx, current_out, storage_key)
                inference_state["frames_already_tracked"][frame_idx] = {"reverse": reverse}

                _, video_res_masks = self._ge._get_orig_video_res_output(inference_state, pred_masks)
                if (
                    _update_flag
                    and (video_res_masks[0] > 0.0).sum() != 0
                    and current_out["object_score_logits"].item() > 1
                ):
                    mllm_memory.append(
                        (
                            frame_idx,
                            Image.open(video_paths[frame_idx]).convert("RGB"),
                            (video_res_masks[0] > 0.0).cpu().numpy(),
                        )
                    )

            video_res_masks = video_res_masks.float()

            osl = current_out.get("object_score_logits")
            if osl is None:
                obj_scores = torch.zeros(batch_size, device=video_res_masks.device)
            else:
                obj_scores = osl.detach().float().flatten().to(video_res_masks.device)

            yield frame_idx, obj_ids, None, video_res_masks, obj_scores

    def _get_image_feature(self, inference_state: dict, frame_idx: int, batch_size: int):
        with _sec_autocast(self.device):
            return self._ge._get_image_feature(inference_state, frame_idx, batch_size)


def load_sec_model(
    checkpoint: str, apply_postprocessing: bool = True, hydra_overrides_extra=("++model.non_overlap_masks=false",)
):
    import glob
    from safetensors.torch import load_file
    import inference.modeling_sec as MS
    from inference.configuration_sec import SeCConfig

    cfg = SeCConfig(**json.load(open(os.path.join(checkpoint, "config.json"))))
    assert cfg.grounding_encoder_config == "sec_sam2.1_hiera_l.yaml", cfg.grounding_encoder_config
    cfg.apply_postprocessing = bool(apply_postprocessing)
    cfg.hydra_overrides_extra = list(hydra_overrides_extra)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = MS.SeCModel(cfg, use_flash_attn=_SEC_USE_FLASH_ATTN)
    finally:
        torch.set_default_dtype(prev)
    shards = sorted(glob.glob(os.path.join(checkpoint, "model-*.safetensors")))
    assert len(shards) == 4, shards
    sd = {}
    for s in shards:
        sd.update(load_file(s))
    r = model.load_state_dict(sd, strict=False)
    assert not r.missing_keys and not r.unexpected_keys, (r.missing_keys[:5], r.unexpected_keys[:5])
    del sd
    return model.eval().to(torch.bfloat16)


def load_sec_tokenizer(model, checkpoint: str):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    model.preparing_for_generation(tokenizer=tok)
    raw = Tokenizer.from_file(os.path.join(checkpoint, "tokenizer.json"))
    probe_text = model.template["INSTRUCTION"].format(
        input=_SEC_PROMPT.replace("<image>", "<img><IMG_CONTEXT></img>\n") + "It is [SEG].",
        round=1,
        bot_name=model.bot_name,
    )
    ids_tf = tok.encode(probe_text)
    ids_raw = raw.encode(probe_text, add_special_tokens=False).ids
    assert ids_tf == ids_raw, ("tokenizer mismatch", ids_tf[:12], ids_raw[:12])
    return tok


def build_sec_tracker(checkpoint: Optional[str] = None, device: str = _SEC_DEVICE) -> SeCTrackerAdapter:
    checkpoint = checkpoint or os.environ.get("SEC_CHECKPOINT")
    if not checkpoint:
        raise RuntimeError("Set SEC_CHECKPOINT to the SeC-4B checkpoint directory")
    logger.info(f"Loading SeC from {checkpoint}")
    model = load_sec_model(checkpoint).to(device)
    tokenizer = load_sec_tokenizer(model, checkpoint)
    # A corrected frame stays a conditioning frame.
    model.grounding_encoder.add_all_frames_to_correct_as_cond = True
    _patch_add_output_per_object(model.grounding_encoder)
    adapter = SeCTrackerAdapter(model, tokenizer)
    if str(device).startswith("cuda"):
        # bf16 autocast for the whole process, as the SAM 3 predictor does.
        _ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        _ctx.__enter__()
        adapter.__dict__["_process_autocast"] = _ctx
    return adapter
