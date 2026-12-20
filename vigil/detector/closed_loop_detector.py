import logging
from typing import Any, Dict, Optional

import numpy as np
import torch
from PIL import Image

from .online_detector import OnlineEpisodicDetector

logger = logging.getLogger(__name__)

# Episode detector (OnlineEpisodicDetector): opens at s1 >= t1; each frame in the episode adds
# dt * max(max(s1, s2) - k0, 0); confirms when the sum reaches a_conf and the log mask area has changed by >= jump.
EPISODE_PARAMS = dict(t1=0.06, a_conf=3.0, jump=0.2, k0=0.15, merge=24)
ABSENCE_W = 24  # consecutive empty masks that clear the episode state
EVIDENCE_SIGNALS = ["eff_iou", "objectness_n", "mid_cos_anchor", "bank_eff_mean"]
SELF_CHECK_SIGNALS = ["acdd_iou", "jb_iou_gt", "hyp_consensus"]  # jb_iou_gt is compared with the initial prompt mask
NO_OBJ_GATE = 0.0  # hyp_consensus is computed only when the objectness logit is above this value


def _mask_iou(a, b):
    if a is None or b is None:
        return None
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else (1.0 if a.sum() == b.sum() == 0 else 0.0)


def _tmask_iou(a, b):
    inter = (a & b).sum().item()
    union = (a | b).sum().item()
    if union == 0:
        return 1.0
    return inter / union


def mean_complement(rec: Dict[str, Any], sigs) -> float:
    """Mean of 1 - rec[s] over the signals present in rec (0 if none)."""
    v = [1.0 - float(rec[s]) for s in sigs if rec.get(s) is not None]
    return float(np.mean(v)) if v else 0.0


def _resize_nearest(m: np.ndarray, shape) -> np.ndarray:
    if m.shape == tuple(shape):
        return m
    return np.array(Image.fromarray(m.astype(np.uint8)).resize((shape[1], shape[0]), Image.NEAREST)) > 0


class _Stash:
    """Wraps tracker._forward_sam_heads and keeps its last output."""

    _MARK = "_vigil_stash_orig"

    def __init__(self, tracker):
        self.t = tracker
        self.sam = None
        cur = tracker._forward_sam_heads
        leaked = getattr(cur, self._MARK, None)
        if leaked is not None:
            logger.warning("Removing a wrapper left by an earlier sequence")
            cur = leaked
            tracker._forward_sam_heads = leaked
        self._orig_heads = cur

        def heads_wrap(*a, **k):
            out = self._orig_heads(*a, **k)
            self.sam = out
            return out

        setattr(heads_wrap, self._MARK, self._orig_heads)
        tracker._forward_sam_heads = heads_wrap
        self._wrapper = heads_wrap

    def restore(self):
        if getattr(self.t, "_forward_sam_heads", None) is self._wrapper:
            self.t._forward_sam_heads = self._orig_heads
        self.sam = None


class SelfCheckProbe:
    """Self-check signals: re-decodes the frame with restricted memory and reads the decoder outputs."""

    def __init__(self, tracker, inference_state, anchor_frame: int, prompt_mask: Optional[np.ndarray], num_frames: int):
        self.tracker = tracker
        self.state = inference_state
        self.anchor = int(anchor_frame)
        self.num_frames = int(num_frames)
        self.prompt_mask = None if prompt_mask is None else prompt_mask.astype(bool)
        self.stash = _Stash(tracker)
        self._main_sam = None
        self._anchor_feats = None
        self.n_errors = 0
        self.last_error = None

    def _ensure_anchor_feats(self):
        if self._anchor_feats is not None:
            return self._anchor_feats
        try:
            with torch.inference_mode():
                a_img, a_x, a_feats, a_pos, a_sizes = self.tracker._get_image_feature(self.state, self.anchor, 1)
                a_feats = [t.clone() for t in a_feats]
                a_pos = [t.clone() for t in a_pos]
                del a_x
                self._anchor_feats = (a_img, None, a_feats, a_pos, a_sizes)
        except Exception as e:
            self._record_error(f"anchor features: {e}")
            self._anchor_feats = False
        return self._anchor_feats

    def _record_error(self, msg: str):
        self.n_errors += 1
        self.last_error = str(msg)[:120]
        if self.n_errors <= 3:
            logger.warning(f"Self-check failed: {self.last_error}")

    def snapshot_main(self):
        self._main_sam = self.stash.sam

    def hyp_consensus(self, objness: Optional[float]) -> Optional[float]:
        sam = self._main_sam
        if sam is None or objness is None or objness <= NO_OBJ_GATE:
            return None
        try:
            low_multi = sam[0]
            if low_multi.shape[1] < 3:
                return None
            b = low_multi[0] > 0
            pair = [_tmask_iou(b[i], b[j]) for i in range(3) for j in range(i + 1, 3)]
            return round(float(np.mean(pair)), 4)
        except Exception as e:
            self._record_error(f"hyp_consensus: {e}")
            return None

    def acdd_iou(self, fidx: int, pred_bin: Optional[np.ndarray]):
        """IoU between the mask and a re-decode of the frame that uses only the prompted frames' memory."""
        if pred_bin is None or fidx == self.anchor:
            return None
        try:
            img_c, _, feats_c, pos_c, sizes_c = self.tracker._get_image_feature(self.state, fidx, 1)
            view = {
                "cond_frame_outputs": dict(self.state["output_dict"]["cond_frame_outputs"]),
                "non_cond_frame_outputs": {},
            }
            with torch.inference_mode():
                self.tracker.track_step(
                    frame_idx=fidx,
                    is_init_cond_frame=False,
                    current_vision_feats=feats_c,
                    current_vision_pos_embeds=pos_c,
                    feat_sizes=sizes_c,
                    image=img_c,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict=view,
                    num_frames=self.num_frames,
                    run_mem_encoder=False,
                )
            sam_a = self.stash.sam
            if sam_a is None:
                return None
            m_anch = sam_a[4][0, 0].float().cpu().numpy() > 0
            m_anch = _resize_nearest(m_anch, pred_bin.shape)
            return _mask_iou(pred_bin, m_anch)
        except Exception as e:
            self._record_error(f"acdd_iou: {e}")
            return None

    def jb_iou_prompt(self, fidx: int, cur: Optional[dict]):
        """IoU between the prompt mask and a decode of the prompted frame that uses only this frame's memory."""
        if (
            self.prompt_mask is None
            or fidx == self.anchor
            or cur is None
            or cur.get("maskmem_features") is None
            or cur.get("maskmem_pos_enc") is None
        ):
            return None
        af = self._ensure_anchor_feats()
        if not af:
            return None
        try:
            a_img, _, a_feats, a_pos, a_sizes = af
            jb_view = {"cond_frame_outputs": {fidx: cur}, "non_cond_frame_outputs": {}}
            with torch.inference_mode():
                self.tracker.track_step(
                    frame_idx=self.anchor,
                    is_init_cond_frame=False,
                    current_vision_feats=a_feats,
                    current_vision_pos_embeds=a_pos,
                    feat_sizes=a_sizes,
                    image=a_img,
                    point_inputs=None,
                    mask_inputs=None,
                    output_dict=jb_view,
                    num_frames=self.num_frames,
                    run_mem_encoder=False,
                )
            sam_j = self.stash.sam
            if sam_j is None:
                return None
            m_jb = sam_j[4][0, 0].float().cpu().numpy() > 0
            m_jb = _resize_nearest(m_jb, self.prompt_mask.shape)
            return _mask_iou(m_jb, self.prompt_mask)
        except Exception as e:
            self._record_error(f"jb_iou_gt: {e}")
            return None

    def compute(self, fidx: int, pred_bin, objness, cur) -> Dict[str, Any]:
        return {
            "hyp_consensus": self.hyp_consensus(objness),
            "acdd_iou": self.acdd_iou(fidx, pred_bin),
            "jb_iou_gt": self.jb_iou_prompt(fidx, cur),
        }

    def close(self):
        self.stash.restore()
        self._anchor_feats = None
        self._main_sam = None


def restore_tracker(tracker) -> bool:
    """Remove any _forward_sam_heads wrapper left by a sequence that raised before SelfCheckProbe.close()."""
    undone = False
    for _ in range(8):
        cur = getattr(tracker, "_forward_sam_heads", None)
        orig = getattr(cur, _Stash._MARK, None)
        if orig is None:
            break
        tracker._forward_sam_heads = orig
        undone = True
    if undone:
        logger.warning("Removed a wrapper left by a failed sequence")
    return undone


class ClosedLoopDetector:
    """Episode detector on frames with a non-empty mask; its state is cleared after absence_w consecutive empty masks."""

    def __init__(self, absence_w: int = ABSENCE_W):
        self.det = OnlineEpisodicDetector(**EPISODE_PARAMS)
        self.absence_w = int(absence_w)
        self.empty_run = 0
        self.n_commission = 0
        self.n_absence = 0

    @staticmethod
    def evidence_score(rec) -> float:
        return mean_complement(rec, EVIDENCE_SIGNALS)

    @staticmethod
    def self_check_score(rec) -> float:
        return mean_complement(rec, SELF_CHECK_SIGNALS)

    def step(self, fidx: int, rec: Dict[str, Any]) -> Optional[str]:
        pred_area = rec.get("pred_area") or 0
        if pred_area > 0:
            self.empty_run = 0
            log_a = float(np.log(max(pred_area, 1)))
            if self.det.feed(fidx, self.evidence_score(rec), self.self_check_score(rec), log_a) is not None:
                self.det.reset()
                self.n_commission += 1
                return "layer1_commission"
        else:
            self.empty_run += 1
            if self.empty_run >= self.absence_w:
                self.empty_run = 0
                self.det.reset()
                self.n_absence += 1
                return "layer1_absence"
        return None

    def reset(self):
        self.det.reset()
        self.empty_run = 0

    def stats(self) -> Dict[str, Any]:
        return dict(commission=self.n_commission, absence=self.n_absence, absence_w=self.absence_w)
