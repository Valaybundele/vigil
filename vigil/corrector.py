import json
import logging
import math
import os
import re
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image as PILImage

import zoom
from corrector_prompt import (
    add_clock_tags,
    add_exemplar_closeup,
    add_future_frames,
    build_prompt,
    clock_offset,
    use_dense_clause,
)
from corrector_views import GREEN, RED, save_panel

logger = logging.getLogger(__name__)

MIN_PIXELS = 1024
MAX_NEW_TOKENS = 4096
EOS_TOKEN_IDS = [248046, 248044]  # Qwen3.5 <|im_end|>, <|endoftext|>
PAD_TOKEN_ID = 248044  # <|endoftext|>
MAX_PROMPT_TOKENS = 24576
VISION_TAG = "<|vision_start|><|image_pad|><|vision_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
_UNSURE_TAG_RE = re.compile(r"</answer>\s*I am (unsure|sure)\b")


def _sureness_tag(text):
    t = text or ""
    cut = t.rfind("</answer>")
    if cut < 0:
        return None
    m = _UNSURE_TAG_RE.match(t, cut)
    return m.group(1) if m else None


@dataclass
class VerificationResult:
    assessment: Optional[str]
    visible: Optional[bool]
    predicted_bbox: Optional[List[int]]
    raw_output: str
    abstained: Optional[bool] = None
    logprob_stats: Optional[Dict[str, float]] = None


def _resize_to_pixel_range(img, min_pixels, max_pixels):
    if (img.width * img.height) > max_pixels:
        s = math.sqrt(max_pixels / (img.width * img.height))
        img = img.resize((int(img.width * s), int(img.height * s)))
    if (img.width * img.height) < min_pixels:
        s = math.sqrt(min_pixels / (img.width * img.height))
        img = img.resize((int(img.width * s), int(img.height * s)))
    return img


class TrackingVerifier:
    """Qwen3.5-4B corrector with a LoRA adapter: judges the track on the query frame and localizes the target."""

    def __init__(self, model_path, resize_size=1000, max_pixels=602112, crop_dir=None, tt_fps=None, device=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        _p = Path(model_path)
        if not _p.is_absolute() and _p.exists():
            model_path = str(_p.resolve())
        _actor = os.path.join(model_path, "actor")
        if os.path.isdir(_actor):
            model_path = _actor

        self.resize_size = resize_size
        self.max_pixels = max_pixels
        self.min_pixels = MIN_PIXELS
        self.crop_dir = crop_dir
        self.tt_fps = tt_fps
        self.num_first_appearance = 1
        self._call_identity = None
        self._n_crop_calls = 0
        self.last_zoom = None
        self._last_logprob_stats = None
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # Resolve files of a local model directory without a hub lookup.
        if os.path.isdir(model_path):
            try:
                import transformers.utils.hub as _hub

                if hasattr(_hub, "_get_cache_file_to_return"):
                    _orig_fn = _hub._get_cache_file_to_return

                    def _local_aware(repo_id, filename, *a, **kw):
                        if os.path.isabs(repo_id) and os.path.isdir(repo_id):
                            fp = os.path.join(repo_id, filename)
                            return fp if os.path.exists(fp) else None
                        return _orig_fn(repo_id, filename, *a, **kw)

                    _hub._get_cache_file_to_return = _local_aware
            except Exception as e:
                logger.warning(f"Could not patch the hub cache lookup: {e}")

        # The adapter directory holds adapter_config.json, or a lora_adapter/ subdirectory next to huggingface/.
        adapter_path = None
        processor_path = os.path.join(model_path, "huggingface")
        if os.path.isfile(os.path.join(model_path, "lora_adapter", "adapter_config.json")):
            adapter_path = os.path.join(model_path, "lora_adapter")
        if adapter_path is None and os.path.isfile(os.path.join(model_path, "adapter_config.json")):
            adapter_path = model_path
            processor_path = model_path
        if adapter_path is None and os.path.basename(model_path) == "huggingface":
            sibling = os.path.join(os.path.dirname(model_path), "lora_adapter")
            if os.path.isfile(os.path.join(sibling, "adapter_config.json")):
                adapter_path = sibling
                processor_path = model_path
        if adapter_path is None:
            raise ValueError(f"No LoRA adapter found at {model_path}")

        with open(os.path.join(adapter_path, "adapter_config.json")) as f:
            base_model_path = json.load(f).get("base_model_name_or_path", "")
        env_base = os.environ.get("BASE_MODEL_PATH")
        if env_base:
            if not os.path.isdir(env_base):
                raise ValueError(f"BASE_MODEL_PATH={env_base!r} is not a directory")
            base_model_path = env_base
        elif not os.path.isdir(base_model_path):
            raise ValueError(f"Base model {base_model_path!r} not found; set BASE_MODEL_PATH")

        logger.info(f"Loading corrector base model from {base_model_path}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            base_model_path, torch_dtype=torch.bfloat16, device_map=device if device != "cpu" else None
        )
        from peft import PeftModel

        logger.info(f"Loading corrector LoRA adapter from {adapter_path}")
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        if not any("lora_" in n for n, _ in self.model.named_parameters()):
            raise RuntimeError("The corrector adapter has no LoRA parameters")
        if os.path.isdir(processor_path) and os.path.isfile(os.path.join(processor_path, "tokenizer_config.json")):
            self.processor = AutoProcessor.from_pretrained(processor_path)
        else:
            self.processor = AutoProcessor.from_pretrained(base_model_path)
        if device == "cpu":
            self.model = self.model.float()
        self.model.eval()

    def set_call_identity(self, video_id, obj_id, frame_idx, call_index):
        self._call_identity = (video_id, obj_id, frame_idx, call_index)

    def _prepare_panels(self, context_frames, context_bboxes, query_frame, query_bbox, context_masks, query_mask):
        nfa = self.num_first_appearance
        masks = list(context_masks) if context_masks is not None else []
        masks += [None] * max(0, len(context_frames) - len(masks))
        panels = [
            (f, b, GREEN if i < nfa else RED, masks[i]) for i, (f, b) in enumerate(zip(context_frames, context_bboxes))
        ]
        panels.append((query_frame, list(query_bbox) if query_bbox else None, RED, query_mask))
        images = []
        with tempfile.TemporaryDirectory() as td:
            for i, (frame, bbox, color, mask) in enumerate(panels):
                if bbox is not None and all(v == 0 for v in bbox):
                    bbox = None
                path = os.path.join(td, f"panel_{i}.jpg")
                save_panel(np.array(frame.convert("RGB")), mask, bbox, color, path, self.resize_size)
                images.append(PILImage.open(path).convert("RGB").copy())
        return images

    def _compute_logprob_stats(self, generated_ids_trimmed, scores) -> Dict[str, float]:
        score_stack = torch.stack(scores, dim=0).squeeze(1)
        logp_full = torch.log_softmax(score_stack.float(), dim=-1)

        gen_tokens = generated_ids_trimmed
        T = min(int(gen_tokens.shape[0]), int(logp_full.shape[0]))
        if T == 0:
            return {"n_tokens": 0}
        gen_tokens = gen_tokens[:T]
        logp_full = logp_full[:T]

        token_logprobs = logp_full.gather(1, gen_tokens.long().unsqueeze(1)).squeeze(1)
        top2 = logp_full.topk(2, dim=-1).values
        logit_margin = top2[:, 0] - top2[:, 1]

        token_lp_list = token_logprobs.detach().cpu().tolist()
        margin_list = logit_margin.detach().cpu().tolist()
        gen_token_ids = gen_tokens.detach().cpu().tolist()

        answer_indices: List[int] = []
        try:
            piece_strs = self.processor.tokenizer.batch_decode(
                [[t] for t in gen_token_ids], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            joined = ""
            offsets: List[Tuple[int, int]] = []
            for p in piece_strs:
                start = len(joined)
                joined += p
                offsets.append((start, len(joined)))

            ans_start_text = joined.find("<answer>")
            ans_end_text = joined.find("</answer>", ans_start_text + 1) if ans_start_text >= 0 else -1
            if ans_start_text >= 0:
                region_start_char = ans_start_text + len("<answer>")
                region_end_char = ans_end_text if ans_end_text >= 0 else len(joined)
            else:
                think_end = joined.rfind("</think>")
                if think_end >= 0:
                    region_start_char = think_end + len("</think>")
                    region_end_char = len(joined)
                else:
                    region_start_char = 0
                    region_end_char = len(joined)

            for i, (s, e) in enumerate(offsets):
                if s >= region_start_char and e <= region_end_char:
                    answer_indices.append(i)
        except Exception as e:
            logger.debug(f"answer-region detection failed: {e}")
            answer_indices = []

        def _mean(xs: List[float]) -> float:
            return float(sum(xs) / len(xs)) if xs else float("nan")

        def _min(xs: List[float]) -> float:
            return float(min(xs)) if xs else float("nan")

        def _median(xs: List[float]) -> float:
            if not xs:
                return float("nan")
            ys = sorted(xs)
            n = len(ys)
            return float(ys[n // 2] if n % 2 else 0.5 * (ys[n // 2 - 1] + ys[n // 2]))

        ans_lps = [token_lp_list[i] for i in answer_indices]
        ans_mgs = [margin_list[i] for i in answer_indices]

        vis_lp = None
        try:
            for i in answer_indices:
                pl = piece_strs[i].strip().lower() if i < len(piece_strs) else ""
                if "true" in pl or "false" in pl:
                    vis_lp = float(token_lp_list[i])
                    break
        except Exception:
            vis_lp = None

        def _field_lps():
            out = {}
            try:
                txt = "".join(piece_strs[i] if i < len(piece_strs) else "" for i in answer_indices)
                low = txt.lower()
                spans = {}
                for fld, key in (("verdict", "verdict"), ("visible", "visible"), ("box", "box_2d")):
                    k = low.find(key)
                    if k < 0:
                        continue
                    c = low.find(":", k + len(key))
                    if c < 0:
                        continue
                    st = c + 1
                    depth, en = 0, len(txt)
                    for j in range(st, len(txt)):
                        ch = txt[j]
                        if ch == "[":
                            depth += 1
                        elif ch == "]":
                            depth -= 1
                            if depth == 0:
                                en = j + 1
                                break
                        elif ch == "," and depth == 0:
                            en = j
                            break
                        elif ch == "}" and depth == 0:
                            en = j
                            break
                    while st < en and txt[st] in " \t":
                        st += 1
                    while en > st and txt[en - 1] in " \t":
                        en -= 1
                    if en - st >= 2 and txt[st] == '"' and txt[en - 1] == '"':
                        st, en = st + 1, en - 1
                    spans[fld] = (st, en)
                pos, per = 0, {k: [] for k in spans}
                for i in answer_indices:
                    pc = piece_strs[i] if i < len(piece_strs) else ""
                    a0, a1 = pos, pos + len(pc)
                    pos = a1
                    for fld, (st, en) in spans.items():
                        ov = min(a1, en) - max(a0, st)
                        if ov > 0 and ov * 2 >= (a1 - a0):
                            per[fld].append(token_lp_list[i])
                            break
                for fld, lps in per.items():
                    out[f"{fld}_mean_logprob"] = _mean(lps) if lps else None
                    out[f"{fld}_min_logprob"] = _min(lps) if lps else None
                    out[f"{fld}_n_tokens"] = len(lps)
            except Exception as e:
                logger.debug(f"per-field logprob extraction failed: {e}")
                out = {
                    f"{f}_{k}": None
                    for f in ("verdict", "visible", "box")
                    for k in ("mean_logprob", "min_logprob", "n_tokens")
                }
            return out

        return {
            "n_tokens": int(T),
            "n_answer_tokens": int(len(answer_indices)),
            **_field_lps(),
            "mean_logprob": _mean(token_lp_list),
            "min_logprob": _min(token_lp_list),
            "median_logprob": _median(token_lp_list),
            "answer_region_mean_logprob": _mean(ans_lps),
            "answer_region_min_logprob": _min(ans_lps),
            "answer_region_median_logprob": _median(ans_lps),
            "vis_token_logprob": vis_lp,
            "mean_logit_margin": _mean(margin_list),
            "min_logit_margin": _min(margin_list),
            "answer_region_mean_logit_margin": _mean(ans_mgs),
        }

    def _run_inference(
        self,
        images,
        video_frame_indices,
        frame_bboxes,
        num_future_views,
        future_frame_indices,
        future_has_pred,
        num_closeups,
        dense_clause,
        query,
    ) -> str:
        num_images = len(images) - num_future_views - num_closeups
        prompt = build_prompt(num_images, video_frame_indices, frame_bboxes)
        if num_future_views > 0:
            if future_has_pred is None:
                future_has_pred = [True] * len(future_frame_indices)
            prompt = add_future_frames(
                prompt, num_images, future_frame_indices, video_frame_indices[-1], future_has_pred
            )
        if dense_clause:
            prompt = use_dense_clause(prompt)
        if num_closeups > 0:
            prompt = add_exemplar_closeup(prompt, num_images + num_future_views, num_images)
            prompt = add_clock_tags(prompt, self.tt_fps, clock_offset(prompt))
        prompt = zoom.add_tool_line(prompt)

        content = []
        for i, part in enumerate(prompt.split("<image>")):
            if i != 0:
                content.append({"type": "image"})
            if part:
                content.append({"type": "text", "text": part})
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if text.endswith(EMPTY_THINK):
            text = text[: -len(EMPTY_THINK)]

        processed = [
            _resize_to_pixel_range(img if img.mode == "RGB" else img.convert("RGB"), self.min_pixels, self.max_pixels)
            for img in images
        ]
        inputs = self.processor(processed, [text], add_special_tokens=False, return_tensors="pt", padding=True)
        inputs = inputs.to(self.device)
        gen_kwargs = dict(
            use_cache=True,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
        return self._zoom_loop(text, processed, inputs, gen_kwargs, prompt, len(images), query)

    def _zoom_loop(self, text, processed, inputs, gen_kwargs, prompt_str, n_img, query):
        """Generate, serving up to zoom.BUDGET close-ups of the query frame that the model requests."""
        qf, qm, qbox, src_wh = query
        h, w = qf.shape[:2]
        if src_wh is None or (int(src_wh[0]), int(src_wh[1])) != (int(w), int(h)):
            raise RuntimeError(f"Query frame size {w}x{h} does not match the video size {src_wh}")
        mask = None
        if qm is not None:
            mask = (np.asarray(qm) > 0).astype(np.uint8)
            if mask.shape != (h, w):
                raise RuntimeError(f"Query mask {mask.shape} does not match the query frame {(h, w)}")
            if not mask.any():
                mask = None
        hits = re.findall(r"- Frame (\d+) \(t=\d+(?:\.\d s)?, the query frame\)", prompt_str)
        if len(hits) != 1:
            raise RuntimeError(f"Expected one query-frame line, found {hits}")
        q = int(hits[0])
        if text.count(VISION_TAG) != n_img:
            raise RuntimeError(f"Prompt holds {text.count(VISION_TAG)} image tags for {n_img} images")
        gk = dict(gen_kwargs)
        gk["eos_token_id"] = EOS_TOKEN_IDS
        gk["pad_token_id"] = PAD_TOKEN_ID
        ident = self._call_identity
        tel = dict(
            identity=[str(x) for x in ident] if ident else None,
            query_wh=[int(w), int(h)],
            q=q,
            n_images_turn1=int(n_img),
            query_mask=mask is not None,
            requests=[],
            boxes=[],
            regions=[],
            crop_wh=[],
            crop_paths=[],
            n_prompt_tokens=[],
            gen_s=[],
            n_zooms=0,
            status=None,
            verdict_mean_logprob=None,
        )
        imgs, txt, cur = list(processed), text, inputs
        gen_out = ids = None
        raw = ""

        # A query box smaller than one vision token (32 fed pixels) cannot be judged: keep the track.
        if qbox is not None and not all(v == 0 for v in qbox):
            s = min(1.0, self.resize_size / max(w, h))
            a = (w * s) * (h * s)
            fs = s * math.sqrt(self.max_pixels / a) if a > self.max_pixels else s
            tel["s3_fed_tok"] = min(qbox[2] - qbox[0] + 1, qbox[3] - qbox[1] + 1) * fs / 32.0
        else:
            tel["s3_fed_tok"] = None
        if tel["s3_fed_tok"] is not None and tel["s3_fed_tok"] < 1.0:
            tel["status"] = "floor_skipped"
            self._last_logprob_stats = None
            self._emit_zoom(tel)
            return "ZOOM_V3_KEEP(floor_skipped)"

        on_cuda = str(self.device).startswith("cuda")
        try:
            for turn in range(zoom.BUDGET + 1):
                t0 = time.time()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16) if on_cuda else nullcontext():
                    gen_out = self.model.generate(**cur, **gk)
                tel["autocast"] = "cuda_bf16" if on_cuda else "none"
                plen = int(cur["input_ids"].shape[1])
                ids = gen_out.sequences[0][plen:]
                raw = self.processor.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                tel["n_prompt_tokens"].append(plen)
                tel["gen_s"].append(round(time.time() - t0, 3))
                tel["requests"].append(raw)
                if plen > MAX_PROMPT_TOKENS:
                    logger.warning(f"Turn {turn}: prompt has {plen} tokens (> {MAX_PROMPT_TOKENS})")
                body = raw.split("<|im_end|>", 1)[0].strip()
                box = zoom.parse_zoom(body)
                if box is None:
                    if turn == 0:
                        tel["status"] = "answer_without_zoom" if "<answer>" in body else "parse_miss"
                    else:
                        tel["status"] = "answer" if "<answer>" in body else "final_parse_miss"
                    break
                if tel["n_zooms"] == zoom.BUDGET:
                    tel["status"] = "third_zoom"
                    break
                if tel["n_zooms"] == 1:
                    p = tel["boxes"][0]
                    ix = max(0, min(p[2], box[2]) - max(p[0], box[0]))
                    iy = max(0, min(p[3], box[3]) - max(p[1], box[1]))
                    u = (p[2] - p[0]) * (p[3] - p[1]) + (box[2] - box[0]) * (box[3] - box[1]) - ix * iy
                    tel["repeat_iou"] = (ix * iy / u) if u > 0 else 0.0
                    if tel["repeat_iou"] > 0.9:
                        tel["status"] = "repeat_zoom"
                        tel["repeat_box"] = list(box)
                        break
                i = tel["n_zooms"]
                reg = zoom.region(box, w, h)
                if not zoom.zoom_valid(reg, w, h):
                    tel["status"] = "invalid_zoom_box"
                    tel["invalid_box"], tel["invalid_region"] = list(box), list(reg)
                    break
                path = self._crop_path(i)
                cwh = zoom.crop(qf, reg, mask, path)
                im = _resize_to_pixel_range(PILImage.open(path).convert("RGB"), self.min_pixels, self.max_pixels)
                imgs.append(im)
                tel["boxes"].append(list(box))
                tel["regions"].append(list(reg))
                tel["crop_wh"].append(list(cwh))
                tel["crop_paths"].append(path)
                tel["n_zooms"] = i + 1
                cont = zoom.cont_text(n_img + 1 + i, q, zoom.BUDGET - 1 - i, zoom.region_n(reg, w, h))
                txt = (
                    txt
                    + zoom.zoom_text(box)
                    + "<|im_end|>\n<|im_start|>user\n"
                    + cont.replace("<image>", VISION_TAG)
                    + "<|im_end|>\n<|im_start|>assistant\n"
                )
                cur = self.processor(imgs, [txt], add_special_tokens=False, return_tensors="pt", padding=True)
                cur = cur.to(self.device)
        except Exception:
            tel["status"] = "error"
            self._emit_zoom(tel)
            raise
        logprob_stats = None
        if tel["status"] == "answer" and len(gen_out.scores) > 0:
            try:
                logprob_stats = self._compute_logprob_stats(ids, gen_out.scores)
            except torch.cuda.OutOfMemoryError:
                logger.warning("Out of memory while computing log-probabilities; skipped")
                torch.cuda.empty_cache()
                logprob_stats = None
            if logprob_stats is not None:
                logprob_stats["n_prompt_tokens"] = tel["n_prompt_tokens"][-1]
                tel["verdict_mean_logprob"] = logprob_stats.get("verdict_mean_logprob")
        self._last_logprob_stats = logprob_stats
        self._emit_zoom(tel)
        if tel["status"] != "answer":
            return f"ZOOM_V3_KEEP({tel['status']})"
        return raw

    def _crop_path(self, i):
        self._n_crop_calls += 1 if i == 0 else 0
        ident = self._call_identity
        tag = "_".join(re.sub(r"[^A-Za-z0-9.-]", "-", str(x)) for x in ident) if ident else "noid"
        p = os.path.join(self.crop_dir, f"p{os.getpid()}_{self._n_crop_calls:07d}_{tag}_z{i}.jpg")
        if os.path.exists(p):
            raise RuntimeError(f"Close-up file exists: {p}")
        return p

    def _emit_zoom(self, tel):
        self.last_zoom = tel
        with open(os.path.join(self.crop_dir, f"zoom_v3_calls_p{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(tel) + "\n")
        logger.info(
            f"Corrector call: status={tel['status']} n_zooms={tel['n_zooms']} boxes={tel['boxes']} "
            f"n_prompt_tokens={tel['n_prompt_tokens']} gen_s={tel['gen_s']} "
            f"verdict_mean_logprob={tel['verdict_mean_logprob']}"
        )

    def _parse_output(self, raw_output: str, original_w: int, original_h: int) -> VerificationResult:
        tag = _sureness_tag(raw_output)
        tag_unsure = tag == "unsure"

        def _abstain_result():
            logger.info("Corrector abstained (unsure tag); the track is kept")
            return VerificationResult(
                assessment="CORRECT", visible=None, predicted_bbox=None, raw_output=raw_output, abstained=True
            )

        answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", raw_output, re.DOTALL)

        def _find_schema_json(text: str) -> Optional[str]:
            for key in ("verdict", "visible", "box_2d"):
                m = re.search(r'\{[^{}]*"' + re.escape(key) + r'"\s*:.*?\}', text, re.DOTALL)
                if m:
                    return m.group(0).strip()
            return None

        if answer_match:
            answer_content = answer_match.group(1).strip()
        else:
            after_think_m = re.search(r"</think>\s*(.*)", raw_output, re.DOTALL)
            tail = after_think_m.group(1) if after_think_m else raw_output
            answer_content = _find_schema_json(tail)
            if answer_content is None and after_think_m is not None:
                answer_content = _find_schema_json(raw_output)
            if answer_content is None:
                logger.warning(f"No answer found in the corrector output: {raw_output[-200:]!r}")
                if tag_unsure:
                    return _abstain_result()
                lower = raw_output.lower()
                if '"visible": false' in lower or '"visible":false' in lower:
                    return VerificationResult(None, False, None, raw_output)
                return VerificationResult(None, None, None, raw_output)

        try:
            data = json.loads(answer_content)
        except json.JSONDecodeError:
            logger.warning(f"Could not parse the corrector answer: {answer_content[:200]}")
            if tag_unsure:
                return _abstain_result()
            lower = raw_output.lower()
            if '"visible": false' in lower or '"visible":false' in lower:
                return VerificationResult(None, False, None, raw_output)
            return VerificationResult(None, None, None, raw_output)

        x_scale = original_w / 1000.0
        y_scale = original_h / 1000.0

        def _scale_bbox(boxes):
            if isinstance(boxes, list) and len(boxes) == 4:
                try:
                    return [
                        int(boxes[0] * x_scale),
                        int(boxes[1] * y_scale),
                        int(boxes[2] * x_scale),
                        int(boxes[3] * y_scale),
                    ]
                except (TypeError, ValueError) as e:
                    logger.warning(f"Invalid box in the corrector answer: {e}")
            return None

        v = data.get("verdict")
        if isinstance(v, str) and v.lower() in ("correct", "wrong"):
            assessment = "CORRECT" if v.lower() == "correct" else "INCORRECT"
        else:
            assessment = None
            if not (isinstance(v, str) and v.strip().lower() == "unsure"):
                logger.warning(f"No verdict in the corrector answer: {raw_output[:160]!r}")
        already_unsure = isinstance(v, str) and v.strip().lower() == "unsure"
        forced = tag_unsure and not already_unsure
        if forced:
            return _abstain_result()
        visible = data.get("visible")
        if visible not in (True, False):
            visible = None
        predicted_bbox = _scale_bbox(data.get("box_2d")) if visible else None
        return VerificationResult(
            assessment=assessment,
            visible=visible,
            predicted_bbox=predicted_bbox,
            raw_output=raw_output,
            abstained=bool(forced),
        )

    def verify(
        self,
        context_frames,
        context_bboxes,
        query_frame,
        query_bbox,
        video_frame_indices,
        future_frames,
        future_frame_indices,
        future_has_pred,
        context_masks,
        query_mask,
        closeup_images,
        dense_clause,
        source_size,
    ) -> VerificationResult:
        original_w, original_h = query_frame.size
        self.last_zoom = None
        query = (np.array(query_frame.convert("RGB"), dtype=np.uint8), query_mask, query_bbox, source_size)
        images = self._prepare_panels(
            context_frames, context_bboxes, query_frame, query_bbox, context_masks, query_mask
        )

        def _norm(b):
            return [
                int(round(b[0] * 1000.0 / original_w)),
                int(round(b[1] * 1000.0 / original_h)),
                int(round(b[2] * 1000.0 / original_w)),
                int(round(b[3] * 1000.0 / original_h)),
            ]

        frame_bboxes = [_norm(b) if b is not None else None for b in context_bboxes]
        frame_bboxes.append(
            _norm(query_bbox) if query_bbox is not None and not all(v == 0 for v in query_bbox) else None
        )

        num_future_views = 0
        for ff in future_frames or []:
            f = ff.copy()
            fw, fh = f.size
            fscale = self.resize_size / max(fw, fh)
            if fscale < 1.0:
                f = f.resize((int(fw * fscale), int(fh * fscale)), PILImage.BILINEAR)
            images.append(f)
            num_future_views += 1
        num_closeups = len(closeup_images or [])
        images.extend(closeup_images or [])

        try:
            raw_output = self._run_inference(
                images,
                video_frame_indices,
                frame_bboxes,
                num_future_views,
                list(future_frame_indices) if num_future_views else None,
                list(future_has_pred) if num_future_views and future_has_pred is not None else None,
                num_closeups,
                dense_clause,
                query,
            )
            logger.info(f"Corrector output: {raw_output[:500]}")
            result = self._parse_output(raw_output, original_w, original_h)
            result.logprob_stats = self._last_logprob_stats
            return result
        except Exception as e:
            logger.exception(f"Corrector call failed: {e}")
            return VerificationResult(assessment=None, visible=None, predicted_bbox=None, raw_output=f"Error: {str(e)}")
