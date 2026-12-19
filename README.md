# Evidence-Driven Failure Diagnosis and Recovery for Video Object Segmentation

Anonymous authors · Code for **VIGIL**

<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

When the target leaves the view, SAM 3 switches to a look-alike and does not recover. VIGIL detects the
error, erases the wrong mask (orange) and re-identifies the target when it returns. Green masks have
IoU > 0.5 with the ground truth; red masks do not.

## Overview

<p align="center">
  <img src="assets/pipeline.png" width="100%">
</p>

VIGIL adds failure diagnosis and recovery to a frozen SAM 3 tracker.

- **When to inspect.** A training-free **failure detector** accumulates evidence from the tracker's
  own temporal dynamics and calls for an inspection only when a failure is likely.
- **What is wrong, and where.** A single VLM **corrector** (Qwen3.5-4B + LoRA) judges whether the
  track is correct and, if it is not, localizes the target or reports that it is not visible. Before
  it answers, it can request close-ups of the query frame (**active zoom**).
- **Whether to commit.** A correction is written into the tracker's memory only when the corrector is
  confident (**confidence-aware commitment**).

The corrector sees the tracker only through outlines drawn on the frames and acts only through box or
empty-mask prompts. The same corrector therefore also runs on SAM 2.1 and SeC without retraining.

## Results

| Method | SA-V test J&F | J | F | LVOS v2 val J&F | J | F | Cut-VOS J&F | J | F |
|---|---|---|---|---|---|---|---|---|---|
| SAM 3 | 84.4 | 80.4 | 88.4 | 88.2 | 84.4 | 92.2 | 72.9 | 71.1 | 74.8 |
| VIGIL | **85.6** | **81.5** | **89.6** | **89.8** | **85.7** | **93.8** | **75.8** | **73.9** | **77.6** |

SeCVOS, J&F by number of scene changes:

| Method | 0 changes | 1 change | ≥2 changes | Overall |
|---|---|---|---|---|
| SAM 3 | 87.1 | 74.6 | 69.3 | 74.2 |
| VIGIL | **87.4** | **80.7** | **77.1** | **79.5** |

Other trackers, same corrector without retraining (SeCVOS J&F by number of scene changes, and LVOS v2 val J&F):

| Tracker | 0 changes | 1 change | ≥2 changes | Overall | LVOS v2 |
|---|---|---|---|---|---|
| SeC | 84.2 | 69.6 | 67.5 | 70.0 | 86.5 |
| SeC + VIGIL | **86.5** | **76.0** | **74.0** | **76.5** | **87.4** |
| SAM 2.1 | 79.4 | 58.5 | 52.4 | 58.2 | 84.1 |
| SAM 2.1 + VIGIL | **85.2** | **73.5** | **70.5** | **73.6** | **86.3** |

Failure detector alone, precision / recall (%) of failures that last at least 1 s:

| Tracker | SA-V test | LVOS v2 val | SeCVOS |
|---|---|---|---|
| SAM 3 | 44 / 86 | 58 / 79 | 34 / 76 |
| SAM 2.1 | 45 / 87 | 63 / 91 | 57 / 89 |
| SeC | 55 / 75 | 61 / 75 | 49 / 77 |

## Repository layout

```
vigil/
  run.py                 evaluation driver: propagation, detector, corrector calls, commitment
  sam3_tracker.py        SAM 3 loading, re-prompting, data loading and mask writing
  detector/              failure detector (training-free)
  corrector.py           VLM corrector: verdict, box and confidence
  corrector_prompt.py    corrector prompt
  corrector_views.py     frames and outlines shown to the corrector
  zoom.py                active zoom
  frame_selection.py     exemplar and context frames shown to the corrector
  transfer/              SAM 2.1 and SeC adapters and driver
scripts/                 one run script per benchmark, scoring scripts
```

## Installation

Tested with Python 3.12 and PyTorch 2.8. One 24 GB GPU is enough for SAM 3 and the corrector.

```bash
git clone https://github.com/facebookresearch/sam3
git -C sam3 checkout 11dec29
pip install -e sam3
pip install -r requirements.txt
```

SAM 3 weights are downloaded from [facebook/sam3](https://huggingface.co/facebook/sam3) on first use.

## Weights

The corrector weights (Qwen3.5-4B base and LoRA adapter) will be linked here upon publication.

```bash
hf download <weights-repo> --local-dir models/vigil-corrector
export CORRECTOR_BASE=models/vigil-corrector/base
export CORRECTOR_ADAPTER=models/vigil-corrector/adapter
```

## Data

| Benchmark | Source | Variable | Expected layout |
|---|---|---|---|
| SA-V test | [SA-V](https://ai.meta.com/datasets/segment-anything-video/) | `SAV_ROOT` | `JPEGImages_24fps/`, `Annotations_6fps/` |
| LVOS v2 val | [LVOS](https://github.com/LingyiHongfd/LVOS) | `LVOS_ROOT` | `valid/JPEGImages/`, `valid/Annotations/` |
| SeCVOS | [SeCVOS](https://huggingface.co/datasets/OpenIXCLab/SeCVOS) | `SECVOS_ROOT` | `JPEGImages/`, `Annotations/` |
| Cut-VOS | [Cut-VOS](https://huggingface.co/datasets/FudanCVL/Cut-VOS) | `CUTVOS_ROOT` | `frames/`, `masks/` |

## Evaluation

Each run script writes:

- `$OUTPUT_DIR/Annotations/`: predicted masks, in the benchmark's format;
- `$OUTPUT_DIR/results.json`: per-object results;
- `$OUTPUT_DIR/zoom_v3/`: the corrector's close-ups and call records.

Set `VIDEO_IDS_FILE` (one video id per line) to run a subset of the videos, for example to split a
benchmark across GPUs.

### SA-V test

```bash
export SAV_ROOT=/path/to/sav_test
export SAV_BENCH_ROOT=/path/to/sam2/sav_dataset
OUTPUT_DIR=out/sav bash scripts/run_sav.sh
```

`SAV_BENCH_ROOT` points at the official SA-V evaluator (`utils/sav_benchmark.py` in the
[SAM 2](https://github.com/facebookresearch/sam2) repository). The official J&F is written to
`results.json` (`official_J_and_F`).

### LVOS v2 val

```bash
export LVOS_ROOT=/path/to/LVOSv2
OUTPUT_DIR=out/lvos bash scripts/run_lvos.sh
git clone https://github.com/LingyiHongfd/lvos-evaluation
LVOS_EVAL=lvos-evaluation PRED_DIR=out/lvos/Annotations bash scripts/score_lvos.sh
```

### SeCVOS

```bash
export SECVOS_ROOT=/path/to/SeCVOS
OUTPUT_DIR=out/secvos bash scripts/run_secvos.sh
git clone https://github.com/OpenIXCLab/SeC
SEC_REPO=SeC PRED_DIR=out/secvos/Annotations bash scripts/score_secvos.sh
```

### Cut-VOS

```bash
export CUTVOS_ROOT=/path/to/Cut-VOS
OUTPUT_DIR=out/cutvos bash scripts/run_cutvos.sh
```

Score `out/cutvos/Annotations` with the official Cut-VOS evaluation
([project page](https://henghuiding.com/SAAS/)).

### SAM 2.1 and SeC

```bash
# SAM 2.1
git clone https://github.com/facebookresearch/sam2 && git -C sam2 checkout 2b90b9f
export SAM2_REPO=$PWD/sam2 SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt
PYTHONPATH=$SAM2_REPO TRACKER=sam2 DATASET=secvos OUTPUT_DIR=out/sam2_secvos bash scripts/run_transfer.sh

# SeC
git clone https://github.com/OpenIXCLab/SeC && git -C SeC checkout 0a797af
export SEC_REPO=$PWD/SeC SEC_CHECKPOINT=/path/to/SeC-4B
PYTHONPATH=$SEC_REPO TRACKER=sec DATASET=lvos OUTPUT_DIR=out/sec_lvos bash scripts/run_transfer.sh
```

`DATASET` is `secvos` or `lvos`. The outputs are scored as above.

## Using the failure detector with other trackers

The failure detector needs no training and no VLM. It runs per object and per frame during
propagation and reads only quantities that a SAM 2-style tracker already computes. Its constants are
fixed and were used unchanged for SAM 3, SAM 2.1 and SeC on all benchmarks, so a new tracker needs no
re-tuning.

It raises two kinds of alarm:

- **Wrong object.** The mask is non-empty, but the tracker has drifted to another object or to the
  background.
- **Missed object.** The mask is empty, but the object is probably still visible.

On an alarm, VIGIL calls the corrector on that frame. With another tracker, any recovery
(re-prompting, re-detection, a human check) can react in the same way.

<details>
<summary><b>Signals</b></summary>

For each object and frame, the detector reads the predicted mask and these signals:

| Signal | Source in the tracker |
|---|---|
| `pred_area` | number of pixels in the predicted mask (0 = the tracker reports the object absent) |
| `objectness_logit` | object-score logit of the mask decoder |
| `objectness_n` | sigmoid of `objectness_logit` |
| `eff_iou` | `max(2 * sigmoid(objectness_logit) - 1, 0)` times the decoder's predicted mask IoU |
| `mid_cos_anchor` | cosine between the frame's memory features averaged inside the mask and the same vector at the first tracked frame |
| `bank_eff_mean` | mean `eff_iou` of the frames in the tracker's memory bank |
| `hyp_consensus` | mean pairwise IoU of the decoder's three mask hypotheses (when `objectness_logit > 0`) |
| `acdd_iou` | IoU between the mask and a second decode of the frame that uses only the prompted frames' memory |
| `jb_iou_gt` | IoU between the prompt mask and a decode of the prompted frame that uses only this frame's memory |

The evidence score `s1` is the mean of `1 - x` over `eff_iou`, `objectness_n`, `mid_cos_anchor` and
`bank_eff_mean`. Missing signals are skipped (`ClosedLoopDetector.evidence_score`).

The last three signals are self-checks computed by `SelfCheckProbe`. It re-runs the tracker's
`track_step` with a restricted memory and reads the decoder outputs through `_forward_sam_heads`. The
self-check score is the mean of `1 - x` over them (`ClosedLoopDetector.self_check_score`).

Signals are computed only on frames with a non-empty mask.

</details>

<details>
<summary><b>Alarm rules</b></summary>

`FailureTrigger` turns the signals into the two alarms:

- **Wrong object (C1).** An episode opens when `s1 >= 0.06`. Over the episode, the detector accumulates
  `max(s1, self-check score) - 0.15`. It confirms the episode when the sum reaches 3 and the log mask
  area has changed by at least 0.2. The alarm fires when a confirmation comes with `s1 >= 0.24865`.
- **Missed object (A2).** While the mask is empty, the trigger polls every 0.5 s (12 frames at 24 fps,
  3 frames at 6 fps). The alarm fires when the object-score logit is at least -2.859375.

After a correction, propagation restarts from that frame with the new prompt, and both detector
states are reset.

</details>

<details>
<summary><b>Tracker interface</b></summary>

The signals use the SAM 2 video-predictor interface:

- `inference_state["output_dict"]` with per-frame outputs (`iou_score`, `eff_iou_score`,
  `maskmem_features`, `maskmem_pos_enc`) and `consolidated_frame_inds`;
- `track_step`, `_forward_sam_heads` and `_get_image_feature`;
- the memory-bank selection `frame_filter`, `num_maskmem` and `memory_temporal_stride_for_eval`.

SAM 3 provides all of them. For SAM 2.1 and SeC, `vigil/transfer/sam2_adapter.py` and
`vigil/transfer/sec_adapter.py` add the missing parts. They:

- store the best hypothesis IoU as `iou_score`;
- compute `eff_iou_score` with the formula above;
- implement `frame_filter` with the tracker's own memory-bank rule;
- keep one object per inference state;
- forward `_forward_sam_heads` so that the probe can wrap it.

Another SAM 2-family tracker needs the same thin adapter.

</details>

<details>
<summary><b>Example</b></summary>

Run from the repository root (or put it on `PYTHONPATH`) so that `vigil` can be imported.
`on_fire` receives `"C1"` (wrong object) or `"A2"` (missed object) and returns `True` if it changed the track.

```python
import numpy as np
import torch
import torch.nn.functional as F

from vigil.detector.closed_loop_detector import ABSENCE_W, ClosedLoopDetector, SelfCheckProbe
from vigil.detector.failure_trigger import FailureTrigger


def frame_signals(tracker, state, fidx, mask, logit, num_frames, anchor):
    od, cons = state["output_dict"], state["consolidated_frame_inds"]
    key = "cond_frame_outputs" if fidx in cons.get("cond_frame_outputs", set()) else "non_cond_frame_outputs"
    cur = od.get(key, {}).get(fidx)
    obj_n = float(torch.sigmoid(torch.tensor(logit)))
    rec = {"pred_area": int(mask.sum()), "objectness_logit": logit, "objectness_n": obj_n}
    if cur is not None and "iou_score" in cur:
        rec["eff_iou"] = max(2 * obj_n - 1, 0.0) * float(cur["iou_score"].float().flatten()[0])
    mem = None if cur is None else cur.get("maskmem_features")
    if mem is not None:
        m = torch.from_numpy(mask[None, None].astype(np.float32))
        sel = F.interpolate(m, size=mem.shape[-2:], mode="nearest").flatten().bool().to(mem.device)
        if sel.any():
            vec = mem.float().flatten(2)[0][:, sel].mean(dim=1)
            anchor.setdefault("vec", vec)
            rec["mid_cos_anchor"] = float(F.cosine_similarity(vec[None], anchor["vec"][None]))
    if getattr(tracker, "use_memory_selection", False):
        slots = tracker.frame_filter(od, False, fidx, num_frames, tracker.memory_temporal_stride_for_eval)
        ncf = od.get("non_cond_frame_outputs", {})
        effs = [ncf.get(t, {}).get("eff_iou_score") for t in slots[-(tracker.num_maskmem - 1) :]]
        effs = [float(e) for e in effs if e is not None]
        rec["bank_eff_mean"] = float(np.mean(effs)) if effs else None
    return rec, cur


def track(tracker, state, init_frame, init_mask, num_frames, fps, on_fire):
    poll = round(0.5 * fps)  # 12 frames at 24 fps, 3 at 6 fps
    det = ClosedLoopDetector(absence_w=ABSENCE_W)
    trig = FailureTrigger(commission="C1", absence="A2", wait_frames=poll, poll_frames=poll)
    probe = SelfCheckProbe(tracker, state, anchor_frame=init_frame, prompt_mask=init_mask, num_frames=num_frames)
    anchor = {}
    for fidx, obj_ids, _, video_res_masks, obj_scores in tracker.propagate_in_video(state, start_frame_idx=init_frame):
        mask = (video_res_masks[0, 0] > 0).cpu().numpy()  # one object per inference state
        logit = float(obj_scores.flatten()[0])
        rec, cur = {"pred_area": 0}, None
        if mask.any():
            probe.snapshot_main()
            rec, cur = frame_signals(tracker, state, fidx, mask, logit, num_frames, anchor)
            rec.update(probe.compute(fidx=fidx, pred_bin=mask, objness=logit, cur=cur))
        area = rec["pred_area"]
        out = trig.step(
            fidx,
            area,
            ClosedLoopDetector.evidence_score(rec) if area > 0 else None,
            det.step(fidx, rec) == "layer1_commission",
            objectness_logit=logit if trig.is_poll_frame(area) else None,
        )
        if out["fire"] is not None and on_fire(fidx, out["fire"]):  # "C1" or "A2"; True if the track was changed
            det.reset()
            trig.reset()
    probe.close()
```

</details>

## Citation

```bibtex
@inproceedings{vigil2027,
  title     = {Evidence-Driven Failure Diagnosis and Recovery for Video Object Segmentation},
  author    = {Anonymous},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

[CC BY-NC 4.0](LICENSE). SAM 3, SAM 2.1, SeC, Qwen3.5, SA-V, LVOS, SeCVOS and Cut-VOS are subject to their own licenses.
