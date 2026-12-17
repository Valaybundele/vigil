import math

import cv2
import numpy as np

# Frame-index rate and annotation stride per dataset.
DATASETS = {
    "sav": dict(idx_per_s=24, ann_stride=4),
    "lvos": dict(idx_per_s=6, ann_stride=1),
    "cutvos": dict(idx_per_s=6, ann_stride=1),
    "secvos": dict(idx_per_s=6, ann_stride=1),
}
EXEMPLAR_WINDOW = {
    "sav": dict(window=24, step=4, grid=4),
    "lvos": dict(window=6, step=1, grid=1),
    "secvos": dict(window=6, step=1, grid=1),
    "cutvos": dict(window=6, step=1, grid=1),
}
EXEMPLAR_EFF_MIN, EXEMPLAR_LCC_MIN, EXEMPLAR_EDGE_PX, PANEL_LONG = 0.8, 0.95, 3, 1000
MAX_CONTEXT = 32
MAX_IMAGES = 34
DENSE_OFFSETS_S = [0.167, 0.333, 0.500]
N_RECENT = 12
N_ANCHORS = 4


def fed_dims(w, h, resize=1000, max_pixels=602112):
    if max(w, h) > resize:
        sc = resize / max(w, h)
        w, h = int(w * sc), int(h * sc)
    if w * h > max_pixels:
        f = math.sqrt(max_pixels / (w * h))
        w, h = int(w * f), int(h * f)
    return w, h


def dataset_grid(dataset):
    return EXEMPLAR_WINDOW[dataset]["grid"]


def exemplar_window(dataset):
    return EXEMPLAR_WINDOW[dataset]["window"]


def mask_desc(m, W, H):
    area = float(m.sum())
    if area <= 0:
        return None
    ys, xs = np.nonzero(m)
    edge = bool(
        xs.min() < EXEMPLAR_EDGE_PX
        or ys.min() < EXEMPLAR_EDGE_PX
        or xs.max() > W - 1 - EXEMPLAR_EDGE_PX
        or ys.max() > H - 1 - EXEMPLAR_EDGE_PX
    )
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8, cv2.CV_32S)
    lcc = float(st[1:, cv2.CC_STAT_AREA].max() / area) if n > 1 else 0.0
    s = PANEL_LONG / float(max(W, H))
    return dict(
        area_panel=round(area * s * s, 1),
        edge=edge,
        lcc=round(lcc, 4),
        n_cc=int(n - 1),
        clean=(not edge) and lcc >= EXEMPLAR_LCC_MIN,
    )


def in_exemplar_window(t, seed, dataset):
    cfg = EXEMPLAR_WINDOW[dataset]
    return seed < t <= seed + cfg["window"] and (t - seed) % cfg["step"] == 0


def pick_exemplar(seed, seed_desc, cands, query_idx, lim_excl, dataset):
    """Largest clean, confident tracked view in the window after the initial frame, else the initial frame."""
    best = ("seed", seed, seed_desc) if seed_desc and seed_desc["clean"] else None
    for t in sorted(cands):
        if not in_exemplar_window(t, seed, dataset):
            continue
        if t >= query_idx or (lim_excl is not None and t >= lim_excl):
            continue
        d, eff, has = cands[t]
        if not has or d is None:
            continue
        if eff is None or eff < EXEMPLAR_EFF_MIN or not d["clean"]:
            continue
        if best is None or d["area_panel"] > best[2]["area_panel"]:
            best = ("sam3", t, d)
    if best is None:
        best = ("seed_fallback", seed, seed_desc)
    return best


def relaxed_exemplar(frames, pred_masks, seed, seed_area_panel, query_idx, video_w, video_h, dataset):
    win = exemplar_window(dataset)
    cands = []
    for t, rec in frames.items():
        if not (seed < t <= seed + win and t < query_idx):
            continue
        if not rec["has_prediction"]:
            continue
        bin_m = pred_masks.get(t)
        if bin_m is None:
            continue
        d = mask_desc(bin_m, video_w, video_h)
        if d is None:
            continue
        if d["lcc"] < EXEMPLAR_LCC_MIN:
            continue
        eff = rec.get("eff_iou_score")
        if eff is None or eff < EXEMPLAR_EFF_MIN:
            continue
        if d["area_panel"] <= seed_area_panel:
            continue
        cands.append((t, d["area_panel"]))
    if not cands:
        return None
    return max(cands, key=lambda x: x[1])[0]


def frame_record(frame_idx, bin_m, eff):
    has = bool(bin_m is not None and bin_m.any())
    bb = None
    if has:
        ys, xs = np.where(bin_m > 0)
        bb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    return dict(
        frame_idx=int(frame_idx),
        pred_bbox=bb,
        has_prediction=has,
        eff_iou_score=(round(float(eff), 4) if eff is not None and eff == eff else None),
    )


def _linspace_indices(n, k):
    out = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
    assert len(out) == k and out[0] == 0 and out[-1] == n - 1, (n, k, out)
    return out


def one_per_second_context(obj_frames, query_idx, exemplar_idx, seed_idx, dataset, k=MAX_CONTEXT):
    """One frame per second back from the query (all annotated frames if fewer than two), capped at k."""
    stride = DATASETS[dataset]["ann_stride"]
    step = DATASETS[dataset]["idx_per_s"]
    q, ex, sd = int(query_idx), int(exemplar_idx), int(seed_idx)

    by = {}
    for f in obj_frames:
        fi = int(f["frame_idx"])
        if fi % stride == 0 and sd <= fi < q and fi != ex:
            by[fi] = f

    all_fps = []
    t = q - step
    while t >= sd:
        if t in by:
            all_fps.append(t)
        t -= step
    all_fps.reverse()
    dense = False
    if len(all_fps) < 2:
        dense = True
        all_fps = sorted(by)

    capped = False
    if len(all_fps) <= k:
        chosen = list(all_fps)
    else:
        capped = True
        chosen = [all_fps[i] for i in _linspace_indices(len(all_fps), k)]

    assert len(chosen) == len(set(chosen)) and chosen == sorted(chosen), chosen
    assert all(sd <= f < q and f != ex and f % stride == 0 for f in chosen), (chosen, q, ex, sd)

    info = dict(
        n_cand=len(by),
        n_fps1_full=len(all_fps),
        selector="fps1c32",
        n_ctx=len(chosen),
        k=k,
        step=step,
        capped=capped,
        dense_fallback=dense,
        roles={str(f): "fps1" for f in chosen},
        n_boxless=sum(1 for f in chosen if by[f].get("pred_bbox") is None),
    )
    return [by[f] for f in chosen], info


def dense_offsets(dataset):
    idx_per_s = DATASETS[dataset]["idx_per_s"]
    stride = DATASETS[dataset]["ann_stride"]
    offsets = []
    for s in DENSE_OFFSETS_S:
        snapped = round(round(s * idx_per_s) / stride) * stride
        offsets.append(max(snapped, stride))
    return sorted(set(offsets))


def dense_recent(query_idx, exemplar_idx, seed_idx, dataset, frame_set):
    stride = DATASETS[dataset]["ann_stride"]
    q, ex, sd = int(query_idx), int(exemplar_idx), int(seed_idx)
    out = []
    for off in dense_offsets(dataset):
        fi = q - off
        if fi < sd or fi == ex or fi % stride != 0 or fi >= q or fi not in frame_set:
            continue
        out.append(fi)
    return sorted(out)


def merge_dense(fps_frames, dense_frames, max_images=MAX_IMAGES):
    fps_set = set(fps_frames)
    new_dense = [f for f in dense_frames if f not in fps_set]
    merged = sorted(fps_set | set(new_dense))
    n_dropped = 0
    excess = 2 + len(merged) - max_images
    if excess > 0:
        to_drop = set()
        for f in sorted(fps_frames):
            if len(to_drop) >= excess:
                break
            if f not in set(new_dense):
                to_drop.add(f)
        merged = sorted(f for f in merged if f not in to_drop)
        n_dropped = len(to_drop)
        assert 2 + len(merged) <= max_images, (len(merged), max_images)
    return merged, len(new_dense), n_dropped


def anchor_ctx(ctx, dense, info, n_recent=N_RECENT, n_anchors=N_ANCHORS):
    """Keep the n_recent latest context frames plus n_anchors evenly spaced older ones."""
    ctx = [int(f) for f in ctx]
    assert ctx == sorted(ctx), ctx
    n = len(ctx)

    if n <= n_recent:
        info = dict(
            info or {},
            ctx_anchor_n_recent=n,
            ctx_anchor_n_anchors=0,
            ctx_anchor_n_before=n,
            ctx_anchor_dropped=0,
            ctx_anchor_dense_dropped=0,
        )
        return ctx, info

    recent = ctx[-n_recent:]
    older = ctx[:-n_recent]
    if len(older) <= n_anchors:
        anchors = list(older)
    else:
        indices = np.round(np.linspace(0, len(older) - 1, n_anchors)).astype(int)
        anchors = [older[int(i)] for i in indices]

    result = anchors + recent
    assert result == sorted(result) and len(result) == len(set(result)), result

    dense_set = {int(f) for f in dense}
    dropped_set = set(ctx) - set(result)
    info = dict(
        info or {},
        ctx_anchor_n_recent=len(recent),
        ctx_anchor_n_anchors=len(anchors),
        ctx_anchor_n_before=n,
        ctx_anchor_dropped=n - len(result),
        ctx_anchor_dense_dropped=len(dense_set & dropped_set),
    )
    return result, info


def select_context(frame_recs, query_idx, exemplar_idx, seed_idx, dataset, ann_set):
    """Context frames for a corrector call: one per second, plus the most recent sub-second frames."""
    q = int(query_idx)
    q_anchor = q + (-q) % dataset_grid(dataset)
    recs_before_q = [f for fi, f in frame_recs.items() if fi < query_idx]
    sel, info = one_per_second_context(
        sorted(recs_before_q, key=lambda f: f["frame_idx"]), q_anchor, exemplar_idx, seed_idx, dataset
    )
    if q_anchor != q:
        info = dict(info, q_anchor=q_anchor)
    fps_fidxs = [int(f["frame_idx"]) for f in sel]

    dense = dense_recent(q_anchor, exemplar_idx, seed_idx, dataset, ann_set)
    merged, n_new, n_dropped = merge_dense(fps_fidxs, dense)
    if n_new > 0 or n_dropped > 0:
        assert all(int(f) < q for f in merged), (q, q_anchor, merged)
        merged, info = anchor_ctx(merged, dense, info)
        return merged, n_new, n_dropped, info
    assert all(int(f) < q for f in fps_fidxs), (q, q_anchor, fps_fidxs)
    fps_fidxs, info = anchor_ctx(fps_fidxs, dense, info)
    return fps_fidxs, 0, 0, info
