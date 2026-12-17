import hashlib
import random
import re

# The prompt is built as a base text plus edits, in the order the training prompts were built.
CONTEXT_CLAUSE = "selected from frames where the tracker reported high confidence."
CONTEXT_CLAUSE_1FPS = (
    "selected at approximately one frame per second spanning the tracked history before the query (every annotated frame "
    "when that history is shorter than two seconds); a frame with no red outline is one where the tracker produced no "
    "segmentation."
)
CONTEXT_CLAUSE_DENSE = (
    "selected at approximately one frame per second spanning the tracked history "
    "before the query, supplemented by the most recent sub-second frames before the "
    "query when available (every annotated frame when that history is shorter than "
    "two seconds); a frame with no red outline is one where the tracker produced no "
    "segmentation."
)
GT_PHRASE, GT_PHRASE_NEW = "exact shape (ground truth).", "shape."
ORDER, ORDER_NEW = (
    "frames from one video, in time order.",
    "frames from one video. Frame 1 is an example view of the TARGET; the frames after it are in time order.",
)
ANSWER_SPEC = '<answer>{"verdict": "correct"|"wrong", "visible": true|false, "box_2d": [x1,y1,x2,y2]}</answer>'
ANSWER_SPEC_NEW = (
    '<answer>{"verdict": "correct"|"wrong", "visible": true|false, "box_2d": [x1,y1,x2,y2], "ctx": [1|0, ...]}</answer>'
)
CTX_SPEC_LINE = (
    "ctx lists one value per earlier frame (frames 2 to N-1, in order): 1 if the tracker was right on that frame (its RED OUTLINE "
    "on the TARGET, or no outline while the target is not visible), 0 if it was wrong."
)
TRAIL_BLANK = "box trail: unavailable"

FUTURE_LINE = (
    "- Frame {n} (t={t}) [future]: captured {dt} frames AFTER the query frame "
    "-- the RED OUTLINE is the tracker's PREDICTED segmentation for this future frame (it "
    "may be wrong)."
)
FUTURE_LINE_ABSENT = (
    "- Frame {n} (t={t}) [future]: captured {dt} frames AFTER the query frame "
    "-- the tracker predicts the object is NOT VISIBLE here (no outline drawn)."
)
FUTURE_GUIDANCE = (
    "The [future] frames come AFTER the query frame in the video and show the "
    "tracker's CONTINUED predictions drawn as a RED OUTLINE. A correct track "
    "stays on the same object through the futures; a wrong query outline usually "
    "stays wrong or drifts further. Do NOT treat the future outlines as ground "
    "truth -- they come from the same tracker being verified -- and answer ONLY "
    "for the query frame."
)
TIME_NOTE = (
    " Each frame's time is given in seconds on the video clock (not relative to the query frame); "
    "the difference between two times is the real time between those frames."
)

_TASK_MARKER = "\n\nTASK:"
_SHOWN_RE = re.compile(r"You are shown (\d+) frames from one video")
_CTX_RANGE_RE = re.compile(r"ctx lists one value per earlier frame \(frames 2 to (N-1|\d+), in order\)")
_FIRST = re.compile(
    r"^You are shown (\d+) frames from one video\. Frame 1 is an example view of the TARGET; "
    r"the frames after it are in time order\.$"
)
_EX = re.compile(r"\n- Frame 1 \(t=(\d+)\): ")
_CTX = re.compile(r"\n- Frames 2-(\d+) \(t=([0-9, ]+)\): ")
_Q = re.compile(r"\n- Frame (\d+) \(t=(\d+), the query frame\)")
_FUT = re.compile(r"\n- Frame (\d+) \(t=(\d+)\) \[future\]: captured (\d+) frames AFTER")
_ZEX = re.compile(r"\n- Frame (\d+): a CLOSE-UP of Frame 1,")
_ZQ = re.compile(r"\n- Frame (\d+): a CLOSE-UP of the query frame \(Frame (\d+)\)")


def _base_prompt(num_images, t_exemplar, t_context, t_query, trail, query_marked):
    n_ctx = len(t_context)
    n_main = 2 + n_ctx
    lines = [
        f"You are shown {num_images} frames from one video, in time order.",
        f"- Frame 1 (t={t_exemplar}): the TARGET object, drawn with a GREEN OUTLINE around its "
        f"exact shape (ground truth). This is the object you must follow — nothing else.",
        f"- Frames 2-{n_main - 1} (t={', '.join(str(t) for t in t_context)}): earlier frames with "
        f"the tracker's own segmentation drawn as a RED OUTLINE, selected from frames where the "
        f"tracker reported high confidence.",
        f"- Frame {n_main} (t={t_query}, the query frame): the current frame. "
        + (
            "A RED OUTLINE shows what the tracker is segmenting right now."
            if query_marked
            else "The tracker produced NO segmentation here, so there is no red outline."
        ),
        "",
        f"Tracker outline trail (normalised 0-1000 bounding extents of the drawn outlines): {trail}",
        "",
        "TASK: Judge the tracker's state on the query frame AND report the target's visibility.",
        '- verdict "correct": the tracker is right — its RED OUTLINE encloses the TARGET and '
        "follows its shape, OR it shows no outline and the target is genuinely not visible.",
        '- verdict "wrong": the tracker is on the wrong object, badly misshapen, missing while '
        "the target is visible, or showing an outline while the target is absent.",
        "",
        'Answer with ONLY: <answer>{"verdict": "correct"|"wrong", "visible": true|false, '
        '"box_2d": [x1,y1,x2,y2]}</answer>',
        "box_2d is a BOUNDING BOX in normalised 0-1000 full-frame coordinates enclosing the "
        "TARGET (not an outline), or [0,0,0,0] when the target is not visible.",
    ]
    return "\n".join(lines)


def build_prompt(num_images, video_frame_indices, frame_bboxes):
    """Corrector prompt: exemplar, context frames and query frame (boxes in normalised 0-1000 coordinates)."""
    fidxs = [int(t) for t in video_frame_indices]
    boxes = [None if b is None else [max(0, min(1000, int(v))) for v in b] for b in frame_bboxes]
    t_ex, t_ctx, t_query = fidxs[0], fidxs[1:-1], fidxs[-1]
    ctx_boxes, q_box = boxes[1:-1], boxes[-1]
    assert len(t_ctx) == len(ctx_boxes) and num_images == len(t_ctx) + 2, (num_images, t_ctx)

    trail = " -> ".join(f"t={t} {b if b is not None else 'none'}" for t, b in zip(t_ctx, ctx_boxes))
    if q_box is not None:
        trail += (" | " if trail else "") + f"query t={t_query} {q_box}"
    assert trail, "empty trail"

    text = _base_prompt(num_images, t_ex, t_ctx, t_query, trail, q_box is not None)
    assert text.count(CONTEXT_CLAUSE) == 1
    text = text.replace(CONTEXT_CLAUSE, CONTEXT_CLAUSE_1FPS)
    assert text.count(GT_PHRASE) == 1 and f"(t={t_ex})" in text, "exemplar phrase / frame not found once"
    text = text.replace(GT_PHRASE, GT_PHRASE_NEW)
    assert list(t_ctx) == sorted(set(t_ctx)) and all(t < t_query for t in t_ctx) and t_ex < t_query, (
        t_ctx,
        t_ex,
        t_query,
    )
    assert text.count(ORDER) == 1
    text = text.replace(ORDER, ORDER_NEW)
    assert text.count(ANSWER_SPEC) == 1, "answer spec not found once"
    text = text.replace(ANSWER_SPEC, ANSWER_SPEC_NEW).rstrip() + "\n" + CTX_SPEC_LINE
    user = "<image>" * num_images + "\n" + text
    assert user.count(trail) == 1, "trail payload not unique"
    return user.replace(trail, TRAIL_BLANK, 1)


def use_dense_clause(prompt):
    assert prompt.count(CONTEXT_CLAUSE_1FPS) == 1, "context clause not found once"
    return prompt.replace(CONTEXT_CLAUSE_1FPS, CONTEXT_CLAUSE_DENSE, 1)


def add_future_frames(prompt, num_prior_images, future_frame_indices, query_frame_idx, future_has_pred):
    k = len(future_frame_indices)
    if k == 0:
        return prompt
    assert len(future_has_pred) == len(future_frame_indices), (
        f"future_has_pred length {len(future_has_pred)} != future_frame_indices length {len(future_frame_indices)}"
    )
    assert all(fi > query_frame_idx for fi in future_frame_indices), (
        f"future frame indices must be strictly after query {query_frame_idx}, got {future_frame_indices}"
    )
    lines = []
    for i, (fidx, hp) in enumerate(zip(future_frame_indices, future_has_pred)):
        tmpl = FUTURE_LINE if hp else FUTURE_LINE_ABSENT
        lines.append(tmpl.format(n=num_prior_images + i + 1, t=fidx, dt=fidx - query_frame_idx))
    block = "\n".join(lines) + "\n\n" + FUTURE_GUIDANCE

    tok = "<image>"
    lead = tok * num_prior_images
    assert prompt.startswith(lead), f"expected {num_prior_images} leading <image> tokens"
    assert not prompt.startswith(lead + tok), f"found more than {num_prior_images} leading <image> tokens"
    assert _TASK_MARKER in prompt, "prompt missing TASK marker"

    body = prompt[len(lead) :]
    body = body.replace(_TASK_MARKER, "\n" + block + _TASK_MARKER, 1)
    m = _SHOWN_RE.search(body)
    assert m, "prompt missing 'You are shown N frames from one video'"
    old_n = int(m.group(1))
    assert old_n == num_prior_images, f"shown count {old_n} != num_prior_images {num_prior_images}"
    body = body.replace(m.group(0), f"You are shown {old_n + k} frames from one video", 1)
    cm = _CTX_RANGE_RE.search(body)
    if cm:
        body = body.replace(cm.group(0), cm.group(0).replace(cm.group(1), str(num_prior_images - 1)), 1)
    assert "to N-1," not in body, "unreplaced N-1 in ctx range"
    return lead + tok * k + body


def add_exemplar_closeup(prompt, n_now, n_main):
    tok = "<image>"
    lead = tok * n_now
    assert prompt.startswith(lead) and not prompt.startswith(lead + tok), f"expected {n_now} leading <image> tokens"
    body = prompt[len(lead) :]
    assert _TASK_MARKER in body, "prompt missing TASK marker"
    line = f"- Frame {n_now + 1}: a CLOSE-UP of Frame 1, magnified around the TARGET's GREEN OUTLINE.\n"
    body = body.replace(_TASK_MARKER, "\n" + line + _TASK_MARKER, 1)
    m = _SHOWN_RE.search(body)
    assert m and int(m.group(1)) == n_now, "frame count mismatch"
    body = body.replace(m.group(0), f"You are shown {n_now + 1} frames from one video", 1)
    cm = _CTX_RANGE_RE.search(body)
    if cm:
        if cm.group(1) == "N-1":
            body = body.replace(cm.group(0), cm.group(0).replace("N-1", str(n_main - 1)), 1)
        else:
            assert int(cm.group(1)) == n_main - 1, ("ctx range", cm.group(1), n_main)
    assert "to N-1," not in body, "unreplaced N-1 in ctx range"
    return lead + tok + body


def clock_offset(prompt):
    """Per-prompt clock offset in [0, 300] s, a deterministic function of the prompt text."""
    sample_id = "evalclock|" + hashlib.sha256(prompt.encode()).hexdigest()
    rng = random.Random(int(hashlib.sha256((sample_id + "clock").encode()).hexdigest(), 16))
    return round(rng.uniform(0.0, 300.0), 1)


def _parse_frames(user):
    m = re.match(r"^((?:<image>)+)\n", user)
    assert m, "no leading <image> block"
    n = m.group(1).count("<image>")
    body = user[m.end() :]
    assert "<image>" not in body, "an <image> placeholder outside the leading block"
    first = body.split("\n", 1)[0]
    fm = _FIRST.match(first)
    assert fm and int(fm.group(1)) == n, ("first line", first[:120], n)
    ex = _EX.findall(body)
    assert len(ex) == 1, ("exemplar line", ex)
    cx = _CTX.findall(body)
    assert len(cx) == 1, ("context line", cx)
    q = _Q.findall(body)
    assert len(q) == 1, ("query line", q)
    k_last = int(cx[0][0])
    ctx = [int(x) for x in cx[0][1].split(", ")]
    n_main = int(q[0][0])
    t_q = int(q[0][1])
    t_ex = int(ex[0])
    assert n_main == k_last + 1 and len(ctx) == n_main - 2, ("slot numbers", k_last, n_main, len(ctx))
    assert ctx == sorted(set(ctx)) and ctx[-1] < t_q and t_ex < t_q, ("time order", t_ex, ctx, t_q)
    fut = [(int(a), int(b), int(c)) for a, b, c in _FUT.findall(body)]
    for i, (num, t, dt) in enumerate(fut):
        assert num == n_main + 1 + i and dt == t - t_q and t > t_q, ("future line", fut)
    nf = len(fut)
    zex = [int(x) for x in _ZEX.findall(body)]
    zq = [(int(a), int(b)) for a, b in _ZQ.findall(body)]
    assert zex == [n_main + nf + 1], ("exemplar close-up", zex)
    assert zq in ([], [(n_main + nf + 2, n_main)]), ("query close-up", zq)
    assert n == n_main + nf + 1 + len(zq), ("image count", n, n_main, nf, len(zq))
    assert body.count("t=") == 3 + nf, ("unconverted t= occurrences", body.count("t="), 3 + nf)
    return dict(n=n, body=body, t_ex=t_ex, ctx=ctx, t_q=t_q, n_main=n_main, fut=fut, zq=bool(zq))


def add_clock_tags(user, fps, offset):
    """Replace frame indices by times in seconds on the video clock and put one header per image."""
    assert fps > 0 and offset >= 0, (fps, offset)
    P = _parse_frames(user)

    def f(t):
        return f"{offset + t / fps:.1f}"

    s_ex, s_ctx, s_q = f(P["t_ex"]), [f(t) for t in P["ctx"]], f(P["t_q"])
    s_fut = [f(t) for _, t, _ in P["fut"]]
    d_fut = [f"{(t - P['t_q']) / fps:.1f}" for _, t, _ in P["fut"]]
    nm, nf = P["n_main"], len(P["fut"])
    heads = [f"Frame 1 <{s_ex} seconds>: <image>"] + [
        f"Frame {2 + i} <{s} seconds>: <image>" for i, s in enumerate(s_ctx)
    ]
    heads += [f"Frame {nm} <{s_q} seconds>: <image>"] + [
        f"Frame {nm + 1 + i} <{s} seconds>: <image>" for i, s in enumerate(s_fut)
    ]
    heads += [f"Frame {nm + nf + 1} (close-up of Frame 1): <image>"]
    if P["zq"]:
        heads += [f"Frame {nm + nf + 2} (close-up of Frame {nm}): <image>"]
    assert len(heads) == P["n"]
    first, rest = P["body"].split("\n", 1)
    body = first + TIME_NOTE + "\n" + rest
    body = _EX.sub(lambda m: f"\n- Frame 1 (t={s_ex} s): ", body, count=1)
    body = _CTX.sub(lambda m: f"\n- Frames 2-{nm - 1} (t={', '.join(s_ctx)} s): ", body, count=1)
    body = _Q.sub(lambda m: f"\n- Frame {nm} (t={s_q} s, the query frame)", body, count=1)
    it = iter(zip(s_fut, d_fut))
    body = _FUT.sub(
        lambda m: (lambda s, d: f"\n- Frame {m.group(1)} (t={s} s) [future]: captured {d} s AFTER")(*next(it)), body
    )
    out = "\n".join(heads) + "\n" + body
    assert out.count("<image>") == P["n"], "placeholder count changed"
    assert len(re.findall(r"<\d+\.\d seconds>", out)) == P["n"] - 1 - int(P["zq"]), "tag count"
    assert "-" not in "".join(re.findall(r"<[^>]* seconds>", out)), "negative clock tag"
    assert not re.search(r"t=\d+[,)]", out) and "frames AFTER the query frame" not in out, "unconverted frame index"
    return out
