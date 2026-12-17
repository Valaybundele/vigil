import math
import re

import cv2
from PIL import Image

OUT_LONG = 640
MAX_MAG = 6
FED_LONG = 1000
BUDGET = 2
VALID_MIN_SIDE_FED = 30
VALID_MAX_ASPECT = 100
TOOL_LINE = (
    "ZOOM (required): before answering you must request a close-up of the query frame. Reply with ONLY "
    "<zoom>[x1,y1,x2,y2]</zoom>: a box in normalised 0-1000 query-frame coordinates around what you need to check "
    "([0,0,1000,1000] = the full frame, for large objects). If the close-up does not show what you need, you may request "
    "one more (at most 2 in total). Then give your answer."
)
CONT_MORE = (
    "<image>Frame {n}: a CLOSE-UP of the query frame (Frame {q}), region {reg}, showing the box you requested. Close-ups left: {left}. "
    "Request another close-up or give your answer in the required format."
)
CONT_LAST = (
    "<image>Frame {n}: a CLOSE-UP of the query frame (Frame {q}), region {reg}, showing the box you requested. Close-ups left: 0. "
    "Give your answer in the required format."
)
_ZRE = re.compile(r"^<zoom>\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]\s*</zoom>$")


def add_tool_line(prompt):
    assert prompt.count("\nTASK:") == 1, "prompt must hold exactly one TASK block"
    return prompt.replace("\nTASK:", "\n" + TOOL_LINE + "\n\nTASK:", 1)


def zoom_text(box_n):
    return "<zoom>[{}, {}, {}, {}]</zoom>".format(*[min(1000, max(0, int(round(v)))) for v in box_n])


def parse_zoom(text):
    m = _ZRE.match(text.strip())
    if not m:
        return None
    b = [int(m.group(i)) for i in range(1, 5)]
    if not (0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000):
        return None
    return b


def region_n(reg, w, h):
    assert 0 <= reg[0] < reg[2] <= w and 0 <= reg[1] < reg[3] <= h, (reg, w, h)
    return "[{},{},{},{}]".format(
        *[int(round(v)) for v in (reg[0] * 1000 / w, reg[1] * 1000 / h, reg[2] * 1000 / w, reg[3] * 1000 / h)]
    )


def cont_text(n, q, left, reg_txt):
    assert 0 <= left < BUDGET, left
    assert re.fullmatch(r"\[\d+,\d+,\d+,\d+\]", reg_txt), reg_txt
    return (CONT_MORE if left > 0 else CONT_LAST).format(n=n, q=q, left=left, reg=reg_txt)


def region(box_n, w, h):
    assert box_n[0] < box_n[2] and box_n[1] < box_n[3], ("degenerate box", box_n)
    x0, y0 = max(0, int(math.floor(box_n[0] * w / 1000))), max(0, int(math.floor(box_n[1] * h / 1000)))
    x1, y1 = min(w, int(math.ceil(box_n[2] * w / 1000))), min(h, int(math.ceil(box_n[3] * h / 1000)))
    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    return x0, y0, x1, y1


def zoom_valid(reg, w, h):
    s = min(1.0, FED_LONG / max(w, h))
    fw, fh = (reg[2] - reg[0]) * s, (reg[3] - reg[1]) * s
    return min(fw, fh) > VALID_MIN_SIDE_FED and max(fw, fh) / min(fw, fh) <= VALID_MAX_ASPECT


def crop(frame, reg, mask, path, color=(255, 0, 0)):
    x0, y0, x1, y1 = reg
    L = max(x1 - x0, y1 - y0)
    s = min(MAX_MAG, max(OUT_LONG, min(L, FED_LONG)) / L)
    fw, fh = max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))
    out = cv2.resize(frame[y0:y1, x0:x1], (fw, fh), interpolation=cv2.INTER_LINEAR)
    if mask is not None:
        m = cv2.resize(mask[y0:y1, x0:x1], (fw, fh), interpolation=cv2.INTER_NEAREST)
        if m.any():
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cs, -1, color, 2)
    Image.fromarray(out).save(path, quality=90)
    return fw, fh
