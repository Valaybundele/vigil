import io
import logging

import cv2
import numpy as np
from PIL import Image as PILImage

from frame_selection import fed_dims

logger = logging.getLogger(__name__)

GREEN = (0, 255, 0)
RED = (255, 0, 0)
RESIZE = 1000
CLOSEUP_SIDE = 640
CLOSEUP_MAG_MAX = 6.0
CLOSEUP_RING = 1.5
CONTOUR_THICKNESS = 2


def _resize_dims(w, h, max_dim):
    if max(w, h) <= max_dim:
        return w, h
    scale = max_dim / max(w, h)
    return int(w * scale), int(h * scale)


def _resize_bbox(bbox, original_size, new_size):
    if not bbox or len(bbox) != 4:
        return [0, 0, 0, 0]
    x_scale = new_size[0] / original_size[0]
    y_scale = new_size[1] / original_size[1]
    x1, y1, x2, y2 = bbox
    return [int(x1 * x_scale), int(y1 * y_scale), int(x2 * x_scale), int(y2 * y_scale)]


def _draw_box(frame, bbox, color, thickness):
    out = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = out.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return out
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def _contour_thickness(mask, floor_px=20):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return CONTOUR_THICKNESS
    side = min(int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1)
    return 1 if side <= floor_px else CONTOUR_THICKNESS


def _draw_mask_contours(frame, mask, color, thickness):
    if mask.max() == 0:
        return frame, 0
    contours, _ = cv2.findContours(np.uint8(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return frame, 0
    out = np.ascontiguousarray(frame)
    for contour in contours:
        cv2.drawContours(out, [contour], -1, color, thickness)
    return out, len(contours)


def save_panel(frame_rgb, mask, bbox, color, output_path, resize):
    """Resized frame with the mask outline (or the box if there is no mask), saved as JPEG."""
    frame_rgb = frame_rgb.copy()
    if mask is not None:
        mask = np.ascontiguousarray(mask).astype(np.uint8)
    oh, ow = frame_rgb.shape[:2]
    nw, nh = _resize_dims(ow, oh, resize)
    if (nw, nh) != (ow, oh):
        frame_rgb = cv2.resize(frame_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        if bbox is not None:
            bbox = _resize_bbox(bbox, (ow, oh), (nw, nh))
    if mask is not None and mask.shape[:2] != frame_rgb.shape[:2]:
        logger.warning("mask %s does not match frame %s; drawing the box", mask.shape[:2], frame_rgb.shape[:2])
        mask = None
    n = 0
    if mask is not None:
        frame_rgb, n = _draw_mask_contours(frame_rgb, mask, color, _contour_thickness(mask))
    if n == 0 and bbox is not None:
        t = 1 if min(bbox[2] - bbox[0], bbox[3] - bbox[1]) <= 20 else 3
        frame_rgb = _draw_box(frame_rgb, bbox, color, t)
    PILImage.fromarray(frame_rgb).save(output_path, quality=90)


def _jpeg_roundtrip(pil_img, quality=90):
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return PILImage.open(buf).copy()


def _draw_contour(frame_rgb, mask, color, thickness=None):
    if thickness is None:
        thickness = _contour_thickness(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        frame_rgb = frame_rgb.copy()
        cv2.drawContours(frame_rgb, contours, -1, color, thickness)
    return frame_rgb


def mask_box(mask):
    ys, xs = np.nonzero(mask)
    assert len(xs), "empty mask"
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def fed_scale(W, H):
    fw, _ = fed_dims(W, H, RESIZE)
    return fw / W


def closeup_region(box, W, H, scale):
    bw, bh = box[2] - box[0], box[3] - box[1]
    side = max(CLOSEUP_RING * max(bw, bh), CLOSEUP_SIDE / (CLOSEUP_MAG_MAX * scale))
    side = int(round(min(side, min(W, H))))
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(round(min(max(cx - side / 2, 0), W - side)))
    y0 = int(round(min(max(cy - side / 2, 0), H - side)))
    assert 0 <= x0 and x0 + side <= W and 0 <= y0 and y0 + side <= H, (x0, y0, side, W, H)
    return x0, y0, side


def closeup(frame_rgb, reg, mask, color):
    """Square close-up of the region, magnified to 640 x 640, with the mask outline."""
    x0, y0, s = reg
    crop = cv2.resize(frame_rgb[y0 : y0 + s, x0 : x0 + s], (CLOSEUP_SIDE, CLOSEUP_SIDE), interpolation=cv2.INTER_LINEAR)
    if mask is not None:
        m = cv2.resize(mask[y0 : y0 + s, x0 : x0 + s], (CLOSEUP_SIDE, CLOSEUP_SIDE), interpolation=cv2.INTER_NEAREST)
        if m.any():
            crop = _draw_contour(crop, m, color, 2)
    return _jpeg_roundtrip(PILImage.fromarray(crop))


def future_panel(frame_rgb, mask, resize=RESIZE):
    h, w = frame_rgb.shape[:2]
    sc = resize / max(w, h)
    if sc < 1.0:
        frame_rgb = cv2.resize(frame_rgb, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_NEAREST)
    if mask is not None and mask.any():
        frame_rgb = _draw_contour(frame_rgb, mask, RED)
    return _jpeg_roundtrip(PILImage.fromarray(frame_rgb))
