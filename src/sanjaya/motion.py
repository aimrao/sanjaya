"""9:16 reframing paths for video and smooth subpixel Ken Burns motion for photos."""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import cv2
import numpy as np
from PIL import Image

# ------------------------------------------------------------------------------------------
# Video reframing
# ------------------------------------------------------------------------------------------
MAX_PAN_PER_S = 0.12  # crop-centre speed limit, fraction of source width per second


def crop_path(track: list[list[float]], tag_x: float | None, in_s: float, out_s: float, speed: float,
              keyframes: int = 6) -> list[list[float]]:
    """Smoothed horizontal subject path in OUTPUT time: [[t_out, x_center 0..1], ...].

    ``track`` holds saliency samples ``[t_source, x]``; the tagger's ``subject_x`` (if any) anchors it."""
    pts = [(t, x) for t, x in track if in_s - 0.5 <= t <= out_s + 0.5]
    if not pts:
        x = tag_x if tag_x is not None else 0.5
        return [[0.0, float(x)]]
    ts = np.array([p[0] for p in pts])
    xs = np.array([p[1] for p in pts])
    if tag_x is not None:
        xs = 0.5 * xs + 0.5 * tag_x
    grid = np.linspace(in_s, out_s, max(2, keyframes * 4))
    vals = np.interp(grid, ts, xs)
    k = max(1, len(vals) // 4)
    vals = np.convolve(np.pad(vals, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    # speed limit (in source time), then strongly prefer a static or single-direction move
    dt = np.diff(grid)
    for i in range(1, len(vals)):
        lim = MAX_PAN_PER_S * dt[i - 1]
        vals[i] = vals[i - 1] + np.clip(vals[i] - vals[i - 1], -lim, lim)
    if np.ptp(vals) < 0.04:
        return [[0.0, float(np.mean(vals))]]
    sel = np.linspace(0, len(vals) - 1, keyframes).round().astype(int)
    return [[round(float((grid[i] - in_s) / speed), 3), round(float(vals[i]), 4)] for i in sel]


def crop_filter(src_w: int, src_h: int, out_w: int, out_h: int, path: list[list[float]]) -> str:
    """ffmpeg crop (+ nothing else) for a 9:16 window following ``path`` (output-time keyframes)."""
    target = out_w / out_h
    if src_w / src_h > target + 1e-3:
        cw = int(round(src_h * target / 2) * 2)
        ch = src_h
        if len(path) == 1:
            x = _clamp_px(path[0][1] * src_w - cw / 2, src_w - cw)
            return f"crop={cw}:{ch}:{x}:0"
        expr = _piecewise(path, src_w, cw)
        return f"crop={cw}:{ch}:'{expr}':0"
    if src_w / src_h < target - 1e-3:
        ch = int(round(src_w / target / 2) * 2)
        y = int(round((src_h - ch) * 0.4 / 2) * 2)  # slight upward bias keeps heads in frame
        return f"crop={src_w}:{ch}:0:{y}"
    return "null"


def _clamp_px(x: float, maxx: int) -> int:
    return int(min(max(0, round(x)), maxx))


def _piecewise(path: list[list[float]], src_w: int, cw: int) -> str:
    pts = [(t, x * src_w - cw / 2) for t, x in path]
    expr = f"{pts[-1][1]:.2f}"
    for (t0, x0), (t1, x1) in reversed(list(itertools.pairwise(pts))):
        span = max(t1 - t0, 1e-3)
        seg = f"({x0:.2f}+({x1 - x0:.2f})*(t-{t0:.3f})/{span:.3f})"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    return f"max(0,min({src_w - cw},{expr}))"


# ------------------------------------------------------------------------------------------
# Ken Burns
# ------------------------------------------------------------------------------------------
def _ease(p: np.ndarray | float) -> np.ndarray | float:
    """Mostly linear (keeps momentum across beat cuts) with softened ends."""
    s = 0.5 - 0.5 * np.cos(np.pi * p)
    return 0.7 * p + 0.3 * s


def kenburns_rects(img_w: int, img_h: int, out_w: int, out_h: int, motion: str, subject_x: float,
                   frames: int, zoom: float = 1.12, pan: float = 0.22) -> np.ndarray:
    """(frames, 4) float crop rectangles (x, y, w, h) in image pixels."""
    target = out_w / out_h
    if img_w / img_h > target:
        bh, bw = float(img_h), img_h * target
    else:
        bw, bh = float(img_w), img_w / target
    cx_sub = min(max(subject_x * img_w, bw / 2), img_w - bw / 2)
    cy_mid = img_h / 2 if bh >= img_h else min(max(img_h * 0.45, bh / 2), img_h - bh / 2)
    p = _ease(np.linspace(0.0, 1.0, max(frames, 1)))
    if motion in ("zoom_in", "zoom_out", "none"):
        s0, s1 = (1.0, 1.0 / zoom) if motion == "zoom_in" else ((1.0 / zoom, 1.0) if motion == "zoom_out" else (1 / 1.04, 1 / 1.04))
        scale = s0 + (s1 - s0) * p
        w, h = bw * scale, bh * scale
        # drift from the base centre toward the subject while zooming in (reverse when zooming out)
        base_cx = img_w / 2 if bw < img_w else cx_sub
        a, b = (base_cx, cx_sub) if motion != "zoom_out" else (cx_sub, base_cx)
        cx = a + (b - a) * p
        cy = np.full_like(p, cy_mid)
    else:
        s = 1.0 / 1.06
        w, h = np.full_like(p, bw * s), np.full_like(p, bh * s)
        if motion in ("pan_left", "pan_right"):
            room = img_w - bw * s
            travel = min(room, bw * pan * 2)
            mid = min(max(cx_sub, travel / 2 + bw * s / 2), img_w - travel / 2 - bw * s / 2)
            start, end = mid - travel / 2, mid + travel / 2
            if motion == "pan_left":  # camera moves left = content moves right
                start, end = end, start
            cx, cy = start + (end - start) * p, np.full_like(p, cy_mid)
        else:
            room = img_h - bh * s
            travel = min(room, bh * pan)
            start, end = cy_mid - travel / 2, cy_mid + travel / 2
            if motion == "pan_up":
                start, end = end, start
            cy, cx = start + (end - start) * p, np.full_like(p, cx_sub)
    x = np.clip(cx - w / 2, 0, img_w - w)
    y = np.clip(cy - h / 2, 0, img_h - h)
    return np.stack([x, y, w, h], axis=1)


def kenburns_frames(img: Image.Image, out_w: int, out_h: int, motion: str, subject_x: float,
                    frames: int) -> Iterator[np.ndarray]:
    """Yield ``frames`` RGB uint8 frames (out_h, out_w, 3) with subpixel-accurate motion."""
    rgb = np.asarray(img.convert("RGB"))
    ih, iw = rgb.shape[:2]
    rects = kenburns_rects(iw, ih, out_w, out_h, motion, subject_x, frames)
    # pre-scale once so the smallest crop maps to ~1:1 (avoids aliasing and keeps warps cheap)
    min_w = float(rects[:, 2].min())
    pre = min(1.0, (out_w * 1.05) / min_w)
    if pre < 0.999:
        rgb = cv2.resize(rgb, (max(1, round(iw * pre)), max(1, round(ih * pre))), interpolation=cv2.INTER_AREA)
        rects = rects * pre
    for x, y, w, h in rects:
        sx, sy = out_w / w, out_h / h
        m = np.array([[sx, 0, -x * sx], [0, sy, -y * sy]], dtype=np.float64)
        yield cv2.warpAffine(rgb, m, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
