"""Deterministic quality control of a rendered reel."""

from __future__ import annotations

import re
from pathlib import Path

from .config import Config
from .timeline import Timeline
from .util import ffprobe_json, run


def _ratio(s: str | None) -> float:
    if not s or "/" not in s:
        return float(s or 0)
    a, b = s.split("/")
    return float(a) / float(b) if float(b) else 0.0


def probe_spec(path: Path, tl: Timeline, cfg: Config, expect_audio: bool) -> list[str]:
    issues = []
    pj = ffprobe_json(path)
    v = next((s for s in pj["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in pj["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        return ["no video stream"]
    if (v["width"], v["height"]) != (tl.width, tl.height):
        issues.append(f"resolution {v['width']}x{v['height']} != {tl.width}x{tl.height}")
    if abs(_ratio(v.get("r_frame_rate")) - tl.fps) > 1e-3 or abs(_ratio(v.get("avg_frame_rate")) - tl.fps) > 0.01:
        issues.append(f"frame rate {v.get('r_frame_rate')}/{v.get('avg_frame_rate')} is not {tl.fps} CFR")
    if v.get("codec_name") not in ("h264", "hevc"):
        issues.append(f"codec {v.get('codec_name')}")
    if v.get("codec_name") == "h264" and v.get("profile") not in ("High", "Main", "Constrained Baseline"):
        issues.append(f"H.264 profile {v.get('profile')}")
    if v.get("pix_fmt") not in ("yuv420p", "nv12", "vaapi"):
        issues.append(f"pix_fmt {v.get('pix_fmt')} (Instagram expects 8-bit 4:2:0)")
    for key in ("color_primaries", "color_transfer", "color_space"):
        if v.get(key) != "bt709":
            issues.append(f"{key}={v.get(key)} (expected bt709)")
    nb = int(v.get("nb_frames") or 0)
    if nb and nb != tl.total_frames:
        issues.append(f"{nb} frames, expected {tl.total_frames}")
    if expect_audio:
        if a is None:
            issues.append("no audio stream")
        else:
            if a.get("codec_name") != "aac" or int(a.get("sample_rate", 0)) != 48000:
                issues.append(f"audio {a.get('codec_name')} {a.get('sample_rate')} Hz (expected AAC 48 kHz)")
    elif a is not None:
        issues.append("no-music export unexpectedly has audio")
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    if head.find(b"moov") < 0 or (head.find(b"mdat") >= 0 and head.find(b"moov") > head.find(b"mdat")):
        issues.append("moov atom not at the start (+faststart missing)")
    dur = tl.total_frames / tl.fps
    if not 3 <= dur <= 180:
        issues.append(f"duration {dur:.1f}s outside 3-180 s")
    return issues


def detect_intervals(path: Path) -> dict:
    res = run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-vf",
               "blackdetect=d=0.1:pic_th=0.95:pix_th=0.08,freezedetect=n=-55dB:d=0.6", "-an", "-f", "null", "-"],
              check=False)
    err = res.stderr.decode(errors="replace")
    black = [(float(a), float(b)) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", err)]
    freezes = [float(x) for x in re.findall(r"freeze_duration: ([\d.]+)", err)]
    return {"black": black, "freezes": freezes}


def loudness(path: Path) -> dict:
    res = run(["ffmpeg", "-nostdin", "-v", "info", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true",
               "-f", "null", "-"], check=False)
    err = res.stderr.decode(errors="replace")
    summary = err[err.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", summary)
    tp = re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary)
    return {"integrated_lufs": float(i.group(1)) if i else None, "true_peak_dbtp": float(tp.group(1)) if tp else None}


def run_qc(reel_dir: Path, tl: Timeline, cfg: Config, text_boxes: list[dict]) -> dict:
    from .text import TextBox, check_safe_zone

    out: dict = {"issues": [], "warnings": []}
    reel, nomusic = reel_dir / "reel.mp4", reel_dir / "reel_nomusic.mp4"
    main = reel if reel.exists() else nomusic
    out["spec"] = probe_spec(main, tl, cfg, expect_audio=main == reel)
    out["issues"] += out["spec"]
    if reel.exists():
        out["issues"] += [f"no-music: {x}" for x in probe_spec(nomusic, tl, cfg, expect_audio=False)]
        lo = loudness(reel)
        out["loudness"] = lo
        if lo["integrated_lufs"] is not None and abs(lo["integrated_lufs"] - cfg.reel.loudness_lufs) > 1.5:
            out["warnings"].append(f"integrated loudness {lo['integrated_lufs']} LUFS (target {cfg.reel.loudness_lufs})")
        if lo["true_peak_dbtp"] is not None and lo["true_peak_dbtp"] > cfg.reel.true_peak_db + 0.5:
            out["issues"].append(f"true peak {lo['true_peak_dbtp']} dBTP exceeds {cfg.reel.true_peak_db}")
    det = detect_intervals(main)
    out["black"], out["freezes"] = det["black"], det["freezes"]
    if det["black"]:
        out["issues"].append(f"black frames at {det['black'][:3]}")
    long_freezes = [f for f in det["freezes"] if f >= 1.2]
    if long_freezes:
        out["warnings"].append(f"frozen picture for {long_freezes[:3]} s")
    out["max_cut_error_s"] = tl.max_cut_error_s
    out["max_cut_error_frames"] = round(tl.max_cut_error_s * tl.fps, 3)
    if tl.max_cut_error_s > 0.5 / tl.fps + 1e-9:
        out["issues"].append(f"cut-to-beat error {tl.max_cut_error_s * 1000:.1f} ms exceeds half a frame")
    boxes = [TextBox(role=b["role"], text=b["text"], x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"])
             for b in text_boxes if not b.get("cover")]
    viol = check_safe_zone(boxes, tl.width, tl.height, cfg.reel.safe_zone)
    out["text"] = {"boxes": text_boxes, "violations": viol}
    out["issues"] += viol
    out["passed"] = not out["issues"]
    return out
