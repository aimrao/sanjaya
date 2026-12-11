"""Colour pipeline: HDR (HLG/PQ/Dolby Vision) tone mapping and Apple Log LUTs -> SDR BT.709.

Builds ffmpeg filter chains based on what the local ffmpeg supports:
libplacebo (Vulkan) > zscale + tonemap > colorspace fallback.
"""

from __future__ import annotations

import fnmatch
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import ColorCfg
from .util import log, run

BT709_PARAMS = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"


@lru_cache(maxsize=1)
def ffmpeg_filters() -> frozenset[str]:
    try:
        out = run(["ffmpeg", "-hide_banner", "-filters"]).stdout.decode()
    except Exception:
        return frozenset()
    names = set()
    for line in out.splitlines():
        m = re.match(r"^\s*[TSC.|]{2,3}\s+(\S+)\s+\S+->\S+", line)
        if m:
            names.add(m.group(1))
    return frozenset(names)


@lru_cache(maxsize=1)
def ffmpeg_encoders() -> frozenset[str]:
    try:
        out = run(["ffmpeg", "-hide_banner", "-encoders"]).stdout.decode()
    except Exception:
        return frozenset()
    names = set()
    for line in out.splitlines():
        m = re.match(r"^\s*[VAS][F.][S.][X.][B.][D.]\s+(\S+)", line)
        if m:
            names.add(m.group(1))
    return frozenset(names)


def ff_escape(value: str | Path) -> str:
    """Escape a value for use inside an ffmpeg filtergraph option."""
    s = str(value).replace("\\", "/") if isinstance(value, Path) else str(value)
    s = s.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
    return f"'{s}'"


@dataclass
class InputTransform:
    kind: str  # sdr | hlg | pq | apple_log
    lut: Path | None = None
    source: str = "auto"  # auto | override

    @property
    def is_hdr(self) -> bool:
        return self.kind in ("hlg", "pq")


def input_transform(asset: dict, cfg: ColorCfg, cache_dir: Path | None = None) -> InputTransform:
    path = asset.get("path") or ""
    cam = " ".join(str(asset.get(k) or "") for k in ("make", "model", "software"))
    for ov in cfg.overrides:
        if ov.path_glob and not fnmatch.fnmatch(path, ov.path_glob):
            continue
        if ov.camera and ov.camera.lower() not in cam.lower():
            continue
        kind = ov.input if ov.input != "auto" else _auto_kind(asset)
        lut = ov.lut or _log_lut(kind, cfg, cache_dir)
        return InputTransform(kind=kind, lut=lut, source="override")
    kind = _auto_kind(asset)
    return InputTransform(kind=kind, lut=_log_lut(kind, cfg, cache_dir))


def _log_lut(kind: str, cfg: ColorCfg, cache_dir: Path | None) -> Path | None:
    if kind not in ("apple_log", "apple_log2"):
        return None
    lut = cfg.apple_log2_lut if kind == "apple_log2" else cfg.apple_log_lut
    if lut is not None and Path(lut).exists():
        return Path(lut)
    if lut is not None:
        log.warning("%s LUT %s not found; using sanjaya's approximate transform", kind, lut)
    elif kind == "apple_log2":
        log.warning("Apple Log 2 footage without `color.apple_log2_lut`: approximating as Apple Log (BT.2020)")
    return approx_apple_log_lut(cache_dir)


def _auto_kind(asset: dict) -> str:
    if asset.get("log_profile") in ("apple_log", "apple_log2"):
        return asset["log_profile"]
    hdr = asset.get("hdr") or "sdr"
    return hdr if hdr in ("hlg", "pq") else "sdr"


def tonemap_backend(cfg: ColorCfg) -> str:
    f = ffmpeg_filters()
    if cfg.tonemap != "auto":
        return cfg.tonemap
    if "libplacebo" in f:
        return "libplacebo"
    if "zscale" in f and "tonemap" in f:
        return "zscale"
    return "fallback"


def hw_args(cfg: ColorCfg, it: InputTransform) -> list[str]:
    """Global ffmpeg args needed by the chain (Vulkan device for libplacebo)."""
    if it.is_hdr and tonemap_backend(cfg) == "libplacebo":
        dev = cfg.vulkan_device if cfg.vulkan_device is not None else "0"
        return ["-init_hw_device", f"vulkan=vk:{dev}", "-filter_hw_device", "vk"]
    return []


def transform_chain(it: InputTransform, cfg: ColorCfg, out_fmt: str = "yuv420p10le",
                    with_look: bool = True) -> list[str]:
    """Filters converting decoded frames to SDR BT.709 (``out_fmt``)."""
    chain: list[str] = []
    if it.kind in ("hlg", "pq"):
        backend = tonemap_backend(cfg)
        if backend == "libplacebo":
            chain.append(
                f"libplacebo=tonemapping={cfg.tonemap_curve}:colorspace=bt709:color_primaries=bt709:"
                f"color_trc=bt709:range=tv:format={out_fmt}"
            )
        elif backend == "zscale":
            npl = 100
            chain += [
                f"zscale=t=linear:npl={npl}", "format=gbrpf32le", "zscale=p=bt709",
                "tonemap=tonemap=hable:desat=0", "zscale=t=bt709:m=bt709:r=tv", f"format={out_fmt}",
            ]
        else:
            log.debug("no libplacebo/zscale: approximate HDR->SDR with colorspace filter")
            itrc = "bt2020-10"
            chain += [
                "format=yuv420p10le",
                f"colorspace=all=bt709:iall=bt2020:itrc={itrc}:fast=0:format=yuv420p10",
                "eq=contrast=1.06:saturation=1.08:gamma=0.96",
                f"format={out_fmt}",
            ]
    elif it.kind in ("apple_log", "apple_log2"):
        chain += [
            "scale=in_color_matrix=bt2020:out_range=full", "format=gbrp16le",
            f"lut3d=file={ff_escape(it.lut)}:interp=tetrahedral",
            f"scale=out_color_matrix=bt709:out_range=tv,format={out_fmt}",
        ]
    else:
        chain.append(f"format={out_fmt}")
    chain.append(BT709_PARAMS)
    if with_look and cfg.look_lut and Path(cfg.look_lut).exists():
        chain += [f"lut3d=file={ff_escape(cfg.look_lut)}:interp=tetrahedral", f"format={out_fmt}", BT709_PARAMS]
    return chain


# --------------------------------------------------------------------------------------------
# Approximate Apple Log -> Rec.709 LUT generated from the published Apple Log curve.
# This is NOT Apple's LUT (which we cannot redistribute); configure the official one for
# accurate results (see README).
# --------------------------------------------------------------------------------------------
_AL_R0, _AL_RT = -0.05641088, 0.01
_AL_C, _AL_B, _AL_G, _AL_D = 47.28711236, 0.00964052, 0.08550479, 0.69336945
_BT2020_TO_709 = np.array([
    [1.6605, -0.5876, -0.0728],
    [-0.1246, 1.1329, -0.0083],
    [-0.0182, -0.1006, 1.1187],
])


def apple_log_to_linear(p: np.ndarray) -> np.ndarray:
    pt = _AL_C * (_AL_RT - _AL_R0) ** 2
    lin_hi = np.exp2((p - _AL_D) / _AL_G) - _AL_B
    lin_lo = np.sqrt(np.clip(p, 0, None) / _AL_C) + _AL_R0
    return np.where(p >= pt, lin_hi, np.where(p > 0, lin_lo, _AL_R0))


def linear_to_apple_log(r: np.ndarray) -> np.ndarray:
    hi = _AL_G * np.log2(np.clip(r + _AL_B, 1e-12, None)) + _AL_D
    lo = _AL_C * (np.clip(r, _AL_R0, None) - _AL_R0) ** 2
    return np.where(r >= _AL_RT, hi, np.where(r >= _AL_R0, lo, 0.0))


def _filmic(x: np.ndarray) -> np.ndarray:
    # Hable/Uncharted2 curve with white point 6.0, exposure tuned so 18% grey -> ~0.42 display.
    a, b, c, d, e, f = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30

    def h(v):
        return ((v * (a * v + c * b) + d * e) / (v * (a * v + b) + d * f)) - e / f

    return h(x * 2.2) / h(np.array(6.0))


def _bt709_oetf(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0, 1)
    return np.where(lin < 0.018, 4.5 * lin, 1.099 * np.power(lin, 0.45) - 0.099)


def approx_apple_log_lut(cache_dir: Path | None, size: int = 33) -> Path:
    cache_dir = Path(cache_dir or Path.home() / ".cache" / "sanjaya")
    path = cache_dir / "luts" / f"sanjaya_approx_applelog_to_rec709_{size}.cube"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    g = np.linspace(0, 1, size)
    # .cube order: red varies fastest
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    rgb = np.stack([r.ravel(), gg.ravel(), b.ravel()], axis=1)
    lin = apple_log_to_linear(rgb)
    lin709 = lin @ _BT2020_TO_709.T
    lum = np.clip(lin709 @ np.array([0.2126, 0.7152, 0.0722]), 1e-6, None)
    mapped = _filmic(lum)
    out = lin709 * (mapped / lum)[:, None]
    out = _bt709_oetf(out)
    lines = ["TITLE \"sanjaya approximate Apple Log to Rec.709 (not Apple's official LUT)\"",
             f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0"]
    lines += [f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in out]
    path.write_text("\n".join(lines) + "\n")
    log.warning("Apple Log footage without a configured LUT: generated approximate LUT %s", path)
    return path


def is_finite_number(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
