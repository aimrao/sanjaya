"""`sanjaya doctor`: environment checks for the Fedora target (and anything else)."""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw

from . import color as colormod
from .config import Config
from .llm import LLMClient, user_message
from .schemas import SmokeTest
from .util import run

REQUIRED_FILTERS = ["scale", "xfade", "lut3d", "fps", "tpad", "overlay", "loudnorm", "ebur128", "blackdetect",
                    "freezedetect", "afade"]
TONEMAP_FILTERS = ["libplacebo", "zscale", "tonemap"]
DECODERS = ["h264", "hevc", "prores", "aac"]


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail | skip
    detail: str = ""


def _ffmpeg_list(kind: str) -> set[str]:
    try:
        out = run(["ffmpeg", "-hide_banner", f"-{kind}"]).stdout.decode()
    except Exception:  # noqa: BLE001
        return set()
    names = set()
    for line in out.splitlines():
        m = re.match(r"^\s*[VAS.][F.][S.][X.][B.][D.]\s+(\S+)", line)
        if m:
            names.add(m.group(1))
    return names


def check_tools(cfg: Config) -> list[Check]:
    out = [Check("python", "ok" if sys.version_info[:2] == (3, 12) else "warn", platform.python_version())]
    for tool in ("exiftool", "ffmpeg", "ffprobe"):
        p = shutil.which(tool)
        if not p:
            out.append(Check(tool, "fail", "not on PATH (Fedora: perl-Image-ExifTool / RPM Fusion ffmpeg)"))
            continue
        ver = run([tool, "-ver" if tool == "exiftool" else "-version"], check=False).stdout.decode().splitlines()[0]
        out.append(Check(tool, "ok", ver[:80]))
    if not shutil.which("ffmpeg"):
        return out
    enc, dec = _ffmpeg_list("encoders"), _ffmpeg_list("decoders")
    filters = colormod.ffmpeg_filters()
    missing_dec = [d for d in DECODERS if d not in dec]
    out.append(Check("ffmpeg decoders", "fail" if missing_dec else "ok",
                     f"missing {missing_dec}: Fedora's ffmpeg-free disables h264/hevc; "
                     "`sudo dnf swap ffmpeg-free ffmpeg --allowerasing` (RPM Fusion)" if missing_dec else
                     ", ".join(DECODERS)))
    out.append(Check("encoder libx264", "ok" if "libx264" in enc else "fail",
                     "" if "libx264" in enc else "install RPM Fusion ffmpeg"))
    for e in ("h264_vaapi", "hevc_vaapi", "dnxhd", "prores_ks", "ffv1", "aac"):
        out.append(Check(f"encoder {e}", "ok" if e in enc else ("warn" if "vaapi" in e or e in ("dnxhd", "prores_ks") else "fail")))
    miss = [f for f in REQUIRED_FILTERS if f not in filters]
    out.append(Check("ffmpeg filters", "fail" if miss else "ok", f"missing {miss}" if miss else ", ".join(REQUIRED_FILTERS)))
    tm = [f for f in TONEMAP_FILTERS if f in filters]
    backend = colormod.tonemap_backend(cfg.color)
    out.append(Check("HDR tone mapping", "ok" if backend in ("libplacebo", "zscale") else "warn",
                     f"backend={backend} (available: {tm or 'none'})"
                     + ("" if backend != "fallback" else " - approximate; install RPM Fusion ffmpeg (libplacebo/zimg)")))
    return out


def check_vaapi(cfg: Config) -> list[Check]:
    dev = cfg.reel.vaapi_device
    if not Path(dev).exists():
        return [Check("VAAPI device", "skip" if platform.system() != "Linux" else "warn", f"{dev} not found")]
    out = [Check("VAAPI device", "ok", dev)]
    if shutil.which("vainfo"):
        res = run(["vainfo", "--display", "drm", "--device", dev], check=False)
        txt = (res.stdout + res.stderr).decode(errors="replace")
        h264 = bool(re.search(r"VAProfileH264\w*\s*:\s*VAEntrypointEncSlice", txt))
        hevc = bool(re.search(r"VAProfileHEVCMain\w*\s*:\s*VAEntrypointEncSlice", txt))
        out.append(Check("VAAPI H.264 encode", "ok" if h264 else "warn",
                         "" if h264 else "install mesa-va-drivers-freeworld (RPM Fusion)"))
        out.append(Check("VAAPI HEVC encode", "ok" if hevc else "warn"))
    else:
        out.append(Check("vainfo", "warn", "install libva-utils to inspect VAAPI entrypoints"))
    if shutil.which("vulkaninfo"):
        res = run(["vulkaninfo", "--summary"], check=False)
        gpus = re.findall(r"deviceName\s*=\s*(.+)", res.stdout.decode(errors="replace"))
        out.append(Check("Vulkan", "ok" if gpus else "warn", ", ".join(g.strip() for g in gpus)[:100]))
    return out


def check_python_deps(cfg: Config) -> list[Check]:
    out = []
    for mod, why in (("beat_this", "beat tracking"), ("scenedetect", "shot detection"), ("pillow_heif", "HEIC"),
                     ("timezonefinder", "offline time zones"), ("opentimelineio", "Resolve export")):
        ok = importlib.util.find_spec(mod) is not None
        out.append(Check(f"python {mod}", "ok" if ok else "fail", why))
    clap = importlib.util.find_spec("transformers") is not None
    out.append(Check("CLAP (optional)", "ok" if clap else "skip", "uv sync --extra clap" if not clap else cfg.music.clap_model))
    hub = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub" / "checkpoints"
    ck = list(hub.glob(f"beat_this-{cfg.music.beat_checkpoint}*.ckpt")) if hub.exists() else []
    out.append(Check("Beat This checkpoint", "ok" if ck else "warn",
                     str(ck[0]) if ck else "downloads on first use (~78 MB for final0)"))
    from PIL import features

    out.append(Check("libraqm (complex scripts)", "ok" if features.check("raqm") else "warn",
                     "" if features.check("raqm") else "Arabic/Indic shaping needs it: sudo dnf install libraqm"))
    try:
        from .text import resolve_font

        for key in ("latin", "cjk_ja"):
            spec = cfg.fonts.by_script.get(key, cfg.fonts.default)
            f = resolve_font(spec, cfg.fonts.weight)
            out.append(Check(f"font {key}", "ok" if f else "warn", f.path if f else f"{spec} not found"))
    except Exception as e:  # noqa: BLE001
        out.append(Check("fonts", "warn", str(e)))
    for name, lut in (("Apple Log LUT", cfg.color.apple_log_lut), ("Apple Log 2 LUT", cfg.color.apple_log2_lut),
                      ("look LUT", cfg.color.look_lut)):
        if lut:
            out.append(Check(name, "ok" if Path(lut).exists() else "fail", str(lut)))
    from .places import built_sources

    srcs = [k for k in built_sources(cfg) if k.startswith("gn:")]
    out.append(Check("places data", "ok" if srcs else "warn",
                     ", ".join(s[3:] for s in srcs) if srcs else f"none yet in {cfg.places_dir} (auto-downloads)"))
    return out


def smoke_image() -> Image.Image:
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(im).ellipse((48, 48, 208, 208), fill=(220, 20, 20))
    return im


def check_llm(cfg: Config, smoke: bool = True, client: LLMClient | None = None) -> list[Check]:
    client = client or LLMClient(cfg.llm)
    out = []
    if not client.health():
        return [Check("llama-server", "fail", f"not reachable at {cfg.llm.server_root} (start it with ai-start)")]
    out.append(Check("llama-server", "ok", cfg.llm.server_root))
    models = {m.get("id"): m for m in client.list_models()}
    for role, mc in (("tagger", cfg.llm.tagger), ("director", cfg.llm.director)):
        m = models.get(mc.model)
        if m is None:
            out.append(Check(f"model {role}", "fail", f"{mc.model} not in router list ({', '.join(models)[:200]})"))
            continue
        mods = (m.get("architecture") or {}).get("input_modalities")
        vision = mods is None or "image" in mods
        out.append(Check(f"model {role}", "ok" if vision else "fail",
                         f"{mc.model}" + ("" if vision else " (no image input: mmproj missing?)")))
        if smoke and vision:
            try:
                res = client.chat(mc, [user_message("What shape and colour is shown? Answer with JSON.",
                                                    [smoke_image()], 512)], SmokeTest, thinking=False, max_tokens=200)
                ok = res.parsed.shape == "circle" and res.parsed.color == "red"
                out.append(Check(f"vision smoke {role}", "ok" if ok else "warn",
                                 f"{res.parsed.shape}/{res.parsed.color} in {res.elapsed_s:.1f}s"))
            except Exception as e:  # noqa: BLE001
                out.append(Check(f"vision smoke {role}", "fail", str(e)[:200]))
    return out


def doctor(cfg: Config, llm: bool = True, smoke: bool = True, client: LLMClient | None = None) -> list[Check]:
    checks = check_tools(cfg) + check_vaapi(cfg) + check_python_deps(cfg)
    if llm:
        checks += check_llm(cfg, smoke, client)
    return checks
