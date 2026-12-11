"""Export a planned reel as a DaVinci Resolve timeline that references the ORIGINAL media.

Writes OpenTimelineIO (``.otio``, File > Import > Timeline since Resolve 18.5) and FCPXML 1.10
(``.fcpxml``) timelines with the in/out points, speed changes, crossfades, the music track and
beat / section markers, plus ``resolve_add_markers.py`` (adds the markers through Resolve's
documented scripting API, because marker import from OTIO/FCPXML is undocumented) and
``RESOLVE.txt`` (import, relink and codec notes).

Resolve compatibility decisions:

* OTIO ``target_url`` is a plain absolute path (``file://`` URLs fail in Resolve 20.2). For media
  with a start timecode both ``available_range`` and ``source_range`` live in timecode-origin
  coordinates at the source frame rate (otherwise Resolve reports "Media Offline").
* OTIO speed changes: ``LinearTimeWarp(time_scalar=speed)``. By default ``source_range.duration``
  is the clip's duration on the timeline (OTIO's documented semantics: a time warp "does not
  affect the duration of the item"), so the track layout stays frame-exact with the music and
  markers; the media consumed is ``duration * speed``. ``retime="source"`` writes the consumed
  source duration instead.
* FCPXML speed changes: ``<timeMap>`` anchored at the clip's in-point (local time == media time
  at ``start``), so importers that ignore the map still get the right in-point.
* Crossfades become centred SMPTE dissolves (shortened when the media has no handles); whip /
  zoom / flash accents are exported as cuts with a marker. Ken Burns motion and the 9:16
  reframing are not exported.
* ``transcode`` (dnxhr|prores) copies the used range ± ``handle_s`` of every video to a 10-bit
  4:2:2 intra .mov with PCM audio, keeping the colour tags (no tone mapping) and frame rate, for
  the free Resolve on Linux (no H.264/H.265/AAC decoding). Transcodes have timecode origin 0.
"""

from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import count, pairwise
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import opentimelineio as otio

from .timeline import Timeline, TimelineClip
from .util import atomic_write_text, ffprobe_json, log, run, safe_name, stable_hash

RT = otio.opentime.RationalTime
TR = otio.opentime.TimeRange

_NTSC_BASES = (24, 30, 48, 60, 120, 240)
_STD_RATES = sorted(
    {float(n) for n in (24, 25, 30, 48, 50, 60, 90, 100, 120, 150, 180, 200, 240)}
    | {n * 1000 / 1001 for n in _NTSC_BASES}
)
_CONVERT_STILLS = {".heic", ".heif", ".hif", ".avif", ".webp"}
_BAD_AUDIO = {"", "none", "unknown", "apac"}  # apac = iPhone spatial audio (no ffmpeg decoder)
_BAD_COLOR = {"", "unknown", "unspecified", "reserved", "reserved0"}
_ACCENTS = ("whip", "zoom", "flash")

_OTIO_COLORS = {
    "Blue": otio.schema.MarkerColor.BLUE,
    "Cyan": otio.schema.MarkerColor.CYAN,
    "Green": otio.schema.MarkerColor.GREEN,
    "Yellow": otio.schema.MarkerColor.YELLOW,
    "Red": otio.schema.MarkerColor.RED,
    "Pink": otio.schema.MarkerColor.PINK,
    "Purple": otio.schema.MarkerColor.PURPLE,
}
_FCP_COLORSPACE = {"sdr": "1-1-1 (Rec. 709)", "hlg": "9-18-9 (Rec. 2020 HLG)", "pq": "9-16-9 (Rec. 2020 PQ)"}
_FCP_DISSOLVE_UID = "FxPlug:4731E73A-8DAC-4113-9A30-AE85B1761265"
_CODECS = {
    "dnxhr": ("dnxhr", ["-c:v", "dnxhd", "-profile:v", "dnxhr_hqx", "-pix_fmt", "yuv422p10le"]),
    "prores": ("prores", ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-vendor", "apl0"]),
}


# --------------------------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------------------------
@dataclass
class ResolveMarker:
    frame: int  # from the timeline start (Resolve's AddMarker frameId)
    color: str  # Resolve marker colour name
    name: str
    note: str = ""
    duration: int = 1
    kind: str = ""
    priority: int = 0


@dataclass
class _Probe:
    exists: bool = False
    duration: float | None = None
    rate: float | None = None
    width: int | None = None
    height: int | None = None
    timecode: str | None = None
    video_index: int | None = None
    audio_index: int | None = None
    audio_channels: int | None = None
    audio_rate: int | None = None
    vcodec: str | None = None
    acodec: str | None = None
    color: dict[str, str] = field(default_factory=dict)  # ffmpeg output option -> value


@dataclass
class _Ref:
    """A media file referenced by the exported timelines."""

    path: str
    kind: Literal["video", "photo", "audio"]
    rate: float  # rate of source times (timeline fps for stills and music)
    tc: str | None = None
    tc_frames: int = 0  # timecode origin in frames at ``rate``
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    audio_channels: int | None = None
    audio_rate: int | None = None
    color_kind: str = "sdr"
    uid: str = ""

    @property
    def drop_frame(self) -> bool:
        return bool(self.tc and ";" in self.tc)


@dataclass
class _Item:
    clip: TimelineClip
    ref: _Ref
    start: int  # record start frame
    frames: int
    in_s: float  # in-point, seconds from the first frame of ``ref``
    speed: float = 1.0
    dissolve: tuple[int, int] | None = None  # crossfade into this item: (frames before, after the cut)


@dataclass
class _Music:
    ref: _Ref
    start_s: float  # offset into ``ref`` that plays at reel t=0
    frames: int
    title: str


@dataclass
class ResolveProject:
    """Everything the timeline writers need; media conversions/transcodes already done."""

    tl: Timeline
    out_dir: Path
    items: list[_Item]
    music: _Music | None
    markers: list[ResolveMarker]
    media_files: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    transcode: str = "none"
    handle_s: float = 1.0

    @property
    def base_name(self) -> str:
        return safe_name(self.tl.title or "reel")


# --------------------------------------------------------------------------------------------
# Rates, timecode, paths
# --------------------------------------------------------------------------------------------
def _ratio(s: str | None) -> float | None:
    if not s or s in ("0/0", "N/A"):
        return None
    try:
        v = float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return None
    return v if v > 0 else None


def _norm_rate(r: float | None) -> float | None:
    """Snap to the nearest standard rate (exact NTSC fractions) when within 0.3 %."""
    if not r or r <= 0 or not math.isfinite(r):
        return None
    best = min(_STD_RATES, key=lambda s: abs(s - r))
    return best if abs(best - r) / best < 0.003 else round(r, 3)


def _frame_dur(rate: float) -> Fraction:
    for n in _NTSC_BASES:
        if abs(rate - n * 1000 / 1001) < 1e-6:
            return Fraction(1001, n * 1000)
    if abs(rate - round(rate)) < 1e-6:
        return Fraction(1, round(rate))
    return 1 / Fraction(rate).limit_denominator(1001)


def _rate_arg(rate: float) -> str:
    fd = _frame_dur(rate)
    return f"{fd.denominator}/{fd.numerator}" if fd.numerator != 1 else str(fd.denominator)


_TC_RE = re.compile(r"^(\d{1,2})[:;.](\d{2})[:;.](\d{2})[:;.,](\d{2,3})$")


def tc_frames(tc: str, rate: float) -> int:
    """Frames at ``rate`` from 00:00:00:00 to SMPTE timecode ``tc`` (drop-frame when ';')."""
    try:
        return round(otio.opentime.from_timecode(tc.strip(), rate).value)
    except Exception:
        pass
    m = _TC_RE.match(tc.strip())
    if not m:
        raise ValueError(f"unparseable timecode {tc!r}")
    h, mi, s, ff = (int(g) for g in m.groups())
    return ((h * 60 + mi) * 60 + s) * round(rate) + ff


def _fcp_time(x: Fraction | int) -> str:
    x = Fraction(x)
    return f"{x.numerator}s" if x.denominator == 1 else f"{x.numerator}/{x.denominator}s"


def map_path(path: str, path_map: dict[str, str]) -> str | None:
    """Rewrite ``path`` with the longest matching prefix of ``path_map`` (None when none matches).

    Drive-letter / UNC targets produce Windows paths with backslashes (``D:\\Trip\\a.mov``)."""
    p = str(path).replace("\\", "/")
    best: tuple[str, str] | None = None
    for src, dst in path_map.items():
        s = str(src).replace("\\", "/").rstrip("/")
        if (p == s or p.startswith(s + "/")) and (best is None or len(s) > len(best[0])):
            best = (s, str(dst))
    if best is None:
        return None
    s, dst = best
    rest = p[len(s):].lstrip("/")
    if re.match(r"^[A-Za-z]:", dst) or dst.startswith(("\\\\", "//")):
        base = dst.replace("/", "\\").rstrip("\\")
        return base + "\\" + rest.replace("/", "\\")
    base = dst.rstrip("/")
    return f"{base}/{rest}" if rest else (base or "/")


def file_url(path: str) -> str:
    """``file://`` URL for FCPXML (``file:///D:/x`` for drive letters, ``file://host/share`` for UNC)."""
    p = str(path)
    if re.match(r"^[A-Za-z]:", p):
        return "file:///" + quote(p.replace("\\", "/"), safe="/:")
    if p.startswith("\\\\"):
        return "file:" + quote(p.replace("\\", "/"), safe="/:")
    return "file://" + quote(p, safe="/:")


# --------------------------------------------------------------------------------------------
# Probing / conversion / transcoding
# --------------------------------------------------------------------------------------------
def _probe(path: Path, cache: dict[str, _Probe]) -> _Probe:
    key = str(path)
    if key in cache:
        return cache[key]
    p = _Probe()
    if Path(path).is_file():
        p.exists = True
        try:
            pj = ffprobe_json(Path(path))
        except Exception as e:
            log.warning("resolve export: ffprobe failed for %s: %s", path, e)
            pj = {}
        streams = pj.get("streams") or []
        fmt = pj.get("format") or {}
        v = next((s for s in streams if s.get("codec_type") == "video"
                  and not (s.get("disposition") or {}).get("attached_pic")), None)
        a = next((s for s in streams if s.get("codec_type") == "audio"
                  and (s.get("codec_name") or "none") not in _BAD_AUDIO), None)
        for s in [*streams, fmt]:
            p.timecode = p.timecode or (s.get("tags") or {}).get("timecode")
        main = v or a or {}
        dur = main.get("duration") or fmt.get("duration")
        p.duration = float(dur) if dur not in (None, "N/A") else None
        if v:
            p.video_index, p.vcodec = int(v["index"]), v.get("codec_name")
            rfr, avg = _ratio(v.get("r_frame_rate")), _ratio(v.get("avg_frame_rate"))
            p.rate = _norm_rate(avg if (rfr and avg and rfr > 1.5 * avg) else (rfr or avg))
            w, h = int(v.get("width") or 0), int(v.get("height") or 0)
            rot = 0
            for sd in v.get("side_data_list") or []:
                if "rotation" in sd:
                    rot = int(round(float(sd["rotation"])))
            if abs(rot) % 180 == 90:
                w, h = h, w
            p.width, p.height = (w or None), (h or None)
            for opt, k in (("color_primaries", "color_primaries"), ("color_trc", "color_transfer"),
                           ("colorspace", "color_space"), ("color_range", "color_range")):
                val = v.get(k)
                if val and val not in _BAD_COLOR:
                    p.color[opt] = str(val)
        if a:
            p.audio_index, p.acodec = int(a["index"]), a.get("codec_name")
            p.audio_channels = int(a.get("channels") or 2)
            p.audio_rate = int(a.get("sample_rate") or 48000)
    cache[key] = p
    return p


def _image_size(path: Path) -> tuple[int | None, int | None]:
    try:
        if path.suffix.lower() in _CONVERT_STILLS:
            import pillow_heif

            pillow_heif.register_heif_opener()
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
            if im.getexif().get(0x0112, 1) in (5, 6, 7, 8):  # EXIF orientation with a 90° turn
                w, h = h, w
            return w, h
    except Exception:
        return None, None


def _convert_still(src: Path, media_dir: Path, h8: str) -> Path:
    from .imaging import load_image

    dst = media_dir / f"{safe_name(src.stem, 60)}_{h8}_still.png"
    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    media_dir.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.stem + ".part.png")
    load_image(src).save(part, format="PNG", compress_level=3)
    os.replace(part, dst)
    return dst


def _ffmpeg_to(dst: Path, cmd: list[str]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.stem + ".part" + dst.suffix)
    try:
        run([*cmd, str(part)])
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)


def _transcode(src: Path, dst: Path, first: int, n: int, rate: float, pr: _Probe, codec: str) -> None:
    """Frame-exact copy of source frames [first, first+n) to an intra codec, colour tags kept."""
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y"]
    if first > 0:  # a quarter frame early: frame ``first`` survives the input trim, ``first - 1`` does not
        cmd += ["-ss", f"{(first - 0.25) / rate:.6f}"]
    cmd += ["-i", str(src), "-map", f"0:{pr.video_index}"]
    if pr.audio_index is not None:
        cmd += ["-map", f"0:{pr.audio_index}", "-c:a", "pcm_s24le"]
    cmd += [*_CODECS[codec][1], "-r", _rate_arg(rate), "-frames:v", str(n), "-t", f"{n / rate:.6f}"]
    for opt, val in pr.color.items():
        cmd += [f"-{opt}", val]
    # -map_metadata -1 drops the source timecode: the transcode starts at 00:00:00:00
    cmd += ["-map_metadata", "-1", "-movflags", "+write_colr", "-f", "mov"]
    _ffmpeg_to(dst, cmd)


def _music_wav(src: Path, media_dir: Path, pr: _Probe) -> Path:
    dst = media_dir / f"{safe_name(src.stem, 60)}_music.wav"
    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    amap = f"0:{pr.audio_index}" if pr.audio_index is not None else "0:a:0"
    _ffmpeg_to(dst, ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(src), "-map", amap,
                     "-vn", "-c:a", "pcm_s24le", "-map_metadata", "-1", "-f", "wav"])
    return dst


# --------------------------------------------------------------------------------------------
# Markers
# --------------------------------------------------------------------------------------------
def resolve_markers(tl: Timeline, extra: list[ResolveMarker] | tuple = ()) -> list[ResolveMarker]:
    """Downbeats (Blue), section starts (Green), the drop (Red), hook (Yellow), captions (Purple)
    and reel-only transitions (Cyan). One marker per frame (Resolve allows only one): colliding
    markers are merged, keeping the colour of the most important one."""
    last = max(0, tl.total_frames - 1)
    found: dict[int, ResolveMarker] = {}

    def add(m: ResolveMarker) -> None:
        f = min(max(int(m.frame), 0), last)
        cur = found.get(f)
        if cur is None:
            found[f] = ResolveMarker(f, m.color, m.name, m.note, m.duration, m.kind, m.priority)
            return
        if m.name in cur.name.split(" | ") and (not m.note or m.note in cur.note):
            return
        if m.priority > cur.priority:
            cur.color, cur.kind, cur.priority, cur.name = m.color, m.kind, m.priority, f"{m.name} | {cur.name}"
        else:
            cur.name = f"{cur.name} | {m.name}"
        if m.note:
            cur.note = f"{cur.note}\n{m.note}" if cur.note else m.note

    bar = 0
    for b in tl.beats:
        if b.downbeat:
            bar += 1
            add(ResolveMarker(b.frame, "Blue", f"Bar {bar}", f"downbeat at {b.t:.3f}s", 1, "downbeat", 1))
    for s in tl.sections:
        drop = s.name.lower() == "drop"
        add(ResolveMarker(round(s.start_s * tl.fps), "Red" if drop else "Green",
                          "DROP" if drop else f"Section: {s.name}",
                          f"{s.name} {s.start_s:.2f}-{s.end_s:.2f}s", 1, "drop" if drop else "section",
                          5 if drop else 4))
    if tl.hook_text:
        add(ResolveMarker(0, "Yellow", "Hook", tl.hook_text, 1, "hook", 3))
    for c in tl.clips:
        if c.hook_text:
            add(ResolveMarker(c.start_frame, "Yellow", "Hook", c.hook_text, 1, "hook", 3))
        if c.caption:
            add(ResolveMarker(c.start_frame, "Purple", "Caption", c.caption, 1, "caption", 2))
        if c.transition_in in _ACCENTS and c.start_frame > 0:
            add(ResolveMarker(c.start_frame, "Cyan", c.transition_in.capitalize(),
                              f"reel uses a {c.transition_in} transition ({c.transition_frames} frames) here; "
                              "exported as a cut", 1, "transition", 2))
    for m in extra:
        add(m)
    return sorted(found.values(), key=lambda m: m.frame)


# --------------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------------
def _head_frames(it: _Item, fps: int) -> float:
    """Record frames of media available before the in-point."""
    if it.ref.kind == "photo":
        return math.inf
    return math.floor(it.in_s / it.speed * fps + 1e-6)


def _tail_frames(it: _Item, fps: int) -> float:
    if it.ref.kind == "photo":
        return math.inf
    if it.ref.duration_s is None:
        return 0
    out = it.in_s + it.frames / fps * it.speed
    return max(0, math.floor((it.ref.duration_s - out) / it.speed * fps + 1e-6))


def _video_ref(c: TimelineClip, pr: _Probe, fps: int, notes: list[str]) -> _Ref:
    rate = pr.rate or _norm_rate(c.source_fps) or float(fps)
    tc = c.timecode or pr.timecode
    frames0 = 0
    if tc:
        try:
            frames0 = tc_frames(tc, rate)
        except ValueError as e:
            notes.append(f"{c.source}: {e}; using timecode origin 0")
            tc = None
    return _Ref(path=os.path.abspath(c.source), kind="video", rate=rate, tc=tc, tc_frames=frames0,
                duration_s=pr.duration or c.source_duration_s,
                width=pr.width or c.source_width, height=pr.height or c.source_height,
                audio_channels=pr.audio_channels if pr.audio_index is not None else None,
                audio_rate=pr.audio_rate if pr.audio_index is not None else None,
                color_kind=c.color.kind, uid=c.asset_hash or stable_hash(c.source))


def prepare_resolve(tl: Timeline, out_dir: Path, cfg) -> ResolveProject:
    """Lay out the clips, convert stills / transcode media as configured and collect markers."""
    rc = cfg.resolve
    out_dir = Path(os.path.abspath(out_dir))  # converted/transcoded media must be referenced absolutely
    media_dir = out_dir / "media"
    fps = tl.fps
    probes: dict[str, _Probe] = {}
    notes: list[str] = []
    media_files: list[Path] = []
    items: list[_Item] = []
    cursor = 0
    for c in sorted(tl.clips, key=lambda c: c.start_frame):
        start = max(c.start_frame, cursor)
        frames = c.frames - (start - c.start_frame)
        if frames <= 0:
            notes.append(f"clip {c.slot} ({Path(c.source).name}) overlaps the previous clip; skipped")
            continue
        src = Path(c.source)
        h8 = (c.asset_hash or stable_hash(c.source))[:8]
        if c.kind == "photo":
            path = Path(os.path.abspath(src))
            if src.suffix.lower() in _CONVERT_STILLS and rc.heic == "convert":
                if src.is_file():
                    try:
                        path = _convert_still(src, media_dir, h8)
                        media_files.append(path)
                    except Exception as e:
                        notes.append(f"{src}: still conversion failed ({e}); referencing the original")
                else:
                    notes.append(f"{src}: missing, cannot convert to PNG")
            w, h = _image_size(path) if path.is_file() else (None, None)
            ref = _Ref(path=str(path), kind="photo", rate=float(fps), width=w or c.source_width,
                       height=h or c.source_height, uid=c.asset_hash or stable_hash(c.source))
            items.append(_Item(c, ref, start, frames, 0.0, 1.0))
        else:
            pr = _probe(src, probes)
            if not pr.exists:
                notes.append(f"{src}: missing; relink it in Resolve")
            ref = _video_ref(c, pr, fps, notes)
            speed = c.speed if c.speed and c.speed > 0 else 1.0
            in_s = c.source_in_s + (start - c.start_frame) / fps * speed
            items.append(_Item(c, ref, start, frames, in_s, speed))
        cursor = start + frames

    extra: list[ResolveMarker] = []
    for prev, it in pairwise(items):
        c = it.clip
        if c.transition_in != "crossfade" or c.transition_frames <= 0:
            continue
        want_b = c.transition_frames // 2
        want_a = c.transition_frames - want_b
        before = 0 if prev.start + prev.frames != it.start else int(min(want_b, _head_frames(it, fps), prev.frames // 2))
        after = 0 if prev.start + prev.frames != it.start else int(min(want_a, _tail_frames(prev, fps), it.frames // 2))
        if before + after > 0:
            it.dissolve = (before, after)
        if before + after < c.transition_frames:
            extra.append(ResolveMarker(it.start, "Cyan", "Crossfade",
                                       f"reel crossfade of {c.transition_frames} frames exported as "
                                       f"{before + after} frames (not enough media handles)", 1, "transition", 2))

    if rc.transcode != "none":
        _transcode_items(items, rc, fps, media_dir, probes, media_files, notes)

    music = None
    if tl.music:
        msrc = Path(tl.music.path)
        pr = _probe(msrc, probes)
        if not pr.exists:
            notes.append(f"{msrc}: music file missing; relink it in Resolve")
        mpath = Path(os.path.abspath(msrc))
        if rc.transcode != "none" and pr.exists and pr.audio_index is not None:
            try:
                mpath = _music_wav(msrc, media_dir, pr)
                media_files.append(mpath)
                pr = _probe(mpath, probes)
            except Exception as e:
                notes.append(f"{msrc}: WAV conversion failed ({e}); referencing the original")
        dur = pr.duration or max(tl.music.duration_s, tl.music.start_s + tl.duration_s)
        frames = min(tl.total_frames, math.floor((dur - tl.music.start_s) * fps + 1e-6))
        mref = _Ref(path=str(mpath), kind="audio", rate=float(fps), duration_s=dur,
                    audio_channels=pr.audio_channels or 2, audio_rate=pr.audio_rate or 48000,
                    uid=stable_hash(str(mpath)))
        music = _Music(mref, tl.music.start_s, max(0, frames), tl.music.title or msrc.stem)

    return ResolveProject(tl=tl, out_dir=out_dir, items=items, music=music,
                          markers=resolve_markers(tl, extra), media_files=media_files, notes=notes,
                          transcode=rc.transcode, handle_s=rc.handle_s)


def _transcode_items(items: list[_Item], rc, fps: int, media_dir: Path, probes: dict[str, _Probe],
                     media_files: list[Path], notes: list[str]) -> None:
    """Replace video references with transcodes of the used ranges ± handles (merged per source)."""
    tag, _ = _CODECS[rc.transcode]
    by_src: dict[str, list[tuple[float, float, _Item]]] = {}
    for i, it in enumerate(items):
        if it.ref.kind != "video":
            continue
        if not Path(it.ref.path).is_file() or _probe(Path(it.ref.path), probes).video_index is None:
            notes.append(f"{it.ref.path}: not transcoded (missing or no video stream)")
            continue
        head = (it.dissolve[0] if it.dissolve else 0) / fps * it.speed
        nxt = items[i + 1] if i + 1 < len(items) else None
        tail = (nxt.dissolve[1] if nxt and nxt.dissolve else 0) / fps * it.speed
        lo = max(0.0, it.in_s - rc.handle_s - head)
        hi = it.in_s + it.frames / fps * it.speed + rc.handle_s + tail
        if it.ref.duration_s:
            hi = min(hi, it.ref.duration_s)
        by_src.setdefault(it.ref.path, []).append((lo, hi, it))
    for src, ranges in by_src.items():
        ranges.sort(key=lambda r: r[0])
        groups: list[list] = []
        for lo, hi, it in ranges:
            if groups and lo <= groups[-1][1] + 1.0:
                groups[-1][1] = max(groups[-1][1], hi)
                groups[-1][2].append(it)
            else:
                groups.append([lo, hi, [it]])
        pr = _probe(Path(src), probes)
        for lo, hi, group in groups:
            ref0 = group[0].ref
            rate = ref0.rate
            first = math.floor(lo * rate + 1e-6)
            n = max(1, math.ceil(hi * rate - 1e-6) - first)
            h8 = ref0.uid[:8]
            dst = media_dir / f"{safe_name(Path(src).stem, 60)}_{h8}_f{first}-{n}_{tag}.mov"
            try:
                if not dst.is_file():
                    log.info("resolve export: transcoding %s [%d+%d] -> %s", Path(src).name, first, n, dst.name)
                    _transcode(Path(src), dst, first, n, rate, pr, rc.transcode)
            except Exception as e:
                notes.append(f"{src}: transcode failed ({str(e).splitlines()[0]}); referencing the original")
                continue
            media_files.append(dst)
            tp = _probe(dst, probes)
            new = _Ref(path=str(dst), kind="video", rate=tp.rate or rate, tc=None, tc_frames=0,
                       duration_s=tp.duration or n / rate, width=tp.width or ref0.width,
                       height=tp.height or ref0.height,
                       audio_channels=tp.audio_channels if tp.audio_index is not None else None,
                       audio_rate=tp.audio_rate if tp.audio_index is not None else None,
                       color_kind=ref0.color_kind, uid=stable_hash(str(dst)))
            for it in group:
                it.in_s = (round(it.in_s * rate) - first) / rate
                it.ref = new


# --------------------------------------------------------------------------------------------
# OTIO
# --------------------------------------------------------------------------------------------
def _still_handle(it: _Item, fps: int) -> int:
    return max(fps, math.ceil(it.frames / 2))


def _clip_meta(it: _Item, fps: int) -> dict:
    c = it.clip
    return {"sanjaya": {
        "slot": c.slot, "record_start_frame": it.start, "record_frames": it.frames, "label": c.label,
        "caption": c.caption, "hook_text": c.hook_text, "original_source": c.source, "asset_hash": c.asset_hash,
        "speed": it.speed, "source_in_s": round(it.in_s, 6), "transition_in": c.transition_in,
        "transition_frames": c.transition_frames, "motion": c.motion, "color": c.color.kind,
        "lut": c.color.lut, "timecode": it.ref.tc,
    }}


def _otio_clip(it: _Item, fps: int, path_fn, retime: str) -> otio.schema.Clip:
    r = it.ref
    if r.kind == "photo":
        h = _still_handle(it, fps)
        avail = TR(RT(0, fps), RT(it.frames + 2 * h, fps))
        src_range = TR(RT(h, fps), RT(it.frames, fps))
        effects = []
    else:
        rate = r.rate
        start = RT(r.tc_frames + round(it.in_s * rate), rate)
        record_s = it.frames / fps
        dur = RT((record_s * it.speed if retime == "source" else record_s) * rate, rate)
        src_range = TR(start, dur)
        avail = TR(RT(r.tc_frames, rate), RT(round(r.duration_s * rate), rate)) if r.duration_s else None
        effects = [otio.schema.LinearTimeWarp(name="Speed", time_scalar=it.speed)] if abs(it.speed - 1) > 1e-6 else []
    ref = otio.schema.ExternalReference(target_url=path_fn(r.path), available_range=avail)
    ref.name = Path(r.path).name
    return otio.schema.Clip(name=Path(r.path).name, media_reference=ref, source_range=src_range,
                            metadata=_clip_meta(it, fps), effects=effects)


def build_otio(proj: ResolveProject, path_fn=None, retime: Literal["record", "source"] = "record"):
    """OTIO timeline: V1 clips (+ dissolves), A1 music, stack markers; global start 01:00:00:00."""
    path_fn = path_fn or (lambda p: p)
    tl, fps = proj.tl, proj.tl.fps
    timeline = otio.schema.Timeline(name=tl.title or "sanjaya reel", global_start_time=RT(3600 * fps, fps),
                                    metadata={"sanjaya": {"fps": fps, "width": tl.width, "height": tl.height,
                                                          "total_frames": tl.total_frames,
                                                          "music_start_s": proj.music.start_s if proj.music else None,
                                                          "transcode": proj.transcode}})
    video = otio.schema.Track(name="Video 1", kind=otio.schema.TrackKind.Video)
    cursor = 0
    for it in proj.items:
        if it.start > cursor:
            video.append(otio.schema.Gap(source_range=TR(RT(0, fps), RT(it.start - cursor, fps))))
        if it.dissolve and len(video) and isinstance(video[-1], otio.schema.Clip):
            b, a = it.dissolve
            video.append(otio.schema.Transition(name="Cross Dissolve",
                                                transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
                                                in_offset=RT(b, fps), out_offset=RT(a, fps)))
        video.append(_otio_clip(it, fps, path_fn, retime))
        cursor = it.start + it.frames
    if cursor < tl.total_frames:
        video.append(otio.schema.Gap(source_range=TR(RT(0, fps), RT(tl.total_frames - cursor, fps))))
    timeline.tracks.append(video)

    if proj.music and proj.music.frames > 0:
        m = proj.music
        audio = otio.schema.Track(name="Audio 1", kind=otio.schema.TrackKind.Audio)
        mref = otio.schema.ExternalReference(target_url=path_fn(m.ref.path),
                                             available_range=TR(RT(0, fps), RT(m.ref.duration_s * fps, fps)))
        mref.name = Path(m.ref.path).name
        audio.append(otio.schema.Clip(name=m.title, media_reference=mref,
                                      source_range=TR(RT(m.start_s * fps, fps), RT(m.frames, fps)),
                                      metadata={"sanjaya": {"music_start_s": m.start_s, "role": "music"}}))
        timeline.tracks.append(audio)

    for mk in proj.markers:
        timeline.tracks.markers.append(otio.schema.Marker(
            name=mk.name, marked_range=TR(RT(mk.frame, fps), RT(mk.duration, fps)),
            color=_OTIO_COLORS.get(mk.color, otio.schema.MarkerColor.BLUE), comment=mk.note,
            metadata={"sanjaya": {"kind": mk.kind}, "Resolve_OTIO": {"Keywords": [], "Note": mk.note}}))
    return timeline


def export_otio(proj: ResolveProject, path: Path, path_map: dict[str, str] | None = None,
                retime: Literal["record", "source"] = "record") -> Path:
    path_fn = (lambda p: map_path(p, path_map) or p) if path_map else None
    atomic_write_text(Path(path), otio.adapters.write_to_string(build_otio(proj, path_fn, retime), "otio_json"))
    return Path(path)


# --------------------------------------------------------------------------------------------
# FCPXML 1.10
# --------------------------------------------------------------------------------------------
def build_fcpxml(proj: ResolveProject, url_fn=None) -> str:
    url_fn = url_fn or file_url
    tl, fps = proj.tl, proj.tl.fps
    fd = Fraction(1, fps)
    tc0 = Fraction(3600)  # 01:00:00:00
    ids = (f"r{i}" for i in count(1))
    root = ET.Element("fcpxml", version="1.10")
    res = ET.SubElement(root, "resources")
    seq_fmt = ET.SubElement(res, "format", id=next(ids), frameDuration=_fcp_time(fd), width=str(tl.width),
                            height=str(tl.height), colorSpace="1-1-1 (Rec. 709)")
    formats: dict[tuple, str] = {}
    assets: dict[str, str] = {}

    def fmt_id(r: _Ref) -> str:
        w, h = r.width or tl.width, r.height or tl.height
        if r.kind == "photo":
            key, attrs = (w, h, None, None), {"name": "FFVideoFormatRateUndefined"}
        else:
            key = (w, h, _frame_dur(r.rate), r.color_kind)
            attrs = {"frameDuration": _fcp_time(_frame_dur(r.rate))}
        if key not in formats:
            formats[key] = next(ids)
            el = ET.SubElement(res, "format", id=formats[key], **attrs, width=str(w), height=str(h))
            if r.kind == "video" and r.color_kind in _FCP_COLORSPACE:
                el.set("colorSpace", _FCP_COLORSPACE[r.color_kind])
        return formats[key]

    def asset_id(r: _Ref, used_until: Fraction = Fraction(0)) -> str:
        if r.path in assets:
            return assets[r.path]
        aid = next(ids)
        attrs = {"id": aid, "name": Path(r.path).stem, "uid": r.uid.upper()}
        if r.kind == "photo":
            attrs.update(start="0s", duration="0s", hasVideo="1", format=fmt_id(r), videoSources="1")
        elif r.kind == "video":
            fdr = _frame_dur(r.rate)
            dur = Fraction(round(r.duration_s * r.rate)) * fdr if r.duration_s else used_until
            attrs.update(start=_fcp_time(r.tc_frames * fdr), duration=_fcp_time(dur), hasVideo="1",
                         format=fmt_id(r), videoSources="1")
        else:
            sr = r.audio_rate or 48000
            attrs.update(start="0s", duration=_fcp_time(Fraction(round((r.duration_s or 0) * sr), sr)))
        if r.audio_channels:
            attrs.update(hasAudio="1", audioSources="1", audioChannels=str(r.audio_channels),
                         audioRate=str(r.audio_rate or 48000))
        el = ET.SubElement(res, "asset", **attrs)
        ET.SubElement(el, "media-rep", kind="original-media", src=url_fn(r.path))
        assets[r.path] = aid
        return aid

    dissolve_id = None
    if any(it.dissolve for it in proj.items):
        dissolve_id = next(ids)
        ET.SubElement(res, "effect", id=dissolve_id, name="Cross Dissolve", uid=_FCP_DISSOLVE_UID)

    library = ET.SubElement(root, "library")
    event = ET.SubElement(library, "event", name="sanjaya")
    project = ET.SubElement(event, "project", name=tl.title or "sanjaya reel")
    seq = ET.SubElement(project, "sequence", format=seq_fmt.get("id"), duration=_fcp_time(tl.total_frames * fd),
                        tcStart=_fcp_time(tc0), tcFormat="NDF", audioLayout="stereo", audioRate="48k")
    spine = ET.SubElement(seq, "spine")
    placed: list[tuple[ET.Element, int, int, Fraction]] = []  # element, record start, frames, local start

    def gap(start: int, frames: int) -> None:
        el = ET.SubElement(spine, "gap", name="Gap", offset=_fcp_time(tc0 + start * fd), start=_fcp_time(tc0),
                           duration=_fcp_time(frames * fd))
        placed.append((el, start, frames, tc0))

    cursor = 0
    for it in proj.items:
        r = it.ref
        if it.start > cursor:
            gap(cursor, it.start - cursor)
        if it.dissolve and dissolve_id and placed and placed[-1][0].tag != "gap":
            b, a = it.dissolve
            tr = ET.SubElement(spine, "transition", name="Cross Dissolve", offset=_fcp_time(tc0 + (it.start - b) * fd),
                               duration=_fcp_time((b + a) * fd))
            ET.SubElement(tr, "filter-video", ref=dissolve_id, name="Cross Dissolve")
        offset, dur = _fcp_time(tc0 + it.start * fd), it.frames * fd
        name = it.clip.label or Path(it.clip.source).stem
        if r.kind == "photo":
            local = _still_handle(it, fps) * fd
            el = ET.SubElement(spine, "video", ref=asset_id(r), offset=offset, name=name, start=_fcp_time(local),
                               duration=_fcp_time(dur))
        else:
            fdr = _frame_dur(r.rate)
            local = (r.tc_frames + round(it.in_s * r.rate)) * fdr
            speed = Fraction(it.speed).limit_denominator(1000)
            el = ET.SubElement(spine, "asset-clip", ref=asset_id(r, local + dur * speed), offset=offset, name=name,
                               start=_fcp_time(local), duration=_fcp_time(dur), srcEnable="video")
            if r.tc:
                el.set("tcFormat", "DF" if r.drop_frame else "NDF")
            if it.clip.label or it.clip.caption:
                ET.SubElement(el, "note").text = " — ".join(x for x in (it.clip.label, it.clip.caption) if x)
            if speed != 1:
                tm = ET.SubElement(el, "timeMap")
                ET.SubElement(tm, "timept", time=_fcp_time(local), value=_fcp_time(local), interp="linear")
                ET.SubElement(tm, "timept", time=_fcp_time(local + dur), value=_fcp_time(local + dur * speed),
                              interp="linear")
        placed.append((el, it.start, it.frames, local))
        cursor = it.start + it.frames
    if cursor < tl.total_frames or not placed:
        gap(cursor, max(1, tl.total_frames - cursor))

    def marker(parent: ET.Element, local: Fraction, mk: ResolveMarker) -> None:
        attrs = {"start": _fcp_time(local), "duration": _fcp_time(mk.duration * fd), "value": mk.name}
        if mk.note:
            attrs["note"] = mk.note
        ET.SubElement(parent, "marker", **attrs)

    m = proj.music
    if m and m.frames > 0:
        parent, _, _, plocal = placed[0]  # first spine element starts at record frame 0
        sr = m.ref.audio_rate or 48000
        mstart = Fraction(round(m.start_s * sr), sr)
        mel = ET.SubElement(parent, "asset-clip", ref=asset_id(m.ref), lane="-1", offset=_fcp_time(plocal),
                            name=m.title, start=_fcp_time(mstart), duration=_fcp_time(m.frames * fd),
                            audioRole="music")
        for mk in proj.markers:
            if mk.frame < m.frames:
                marker(mel, mstart + mk.frame * fd, mk)
    else:
        for mk in proj.markers:
            for el, start, frames, local in placed:
                if start <= mk.frame < start + frames:
                    marker(el, local + (mk.frame - start) * fd, mk)
                    break

    ET.indent(root)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n\n'
            + ET.tostring(root, encoding="unicode") + "\n")


def export_fcpxml(proj: ResolveProject, path: Path, path_map: dict[str, str] | None = None) -> Path:
    url_fn = (lambda p: file_url(map_path(p, path_map) or p)) if path_map else None
    atomic_write_text(Path(path), build_fcpxml(proj, url_fn))
    return Path(path)


# --------------------------------------------------------------------------------------------
# Marker script and README
# --------------------------------------------------------------------------------------------
_SCRIPT = '''# -*- coding: utf-8 -*-
"""Add the sanjaya beat / section markers to the CURRENT DaVinci Resolve timeline.

Generated for timeline {title!r} ({fps} fps). Works in the free Resolve:
  * Workspace > Console > Py3, then run:
        exec(open({path!r}, encoding="utf-8").read())
  * or copy this file into Resolve's Scripts/Edit folder and run it from Workspace > Scripts.
Markers that already exist at a frame are left alone, so re-running is safe.
"""

TIMELINE_FPS = {fps}
# (frame from the timeline start, colour, name, note, duration in frames)
MARKERS = {markers}


def _get_resolve():
    g = globals()
    if g.get("resolve"):
        return g["resolve"]
    for name in ("app", "fusion", "fu"):
        obj = g.get(name)
        if obj is not None:
            try:
                r = obj.GetResolve()
                if r:
                    return r
            except Exception:
                pass
    try:
        import DaVinciResolveScript as dvr  # external scripting (Resolve Studio)
        return dvr.scriptapp("Resolve")
    except Exception:
        return None


def main():
    resolve_ = _get_resolve()
    if not resolve_:
        print("sanjaya: run this inside DaVinci Resolve (Workspace > Console > Py3 or Workspace > Scripts)")
        return
    project = resolve_.GetProjectManager().GetCurrentProject()
    timeline = project.GetCurrentTimeline() if project else None
    if not timeline:
        print("sanjaya: open the imported timeline first")
        return
    try:
        rate = float(timeline.GetSetting("timelineFrameRate"))
        if abs(rate - TIMELINE_FPS) > 0.01:
            print("sanjaya: warning: timeline runs at %s fps, markers were computed for %s fps" % (rate, TIMELINE_FPS))
    except Exception:
        pass
    existing = timeline.GetMarkers() or {{}}
    added = skipped = 0
    for frame, color, name, note, duration in MARKERS:
        if frame in existing:
            skipped += 1
            continue
        if timeline.AddMarker(frame, color, name, note, duration):
            added += 1
        else:
            skipped += 1
    print("sanjaya: added %d markers to '%s' (%d skipped)" % (added, timeline.GetName(), skipped))


main()
'''


def write_marker_script(proj: ResolveProject, path: Path) -> Path:
    rows = ",\n".join(f"    {(m.frame, m.color, m.name, m.note, m.duration)!r}" for m in proj.markers)
    text = _SCRIPT.format(title=proj.tl.title or "reel", fps=proj.tl.fps, path=str(Path(path).resolve()),
                          markers=f"[\n{rows}\n]" if rows else "[]")
    atomic_write_text(Path(path), text)
    return Path(path)


def _tc(frames: int, fps: int) -> str:
    return otio.opentime.to_timecode(RT(frames, fps), fps)


def _readme(proj: ResolveProject, written: list[Path]) -> str:
    tl, fps, name = proj.tl, proj.tl.fps, proj.base_name
    files = "\n".join(f"  {p.relative_to(proj.out_dir) if p.is_relative_to(proj.out_dir) else p}" for p in written)
    m = proj.music
    if m:
        music = (f"Music: '{m.title}' ({m.ref.path}) starts {m.start_s:.3f} s into the file at timeline "
                 f"01:00:00:00 and runs {m.frames} frames ({m.frames / fps:.3f} s) on track A1.\n"
                 "  If the music clip lands at the file start instead, slip it so the file position\n"
                 f"  {m.start_s:.3f} s ({_tc(round(m.start_s * fps), fps)} at {fps} fps) sits at 01:00:00:00.")
    else:
        music = "Music: none."
    transcode = {
        "none": "Media: the timelines reference your ORIGINAL files (stills that Resolve cannot read are PNG copies in media/).",
        "dnxhr": "Media: videos were transcoded (used range ± handles) to DNxHR HQX 10-bit 4:2:2 .mov with PCM audio in media/,\n"
                 "  music to 24-bit WAV. Transcodes start at timecode 00:00:00:00.",
        "prores": "Media: videos were transcoded (used range ± handles) to ProRes 422 HQ 10-bit .mov with PCM audio in media/,\n"
                  "  music to 24-bit WAV. Transcodes start at timecode 00:00:00:00.",
    }[proj.transcode]
    notes = "\n".join(f"  - {n}" for n in proj.notes) or "  (none)"
    return f"""{tl.title or 'Reel'} — DaVinci Resolve timeline (exported by sanjaya)
{'=' * 72}

Timeline: {tl.width}x{tl.height} (9:16), {fps} fps, {tl.total_frames} frames ({tl.duration_s:.3f} s), starts at 01:00:00:00.
{transcode}

Files
{files}

Import
  1. Create a project and set File > Project Settings > Master Settings > "Timeline frame rate" to {fps}
     BEFORE importing (it cannot be changed once the project has a timeline). Set the timeline
     resolution to {tl.width}x{tl.height} (vertical), or after import: Media Pool > right-click the timeline >
     Timelines > Timeline Settings > uncheck "Use Project Settings" > {tl.width}x{tl.height}.
  2. File > Import > Timeline... and choose {name}.otio (Resolve 18.5 or newer; recommended) or
     {name}.fcpxml (FCPXML 1.10). Keep "Automatically import source clips into media pool" checked.
  3. Clips with a start timecode are placed by timecode; the OTIO/FCPXML in-points include it.

Relinking (clips show "Media Offline")
  * Paths are absolute paths of the machine that exported the reel. If the media lives elsewhere
    (another drive letter, Linux <-> Windows <-> macOS), select the clips in the Media Pool and use
    "Relink Selected Clips..." / "Change Source Folder..." and point at the new folder.
  * With resolve.path_map set in sanjaya.toml (e.g. {{"/run/media/me/Data" = "D:/"}}), sanjaya also writes
    {name}.windows.otio / {name}.windows.fcpxml with the path prefixes rewritten.
  * Photos named like a numbered sequence (IMG_0001.JPG, IMG_0002.JPG, ...) can be seen as an image
    sequence: set the Media Storage "Frame Display Mode" to "Individual" before relinking.

Codecs and colour
  * Free DaVinci Resolve on Linux cannot decode H.264/H.265 (Studio only) and no Resolve decodes AAC
    on Linux: export with resolve.transcode = "dnxhr" or "prores" (10-bit 4:2:2 intra .mov + PCM WAV).
    Transcodes keep the original colour tags and frame rate with NO tone mapping, so HDR (HLG/PQ,
    Dolby Vision base layer) and Apple Log can still be graded; the Dolby Vision RPU is not kept.
  * Free Resolve on Windows decodes 8/10-bit HEVC (with the HEVC Video Extensions) and AAC, so the
    originals can be referenced directly. macOS Resolve decodes HEVC/H.264/ProRes natively.
  * HDR / Log footage: set Color Management (e.g. DaVinci YRGB Color Managed, or Input Color Space
    per clip: Rec.2100 HLG, Rec.2100 ST2084, Apple Log) - the reel's LUTs are not applied.
  * HEIC/HEIF stills were converted to lossless 8-bit sRGB PNGs (resolve.heic = "convert"), because
    Resolve's HEIC support is unreliable; set resolve.heic = "reference" to link the HEICs instead.

Markers
  * Downbeats = Blue ("Bar N"), section starts = Green, the drop = Red, hook text = Yellow,
    captions = Purple, reel-only transitions = Cyan. They are included in the .otio (timeline
    markers) and the .fcpxml (markers on the music clip), but Resolve's marker import from these
    formats is not documented. If they are missing, open the imported timeline and run
    resolve_add_markers.py: Workspace > Console > Py3, then
        exec(open(r"{(proj.out_dir / 'resolve_add_markers.py').resolve()}", encoding="utf-8").read())
    or copy it to the Resolve Scripts/Edit folder (Linux: ~/.local/share/DaVinciResolve/Fusion/Scripts/Edit,
    macOS: ~/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Edit,
    Windows: %APPDATA%\\Blackmagic Design\\DaVinci Resolve\\Support\\Fusion\\Scripts\\Edit) and run it from
    Workspace > Scripts. Re-running it does not duplicate markers.

{music}

Not exported (re-create in Resolve if wanted)
  * The 9:16 reframing / crop path of landscape clips and the photo Ken Burns motion: clips keep
    their full frame - use Inspector > Transform (or Smart Reframe in Studio) on the vertical timeline.
  * Whip / zoom / flash transitions (cuts with a Cyan marker), titles, hook text and captions
    (Yellow/Purple markers carry the text), LUTs and the reel's colour pipeline.
  * Speed changes are exported as constant-speed retimes; crossfades as centred cross dissolves
    (shortened when the media has no handles - see the Cyan markers).
  * Clip audio is not placed on the timeline (the reel uses the music only).

Notes
{notes}
"""


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------
def export_resolve(tl: Timeline, out_dir: Path, cfg, *, retime: Literal["record", "source"] = "record") -> list[Path]:
    """Write the Resolve timelines (+ Windows variants), marker script, RESOLVE.txt and any
    converted/transcoded media into ``out_dir``; returns the files written."""
    out_dir = Path(os.path.abspath(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    proj = prepare_resolve(tl, out_dir, cfg)
    rc = cfg.resolve
    name = proj.base_name
    written: list[Path] = []
    variants: list[tuple[str, dict[str, str] | None]] = [("", None)]
    if rc.path_map:
        variants.append((".windows", dict(rc.path_map)))
        refs = [it.ref.path for it in proj.items] + ([proj.music.ref.path] if proj.music else [])
        unmapped = sorted({p for p in refs if map_path(p, rc.path_map) is None})
        if unmapped:
            proj.notes.append(f"path_map does not cover {len(unmapped)} file(s) (kept as is in the .windows "
                              f"variants), e.g. {unmapped[0]}")
    for suffix, pm in variants:
        if "otio" in rc.formats:
            written.append(export_otio(proj, out_dir / f"{name}{suffix}.otio", pm, retime))
        if "fcpxml" in rc.formats:
            written.append(export_fcpxml(proj, out_dir / f"{name}{suffix}.fcpxml", pm))
    written.append(write_marker_script(proj, out_dir / "resolve_add_markers.py"))
    readme = out_dir / "RESOLVE.txt"
    media = list(dict.fromkeys(proj.media_files))
    atomic_write_text(readme, _readme(proj, [*written, readme, *media]))
    written.append(readme)
    for n in proj.notes:
        log.warning("resolve export: %s", n)
    log.info("resolve export: %d clips, %d markers -> %s", len(proj.items), len(proj.markers), out_dir)
    return written + media
