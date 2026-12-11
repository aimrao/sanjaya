"""Metadata extraction: exiftool + ffprobe -> normalized fields (pure functions where possible)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .util import ToolError, ffprobe_json, log, run

PHOTO_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".dng"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v"}
MEDIA_EXTS = PHOTO_EXTS | VIDEO_EXTS

# iPhone screen aspect ratios are ~2.16 (19.5:9); camera footage is <= 16:9 (1.78).
SCREEN_ASPECT_MIN = 2.0
_LOG_RE = re.compile(r"apple[\s_-]*log", re.I)


def media_type(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in PHOTO_EXTS:
        return "photo"
    if ext in VIDEO_EXTS:
        return "video"
    return None


# --------------------------------------------------------------------------------------------
# exiftool
# --------------------------------------------------------------------------------------------
def exiftool_batch(paths: list[Path]) -> dict[str, dict]:
    """Read metadata for many files in one exiftool process (read-only; never writes)."""
    if not paths:
        return {}
    argfile = "\n".join(str(p) for p in paths).encode("utf-8")
    res = run(
        ["exiftool", "-json", "-n", "-G1", "-a", "-charset", "filename=utf8",
         "-api", "largefilesupport=1", "-@", "-"],
        input=argfile, check=False,
    )
    if res.returncode not in (0, 1):  # 1 = some files had minor errors
        raise ToolError(res.stderr.decode("utf-8", "replace")[-2000:])
    out: dict[str, dict] = {}
    try:
        items = json.loads(res.stdout or b"[]")
    except json.JSONDecodeError as e:
        raise ToolError(f"exiftool produced invalid JSON: {e}") from e
    for item in items:
        src = item.get("SourceFile")
        if src:
            out[str(Path(src))] = {k: v for k, v in item.items() if not (isinstance(v, str) and len(v) > 600)}
    return out


def tag(meta: dict, *names: str) -> Any:
    """First non-empty value for any of ``names`` (``Group:Tag`` exact or bare ``Tag`` in any group)."""
    for name in names:
        if ":" in name:
            v = meta.get(name)
            if v not in (None, "", "0000:00:00 00:00:00"):
                return v
        else:
            for k, v in meta.items():
                if (k == name or k.endswith(":" + name)) and v not in (None, "", "0000:00:00 00:00:00"):
                    return v
    return None


# --------------------------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------------------------
_DT_RE = re.compile(
    r"^(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})(\.\d+)?\s*(Z|[+\-]\d{2}:?\d{2})?"
)


def parse_offset(s: str | None) -> timedelta | None:
    if not s or not isinstance(s, str):
        return None
    s = s.strip()
    if s == "Z":
        return timedelta(0)
    m = re.match(r"^([+\-])(\d{2}):?(\d{2})$", s)
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    return sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))


def parse_dt(value: Any, subsec: Any = None) -> tuple[datetime | None, bool]:
    """Parse exif-style datetime. Returns (datetime, aware?)."""
    if not value or not isinstance(value, str):
        return None, False
    m = _DT_RE.match(value.strip())
    if not m:
        return None, False
    y, mo, d, hh, mm, ss = (int(m.group(i)) for i in range(1, 7))
    if y < 1971:
        return None, False
    frac = m.group(7)
    us = int(round(float(frac) * 1e6)) if frac else 0
    if not frac and subsec not in (None, ""):
        digits = re.sub(r"\D", "", str(subsec))[:6]
        if digits:
            us = int(digits.ljust(6, "0"))
    try:
        dt = datetime(y, mo, d, hh, mm, ss, min(us, 999999))
    except ValueError:
        return None, False
    off = parse_offset(m.group(8)) if m.group(8) else None
    if off is not None:
        return dt.replace(tzinfo=timezone(off)), True
    return dt, False


@dataclass
class RawTime:
    """What metadata tells us about capture time before timezone resolution."""

    aware: datetime | None = None  # has explicit offset
    utc: datetime | None = None  # known UTC instant without local offset (GPS stamp / QuickTime UTC)
    naive: datetime | None = None  # local wall clock without offset
    source: str = "none"

    def to_json(self) -> dict:
        return {
            "aware": self.aware.isoformat() if self.aware else None,
            "utc": self.utc.isoformat() if self.utc else None,
            "naive": self.naive.isoformat() if self.naive else None,
            "source": self.source,
        }

    @classmethod
    def from_json(cls, d: dict) -> RawTime:
        f = datetime.fromisoformat
        return cls(
            aware=f(d["aware"]) if d.get("aware") else None,
            utc=f(d["utc"]) if d.get("utc") else None,
            naive=f(d["naive"]) if d.get("naive") else None,
            source=d.get("source", "none"),
        )


def extract_time(meta: dict, media: str, mtime: float | None = None) -> RawTime:
    rt = RawTime()
    if media == "photo":
        dto = tag(meta, "ExifIFD:DateTimeOriginal", "XMP-exif:DateTimeOriginal", "IFD0:ModifyDate",
                  "XMP-photoshop:DateCreated", "XMP-xmp:CreateDate", "PNG:CreationTime")
        sub = tag(meta, "ExifIFD:SubSecTimeOriginal")
        off = tag(meta, "ExifIFD:OffsetTimeOriginal", "ExifIFD:OffsetTime", "ExifIFD:OffsetTimeDigitized")
        dt, aware = parse_dt(dto, sub)
        if dt is not None and not aware and off:
            o = parse_offset(off)
            if o is not None:
                dt, aware = dt.replace(tzinfo=timezone(o)), True
        if dt is not None and aware:
            rt.aware, rt.source = dt, "exif_offset"
        elif dt is not None:
            rt.naive, rt.source = dt, "exif_naive"
        gd, gt = tag(meta, "GPS:GPSDateStamp"), tag(meta, "GPS:GPSTimeStamp")
        if gd and gt is not None:
            try:
                h, m, s = _gps_hms(gt)
                gdt = datetime.strptime(str(gd), "%Y:%m:%d").replace(tzinfo=UTC)
                rt.utc = gdt + timedelta(hours=h, minutes=m, seconds=s)
            except (ValueError, TypeError):
                pass
    else:
        cd = tag(meta, "Keys:CreationDate", "UserData:DateTimeOriginal", "XMP-exif:DateTimeOriginal",
                 "XMP-xmp:CreateDate")
        dt, aware = parse_dt(cd)
        if dt is not None and aware:
            rt.aware, rt.source = dt, "quicktime_offset"
        elif dt is not None:
            rt.naive, rt.source = dt, "quicktime_naive"
        # QuickTime CreateDate is UTC by specification.
        qt = tag(meta, "QuickTime:CreateDate", "Track1:MediaCreateDate", "QuickTime:MediaCreateDate")
        qdt, qaware = parse_dt(qt)
        if qdt is not None:
            rt.utc = qdt if qaware else qdt.replace(tzinfo=UTC)
            if rt.source == "none":
                rt.source = "quicktime_utc"
    if rt.source == "none" and rt.utc is None and mtime:
        rt.utc = datetime.fromtimestamp(mtime, tz=UTC)
        rt.source = "file_mtime"
    elif rt.source == "none" and rt.utc is not None:
        rt.source = "gps_utc"
    return rt


def _gps_hms(v: Any) -> tuple[int, int, float]:
    if isinstance(v, (int, float)):
        s = float(v)
        return int(s // 3600), int((s % 3600) // 60), s % 60
    parts = [float(x) for x in re.split(r"[: ]", str(v).strip()) if x]
    while len(parts) < 3:
        parts.append(0.0)
    return int(parts[0]), int(parts[1]), parts[2]


# --------------------------------------------------------------------------------------------
# GPS / camera
# --------------------------------------------------------------------------------------------
def extract_gps(meta: dict) -> tuple[float | None, float | None, float | None]:
    lat = tag(meta, "Composite:GPSLatitude", "GPS:GPSLatitude", "XMP-exif:GPSLatitude")
    lon = tag(meta, "Composite:GPSLongitude", "GPS:GPSLongitude", "XMP-exif:GPSLongitude")
    alt = tag(meta, "Composite:GPSAltitude", "GPS:GPSAltitude")
    if lat is None or lon is None:
        coords = tag(meta, "Keys:GPSCoordinates", "UserData:GPSCoordinates")
        if isinstance(coords, str):
            nums = re.findall(r"[+\-]?\d+(?:\.\d+)?", coords)
            if len(nums) >= 2:
                lat, lon = float(nums[0]), float(nums[1])
                alt = float(nums[2]) if len(nums) > 2 else None
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        return None, None, None
    if (abs(lat_f) < 1e-9 and abs(lon_f) < 1e-9) or abs(lat_f) > 90 or abs(lon_f) > 180:
        return None, None, None
    try:
        alt_f = float(alt) if alt is not None else None
    except (TypeError, ValueError):
        alt_f = None
    return lat_f, lon_f, alt_f


def extract_camera(meta: dict) -> dict:
    return {
        "make": _s(tag(meta, "IFD0:Make", "Keys:Make", "UserData:Make", "XMP-tiff:Make")),
        "model": _s(tag(meta, "IFD0:Model", "Keys:Model", "UserData:Model", "XMP-tiff:Model")),
        "lens": _s(tag(meta, "ExifIFD:LensModel", "Keys:LensModel", "XMP-exifEX:LensModel")),
        "software": _s(tag(meta, "IFD0:Software", "Keys:Software", "UserData:Software", "QuickTime:HandlerVendorID",
                           "XMP-xmp:CreatorTool", "Keys:Encoder")),
        "content_id": _s(tag(meta, "MakerNotes:ContentIdentifier", "Apple:ContentIdentifier",
                             "Keys:ContentIdentifier", "ContentIdentifier")),
        "burst_id": _s(tag(meta, "MakerNotes:BurstUUID", "Apple:BurstUUID", "BurstUUID")),
    }


def _s(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def is_screenshot_photo(path: Path, meta: dict, width: int | None, height: int | None) -> bool:
    comment = str(tag(meta, "ExifIFD:UserComment", "XMP-exif:UserComment", "UserComment") or "")
    if "screenshot" in comment.lower():
        return True
    if "screenshot" in path.name.lower():
        return True
    cam = extract_camera(meta)
    if path.suffix.lower() == ".png" and not cam["make"] and not cam["model"]:
        return True
    return False


def is_screen_recording(path: Path, meta: dict, width: int | None, height: int | None,
                        has_gps: bool) -> bool:
    name = path.name.lower()
    if name.startswith("rpreplay") or "screen recording" in name or "screenrecording" in name:
        return True
    cam = extract_camera(meta)
    if cam["make"] or cam["model"] or has_gps or not width or not height:
        return False
    aspect = max(width, height) / max(1, min(width, height))
    return aspect >= SCREEN_ASPECT_MIN


# --------------------------------------------------------------------------------------------
# Video probing / colour classification
# --------------------------------------------------------------------------------------------
def _ratio(s: str | None) -> float | None:
    if not s or s in ("0/0", "N/A"):
        return None
    if "/" in s:
        n, d = s.split("/")
        return float(n) / float(d) if float(d) else None
    return float(s)


def probe_video(path: Path) -> dict:
    return summarize_probe(ffprobe_json(path))


def summarize_probe(pj: dict) -> dict:
    streams = pj.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    out: dict[str, Any] = {"has_audio": a is not None}
    if not v:
        return out
    rotation = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rotation = int(round(float(sd["rotation"])))
    if not rotation and v.get("tags", {}).get("rotate"):
        rotation = -int(v["tags"]["rotate"])
    w, h = int(v.get("width", 0)), int(v.get("height", 0))
    if abs(rotation) % 180 == 90:
        w, h = h, w
    avg = _ratio(v.get("avg_frame_rate"))
    rfr = _ratio(v.get("r_frame_rate"))
    fps = avg or rfr
    dur = float(v.get("duration") or pj.get("format", {}).get("duration") or 0.0)
    pix = v.get("pix_fmt") or ""
    depth = 10 if ("10" in pix or "p010" in pix) else (12 if "12" in pix else 8)
    if v.get("bits_per_raw_sample") and str(v["bits_per_raw_sample"]).isdigit():
        depth = int(v["bits_per_raw_sample"])
    dovi = None
    for sd in v.get("side_data_list", []) or []:
        if "dv_profile" in sd:
            dovi = int(sd["dv_profile"])
    tc = None
    for s in streams:
        tc = tc or (s.get("tags") or {}).get("timecode")
    tc = tc or (pj.get("format", {}).get("tags") or {}).get("timecode")
    nb = v.get("nb_frames")
    out.update({
        "width": w, "height": h, "rotation": rotation, "fps": fps, "duration": dur,
        "frames": int(nb) if nb and str(nb).isdigit() else (int(round(dur * fps)) if fps else None),
        "vcodec": v.get("codec_name"), "profile": v.get("profile"), "pix_fmt": pix, "bit_depth": depth,
        "color_primaries": v.get("color_primaries"), "color_transfer": v.get("color_transfer"),
        "color_space": v.get("color_space"), "color_range": v.get("color_range"),
        "dovi_profile": dovi, "timecode": tc,
    })
    return out


def apple_log_marker(path: Path, max_moov: int = 64 * 1024 * 1024) -> str | None:
    """Detect Apple Log from the ``logs`` box in the sample description (exiftool/ffprobe don't
    expose it). Returns ``apple_log`` / ``apple_log2`` or None."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            pos = 0
            while pos + 8 <= size:
                f.seek(pos)
                hdr = f.read(16)
                box_size = int.from_bytes(hdr[0:4], "big")
                box_type = hdr[4:8]
                header = 8
                if box_size == 1:
                    box_size = int.from_bytes(hdr[8:16], "big")
                    header = 16
                elif box_size == 0:
                    box_size = size - pos
                if box_size < header:
                    return None
                if box_type == b"moov":
                    f.seek(pos)
                    data = f.read(min(box_size, max_moov))
                    if b"apple-wide-gamut.apple-log" in data:
                        return "apple_log2"
                    if b"apple-log" in data:
                        return "apple_log"
                    return None
                pos += box_size
    except OSError:
        return None
    return None


def classify_color(probe: dict, meta: dict, marker: str | None = None, camera: str = "") -> tuple[str, str | None]:
    """Return (hdr, log_profile). hdr in {sdr, hlg, pq}; log_profile 'apple_log'/'apple_log2' or None."""
    trc = (probe.get("color_transfer") or "").lower()
    prim = (probe.get("color_primaries") or "").lower()
    if marker:
        return "sdr", marker
    for k, v in meta.items():
        if k == "SourceFile" or k.startswith(("System:", "File:", "ExifTool:")):
            continue
        if isinstance(v, str) and _LOG_RE.search(v):
            return "sdr", "apple_log"
    if trc in ("arib-std-b67",):
        return "hlg", None
    if trc in ("smpte2084",):
        return "pq", None
    if probe.get("dovi_profile") is not None:
        # DV without a recognised base transfer: iPhone profile 8.4 is HLG compatible.
        return "hlg", None
    # Apple Log is written as BT.2020 primaries + unspecified transfer + BT.2020 matrix.
    apple = any(x in camera.lower() for x in ("apple", "iphone", "blackmagic"))
    if apple and prim == "bt2020" and trc in ("", "unknown", "unspecified") and (probe.get("bit_depth") or 8) >= 10:
        return "sdr", "apple_log"
    return "sdr", None


def capture_fps(probe: dict, meta: dict) -> float | None:
    fps = probe.get("fps")
    cfps = tag(meta, "Keys:CameraFrameRate", "QuickTime:VideoFrameRate", "VideoFrameRate")
    try:
        if cfps:
            fps = max(float(cfps), float(fps or 0))
    except (TypeError, ValueError):
        pass
    return fps


def is_slomo(probe: dict, meta: dict) -> bool:
    fps = capture_fps(probe, meta) or 0
    intent = tag(meta, "Keys:FullFrameRatePlaybackIntent")
    if fps >= 100:
        return True
    return bool(fps >= 48 and intent is not None and str(intent) in ("0", "False"))


def image_size(meta: dict) -> tuple[int | None, int | None]:
    w = tag(meta, "Composite:ImageSize")
    if isinstance(w, str) and " " in w:
        a, b = w.split()[:2]
        try:
            ww, hh = int(float(a)), int(float(b))
        except ValueError:
            ww = hh = None
    else:
        ww = _int(tag(meta, "File:ImageWidth", "ExifIFD:ExifImageWidth", "PNG:ImageWidth", "IFD0:ImageWidth"))
        hh = _int(tag(meta, "File:ImageHeight", "ExifIFD:ExifImageHeight", "PNG:ImageHeight", "IFD0:ImageHeight"))
    orient = _int(tag(meta, "IFD0:Orientation", "Orientation"))
    if ww and hh and orient in (5, 6, 7, 8):
        ww, hh = hh, ww
    return ww, hh


def _int(v: Any) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def log_warn_once(msg: str, _seen: set[str] = set()) -> None:  # noqa: B006
    if msg not in _seen:
        _seen.add(msg)
        log.warning(msg)
