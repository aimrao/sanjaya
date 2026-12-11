"""Ingest: scan sources, hash, read metadata, then resolve time zones / GPS / Live Photo pairs."""

from __future__ import annotations

import bisect
import fnmatch
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

from .catalog import Catalog, now_iso
from .config import Config
from .media import (
    MEDIA_EXTS,
    RawTime,
    apple_log_marker,
    capture_fps,
    classify_color,
    exiftool_batch,
    extract_camera,
    extract_gps,
    extract_time,
    image_size,
    is_screen_recording,
    is_screenshot_photo,
    is_slomo,
    media_type,
    probe_video,
)
from .util import chunks, hash_file, log, progress

INGEST_VERSION = 1


@dataclass
class IngestReport:
    scanned: int = 0
    hashed: int = 0
    new_assets: int = 0
    duplicates: int = 0
    missing: int = 0
    errors: list[str] = field(default_factory=list)


def scan(sources: list[Path], exclude_globs: list[str], exclude_dirs: list[Path]) -> list[Path]:
    excl = [p.resolve() for p in exclude_dirs if p]
    out: list[Path] = []
    for src in sources:
        src = Path(src)
        if src.is_file():
            if src.suffix.lower() in MEDIA_EXTS:
                out.append(src.resolve())
            continue
        for root, dirs, files in os.walk(src, followlinks=False):
            rp = Path(root).resolve()
            dirs[:] = sorted(
                d for d in dirs
                if not d.startswith(".") and not any(_is_relative(rp / d, e) for e in excl)
            )
            for f in sorted(files):
                if any(fnmatch.fnmatch(f, g) for g in exclude_globs):
                    continue
                p = rp / f
                if p.suffix.lower() in MEDIA_EXTS and not p.is_symlink():
                    out.append(p)
    # dedupe preserving order
    seen: set[str] = set()
    uniq = []
    for p in out:
        if str(p) not in seen:
            seen.add(str(p))
            uniq.append(p)
    return uniq


def _is_relative(p: Path, base: Path) -> bool:
    try:
        p.resolve().relative_to(base)
        return True
    except ValueError:
        return False


def ingest(cfg: Config, cat: Catalog, sources: list[Path] | None = None) -> IngestReport:
    rep = IngestReport()
    sources = [Path(s) for s in (sources or cfg.sources)]
    if not sources:
        raise ValueError("no sources given (pass paths or set `sources` in sanjaya.toml)")
    files = scan(sources, cfg.ingest.exclude_globs, [cfg.workdir, cfg.library])
    rep.scanned = len(files)
    log.info("scanned %d media files", len(files))

    # 1. hash (incremental: reuse when size + mtime unchanged)
    todo: list[tuple[Path, os.stat_result]] = []
    path_hash: dict[str, str] = {}
    for p in files:
        st = p.stat()
        fe = cat.file_entry(str(p))
        if fe and fe["size"] == st.st_size and fe["mtime_ns"] == st.st_mtime_ns:
            path_hash[str(p)] = fe["hash"]
        else:
            todo.append((p, st))
    if todo:
        with progress() as prog, ThreadPoolExecutor(max_workers=cfg.ingest.workers) as ex:
            t = prog.add_task("hashing", total=len(todo))
            futs = {ex.submit(hash_file, p): (p, st) for p, st in todo}
            rows = []
            for fut in as_completed(futs):
                p, st = futs[fut]
                try:
                    h = fut.result()
                except OSError as e:
                    rep.errors.append(f"{p}: {e}")
                    continue
                path_hash[str(p)] = h
                rows.append((str(p), h, st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino, now_iso()))
                prog.advance(t)
            cat.executemany(
                "INSERT INTO files(path, hash, size, mtime_ns, dev, ino, last_seen, missing) "
                "VALUES (?,?,?,?,?,?,?,0) ON CONFLICT(path) DO UPDATE SET hash=excluded.hash, "
                "size=excluded.size, mtime_ns=excluded.mtime_ns, dev=excluded.dev, ino=excluded.ino, "
                "last_seen=excluded.last_seen, missing=0", rows)
    rep.hashed = len(todo)
    seen_now = set(path_hash)
    # mark missing paths under the scanned sources
    roots = [str(Path(s).resolve()) for s in sources]
    missing_rows = [r["path"] for r in cat.query("SELECT path FROM files WHERE missing=0")
                    if r["path"] not in seen_now and any(r["path"].startswith(rt) for rt in roots)]
    if missing_rows:
        cat.executemany("UPDATE files SET missing=1 WHERE path=?", [(p,) for p in missing_rows])
    rep.missing = len(missing_rows)

    # 2. metadata for new content hashes
    hash_paths: dict[str, list[str]] = {}
    for p, h in path_hash.items():
        hash_paths.setdefault(h, []).append(p)
    rep.duplicates = sum(len(v) - 1 for v in hash_paths.values())
    known = {r["hash"]: r for r in cat.query("SELECT hash, path, meta_json FROM assets")}
    new = []
    for h, paths in hash_paths.items():
        row = known.get(h)
        if row is None or json.loads(row["meta_json"] or "{}").get("ingest_version") != INGEST_VERSION:
            new.append((h, Path(sorted(paths)[0])))
        elif row["path"] not in paths and not Path(row["path"]).exists():
            cat.execute("UPDATE assets SET path=? WHERE hash=?", (sorted(paths)[0], h))
    if new:
        _read_metadata(cfg, cat, new, rep)
    rep.new_assets = len(new)
    resolve_all(cfg, cat)
    return rep


def _read_metadata(cfg: Config, cat: Catalog, new: list[tuple[str, Path]], rep: IngestReport) -> None:
    batches = list(chunks(new, cfg.ingest.exiftool_batch))
    with progress() as prog, ThreadPoolExecutor(max_workers=max(1, min(cfg.ingest.workers, 8))) as ex:
        t = prog.add_task("metadata", total=len(new))
        futs = [ex.submit(_process_batch, cfg, list(b)) for b in batches]
        for fut in as_completed(futs):
            try:
                rows, errs = fut.result()
            except Exception as e:
                rep.errors.append(str(e))
                continue
            rep.errors.extend(errs)
            for row in rows:
                cat.upsert("assets", row)
            prog.advance(t, len(rows) + len(errs))


def _process_batch(cfg: Config, batch: list[tuple[str, Path]]) -> tuple[list[dict], list[str]]:
    metas = exiftool_batch([p for _, p in batch])
    rows, errs = [], []
    for h, p in batch:
        try:
            rows.append(_build_row(h, p, metas.get(str(p), {})))
        except Exception as e:
            log.exception("failed to read %s", p)
            errs.append(f"{p}: {e}")
    return rows, errs


def _build_row(h: str, p: Path, meta: dict) -> dict:
    media = media_type(p)
    st = p.stat()
    rt = extract_time(meta, media or "photo", st.st_mtime)
    lat, lon, alt = extract_gps(meta)
    cam = extract_camera(meta)
    row: dict = {
        "hash": h, "path": str(p), "ext": p.suffix.lower().lstrip("."), "media": media,
        "make": cam["make"], "model": cam["model"], "lens": cam["lens"], "software": cam["software"],
        "content_id": cam["content_id"], "burst_id": cam["burst_id"],
        "lat": lat, "lon": lon, "alt": alt, "gps_source": "exif" if lat is not None else None,
        "ingested_at": now_iso(), "updated_at": now_iso(),
    }
    probe: dict = {}
    if media == "video":
        probe = probe_video(p)
        camera = " ".join(str(cam[k] or "") for k in ("make", "model", "software"))
        hdr, log_profile = classify_color(probe, meta, apple_log_marker(p), camera)
        cfps = capture_fps(probe, meta)
        row.update({
            "width": probe.get("width"), "height": probe.get("height"), "rotation": probe.get("rotation"),
            "duration": probe.get("duration"), "fps": probe.get("fps"), "capture_fps": cfps,
            "frames": probe.get("frames"), "vcodec": probe.get("vcodec"), "pix_fmt": probe.get("pix_fmt"),
            "bit_depth": probe.get("bit_depth"), "color_primaries": probe.get("color_primaries"),
            "color_transfer": probe.get("color_transfer"), "color_space": probe.get("color_space"),
            "color_range": probe.get("color_range"), "hdr": hdr, "log_profile": log_profile,
            "dovi_profile": probe.get("dovi_profile"), "has_audio": int(bool(probe.get("has_audio"))),
            "timecode": probe.get("timecode"), "is_slomo": int(is_slomo(probe, meta)),
        })
        kind = "screen_recording" if is_screen_recording(p, meta, row["width"], row["height"], lat is not None) else "video"
    else:
        w, hgt = image_size(meta)
        row.update({"width": w, "height": hgt, "hdr": "sdr"})
        kind = "screenshot" if is_screenshot_photo(p, meta, w, hgt) else "photo"
    row["kind"] = kind
    row["exclude_reason"] = kind if kind in ("screenshot", "screen_recording") else None
    row["meta_json"] = json.dumps({
        "ingest_version": INGEST_VERSION, "base_kind": kind, "raw_time": rt.to_json(),
        "gps_exif": [lat, lon, alt] if lat is not None else None, "exif": meta,
    }, ensure_ascii=False, default=str)
    row["probe_json"] = json.dumps(probe) if probe else None
    return row


# ============================================================================================
# Post-pass: time zones, GPS interpolation, Live Photo pairing
# ============================================================================================
@lru_cache(maxsize=1)
def _tzfinder():
    from timezonefinder import TimezoneFinder

    return TimezoneFinder()


@lru_cache(maxsize=4096)
def tz_for(lat: float, lon: float) -> str | None:
    try:
        return _tzfinder().timezone_at(lng=lon, lat=lat)
    except Exception:
        return None


def system_zone_name() -> str | None:
    """IANA name of the machine's zone (TZ env or /etc/localtime symlink)."""
    tz = os.environ.get("TZ")
    if tz and "/" in tz:
        return tz.lstrip(":")
    try:
        target = os.path.realpath("/etc/localtime")
        if "zoneinfo/" in target:
            return target.split("zoneinfo/", 1)[1]
    except OSError:
        pass
    return None


def resolve_all(cfg: Config, cat: Catalog) -> None:
    rows = cat.query("SELECT hash, path, media, kind, duration, content_id, meta_json FROM assets")
    present = {r["hash"] for r in cat.query("SELECT DISTINCT hash FROM files WHERE missing=0")}
    items = []
    for r in rows:
        meta = json.loads(r["meta_json"] or "{}")
        rt = RawTime.from_json(meta.get("raw_time") or {})
        gps = meta.get("gps_exif")
        items.append({
            "hash": r["hash"], "path": r["path"], "media": r["media"], "base_kind": meta.get("base_kind", r["kind"]),
            "duration": r["duration"], "content_id": r["content_id"], "rt": rt,
            "lat": gps[0] if gps else None, "lon": gps[1] if gps else None, "alt": gps[2] if gps else None,
            "gps_source": "exif" if gps else None, "gps_gap_s": None,
            "utc": None, "local": None, "offset": None, "tz_name": None, "tz_source": None,
            "present": r["hash"] in present,
        })
    default_name = cfg.ingest.default_timezone or system_zone_name()
    default_zone = ZoneInfo(default_name) if default_name else datetime.now().astimezone().tzinfo

    # Pass A: anything resolvable on its own
    pending = []
    for it in items:
        rt: RawTime = it["rt"]
        zone_name = tz_for(it["lat"], it["lon"]) if it["lat"] is not None else None
        if rt.aware is not None:
            _set_time(it, rt.aware.astimezone(UTC), rt.aware.utcoffset(), zone_name, rt.source)
        elif rt.utc is not None and rt.source != "file_mtime" and zone_name:
            z = ZoneInfo(zone_name)
            _set_time(it, rt.utc, rt.utc.astimezone(z).utcoffset(), zone_name, "gps")
        elif rt.naive is not None and zone_name:
            z = ZoneInfo(zone_name)
            loc = rt.naive.replace(tzinfo=z)
            _set_time(it, loc.astimezone(UTC), loc.utcoffset(), zone_name, "gps")
        else:
            pending.append(it)

    # Pass B: borrow the zone of the nearest resolved item, else the configured default
    resolved = sorted((it for it in items if it["utc"] is not None), key=lambda x: x["utc"])
    rkeys_utc = [it["utc"] for it in resolved]
    rkeys_local = sorted(((it["local"].replace(tzinfo=None), it) for it in resolved), key=lambda x: x[0])
    for it in pending:
        rt = it["rt"]
        neighbor = None
        if rt.utc is not None and resolved:
            neighbor = _nearest(rkeys_utc, resolved, rt.utc, timedelta(hours=12))
        elif rt.naive is not None and rkeys_local:
            neighbor = _nearest([k for k, _ in rkeys_local], [v for _, v in rkeys_local], rt.naive,
                                timedelta(hours=12))
        if neighbor is not None:
            zone = ZoneInfo(neighbor["tz_name"]) if neighbor["tz_name"] else timezone(neighbor["offset"])
            src, zone_name = "neighbor", neighbor["tz_name"]
        else:
            zone, src, zone_name = default_zone, "default", default_name
        if rt.utc is not None:
            _set_time(it, rt.utc, rt.utc.astimezone(zone).utcoffset(), zone_name, src if rt.source != "file_mtime" else "file_mtime")
        elif rt.naive is not None:
            loc = rt.naive.replace(tzinfo=zone)
            _set_time(it, loc.astimezone(UTC), loc.utcoffset(), zone_name, src)

    # Pass C: GPS interpolation from time-adjacent geotagged media (bounded window)
    _interpolate_gps(items, cfg.ingest.gps_interpolate_window_min * 60, cfg.ingest.gps_interpolate_max_speed_kmh)

    # Pass D: Live Photo pairing + kinds
    pairs = _pair_live_photos(items, cfg.ingest.live_photo_max_gap_s)
    for it in items:
        it["kind"] = it["base_kind"]
        it["parent_hash"] = None
        it["companion_hash"] = None
    by_hash = {it["hash"]: it for it in items}
    for photo_h, mov_h in pairs.items():
        by_hash[photo_h]["companion_hash"] = mov_h
        by_hash[mov_h]["kind"] = "live_motion"
        by_hash[mov_h]["parent_hash"] = photo_h

    updates = []
    for it in items:
        excl = None
        if it["kind"] in ("screenshot", "screen_recording", "live_motion"):
            excl = it["kind"]
        elif not it["present"]:
            excl = "missing"
        updates.append((
            it["kind"], it["parent_hash"], it["companion_hash"],
            it["utc"].isoformat() if it["utc"] else None,
            int(it["offset"].total_seconds() // 60) if it["offset"] is not None else None,
            it["tz_name"], it["tz_source"],
            it["local"].replace(tzinfo=None).isoformat() if it["local"] else None,
            it["lat"], it["lon"], it["alt"], it["gps_source"], it["gps_gap_s"], excl, now_iso(), it["hash"],
        ))
    cat.executemany(
        "UPDATE assets SET kind=?, parent_hash=?, companion_hash=?, time_utc=?, tz_offset_min=?, tz_name=?, "
        "tz_source=?, time_local=?, lat=?, lon=?, alt=?, gps_source=?, gps_gap_s=?, exclude_reason=?, "
        "updated_at=? WHERE hash=?", updates)
    log.info("resolved time zones / GPS / live photos for %d assets (%d live pairs)", len(items), len(pairs))


def _set_time(it: dict, utc: datetime, offset: timedelta | None, zone_name: str | None, source: str) -> None:
    it["utc"] = utc.astimezone(UTC)
    it["offset"] = offset
    it["tz_name"] = zone_name
    it["tz_source"] = source
    it["local"] = utc.astimezone(timezone(offset)) if offset is not None else utc


def _nearest(keys: list, vals: list, target, max_gap: timedelta):
    if not keys:
        return None
    i = bisect.bisect_left(keys, target)
    best, best_gap = None, None
    for j in (i - 1, i):
        if 0 <= j < len(keys):
            gap = abs(keys[j] - target)
            if best_gap is None or gap < best_gap:
                best, best_gap = vals[j], gap
    return best if best_gap is not None and best_gap <= max_gap else None


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    import math

    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


def _interpolate_gps(items: list[dict], window_s: float, max_speed_kmh: float) -> None:
    timed = sorted((it for it in items if it["utc"] is not None and it["base_kind"] in ("photo", "video")),
                   key=lambda x: x["utc"])
    geo = [it for it in timed if it["gps_source"] == "exif"]
    gkeys = [it["utc"] for it in geo]
    for it in timed:
        if it["gps_source"] == "exif":
            continue
        i = bisect.bisect_left(gkeys, it["utc"])
        prev = geo[i - 1] if i > 0 else None
        nxt = geo[i] if i < len(geo) else None
        dp = (it["utc"] - prev["utc"]).total_seconds() if prev else None
        dn = (nxt["utc"] - it["utc"]).total_seconds() if nxt else None
        okp = dp is not None and dp <= window_s
        okn = dn is not None and dn <= window_s
        if okp and okn:
            span = dp + dn
            dist = _haversine_km(prev["lat"], prev["lon"], nxt["lat"], nxt["lon"])
            speed = dist / max(span / 3600, 1e-6)
            if span > 0 and speed <= max_speed_kmh:
                f = dp / span
                it["lat"] = prev["lat"] + f * (nxt["lat"] - prev["lat"])
                it["lon"] = prev["lon"] + f * (nxt["lon"] - prev["lon"])
            else:  # implausible jump between anchors: take the nearer one
                src = prev if dp <= dn else nxt
                it["lat"], it["lon"] = src["lat"], src["lon"]
            it["gps_gap_s"] = min(dp, dn)
        elif okp or okn:
            src = prev if okp else nxt
            it["lat"], it["lon"] = src["lat"], src["lon"]
            it["gps_gap_s"] = dp if okp else dn
        else:
            continue
        it["alt"] = None
        it["gps_source"] = "interpolated"


def _pair_live_photos(items: list[dict], max_gap_s: float) -> dict[str, str]:
    """Map still hash -> motion clip hash. ContentIdentifier first, then same-stem fallback."""
    photos = [it for it in items if it["base_kind"] == "photo"]
    movs = [it for it in items if it["base_kind"] == "video" and (it["duration"] or 99) <= 4.5]
    pairs: dict[str, str] = {}
    used: set[str] = set()
    by_cid = {}
    for m in movs:
        if m["content_id"]:
            by_cid.setdefault(m["content_id"], m)
    for p in photos:
        m = by_cid.get(p["content_id"]) if p["content_id"] else None
        if m and m["hash"] not in used:
            pairs[p["hash"]] = m["hash"]
            used.add(m["hash"])
    by_stem: dict[tuple[str, str], list[dict]] = {}
    for m in movs:
        if m["hash"] in used:
            continue
        pp = Path(m["path"])
        by_stem.setdefault((str(pp.parent), pp.stem.lower()), []).append(m)
    for p in photos:
        if p["hash"] in pairs:
            continue
        pp = Path(p["path"])
        for m in by_stem.get((str(pp.parent), pp.stem.lower()), []):
            if m["hash"] in used:
                continue
            if p["utc"] and m["utc"] and abs((p["utc"] - m["utc"]).total_seconds()) > max_gap_s:
                continue
            pairs[p["hash"]] = m["hash"]
            used.add(m["hash"])
            break
    return pairs
