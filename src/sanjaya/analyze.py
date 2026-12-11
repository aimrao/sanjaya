"""Analysis: cheap pre-filters, video shots/motion, dedup grouping and vision tagging."""

from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import color as colormod
from .catalog import Catalog
from .config import Config
from .imaging import (
    contact_sheet,
    ensure_photo_proxy,
    phash,
    phash_distance,
    photo_metrics,
    proxy_path,
    quality_score,
    sharpness,
    spectral_residual_saliency,
    subject_x,
)
from .llm import LLMClient, user_message
from .prompts import AESTHETIC_RUBRIC, PHOTO_USER, TAG_PROMPT_VERSION, TAG_SYSTEM, VIDEO_USER
from .schemas import MediaTags
from .util import ToolError, log, progress, run

METRICS_VERSION = 1


@dataclass
class AnalyzeReport:
    photos: int = 0
    videos: int = 0
    shots: int = 0
    tagged: int = 0
    tag_errors: int = 0
    errors: list[str] = field(default_factory=list)


# ============================================================================================
# Workers (run in subprocesses; must be top-level + picklable)
# ============================================================================================
def _photo_job(job: dict) -> dict:
    proxy = ensure_photo_proxy(Path(job["cache_dir"]), job["hash"], Path(job["path"]))
    m = photo_metrics(proxy)
    with Image.open(proxy) as im:
        m["subject_x_sal"] = subject_x(np.asarray(im.convert("RGB")))
    return m


def _scene_seconds(tc) -> float:
    for attr in ("get_seconds", "seconds"):
        v = getattr(tc, attr, None)
        if v is not None:
            return float(v() if callable(v) else v)
    return float(tc)


def _video_job(job: dict) -> dict:
    cache = Path(job["cache_dir"])
    h, src = job["hash"], Path(job["path"])
    pfps, short = job["proxy_fps"], job["proxy_short_side"]
    proxy = proxy_path(cache, h, "vproxy", "mp4")
    if not proxy.exists():
        proxy.parent.mkdir(parents=True, exist_ok=True)
        tmp = proxy.with_suffix(".tmp.mp4")
        vf = ",".join([*job["chain"], f"fps={pfps}",
                       f"scale='if(gt(iw,ih),-2,{short})':'if(gt(iw,ih),{short},-2)':flags=bicubic",
                       "format=yuv420p"])
        run(["ffmpeg", "-nostdin", "-v", "error", "-y", *job["hwdec"], *job["hw"], "-i", src, "-map", "0:v:0",
             "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", tmp])
        tmp.replace(proxy)

    # Pass 1: per-frame metrics + optical flow at flow_fps
    cap = cv2.VideoCapture(str(proxy))
    step = max(1, round(pfps / job["flow_fps"]))
    times, sharp, bright, gx, gy, resid, sal_x = [], [], [], [], [], [], []
    prev = None
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scale = 320 / g.shape[1]
            g = cv2.resize(g, (320, max(2, round(g.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            t = i / pfps
            times.append(t)
            sharp.append(sharpness(g) * (1 / scale) ** 0.5)
            bright.append(float(g.mean()) / 255)
            sal = spectral_residual_saliency(g)
            col = sal.sum(axis=0)
            sal_x.append(float((col * np.linspace(0, 1, len(col))).sum() / max(col.sum(), 1e-6)))
            if prev is not None:
                flow = cv2.calcOpticalFlowFarneback(prev, g, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                med = np.median(flow.reshape(-1, 2), axis=0)
                gx.append(float(med[0]) / g.shape[1] * (pfps / step))
                gy.append(float(med[1]) / g.shape[1] * (pfps / step))
                resid.append(float(np.abs(flow - med).mean()) / g.shape[1] * (pfps / step))
            else:
                gx.append(0.0)
                gy.append(0.0)
                resid.append(0.0)
            prev = g
        i += 1
    cap.release()
    n_frames = i
    duration = n_frames / pfps if n_frames else float(job.get("duration") or 0)
    if not times:
        raise ToolError(f"no frames decoded from {src}")

    T = np.array(times)
    GX, GY, R = np.array(gx), np.array(gy), np.array(resid)
    SH, BR = np.array(sharp), np.array(bright)
    # Camera shake = high-frequency part of global motion (fraction of frame width per second).
    k = 5
    smooth_x = np.convolve(GX, np.ones(k) / k, mode="same")
    smooth_y = np.convolve(GY, np.ones(k) / k, mode="same")
    HF = np.hypot(GX - smooth_x, GY - smooth_y)
    ACT = np.hypot(smooth_x, smooth_y) + R

    # Shot detection
    try:
        from scenedetect import ContentDetector, detect

        scenes = detect(str(proxy), ContentDetector(threshold=job["shot_threshold"],
                                                    min_scene_len=max(2, int(job["min_shot_s"] * pfps))))
        bounds = [(_scene_seconds(a), _scene_seconds(b)) for a, b in scenes]
    except Exception as e:  # noqa: BLE001
        bounds = []
        job_log = f"scenedetect failed: {e}"
    else:
        job_log = None
    if not bounds:
        bounds = [(0.0, duration)]
    bounds[-1] = (bounds[-1][0], max(bounds[-1][1], duration))

    q_sharp = np.clip(np.log10(np.maximum(SH, 1)) / 2.6, 0, 1)
    q_exp = 1 - np.clip(np.abs(BR - 0.45) * 1.6, 0, 1)
    q_shake = 1 - np.clip(HF / 0.08, 0, 1)
    Q = 0.45 * q_sharp + 0.2 * q_exp + 0.35 * q_shake

    shots = []
    for idx, (s, e) in enumerate(bounds):
        sel = (T >= s) & (T < e)
        if not sel.any():
            sel = np.abs(T - (s + e) / 2) == np.abs(T - (s + e) / 2).min()
        trim = min(0.25, (e - s) * 0.1)
        us, ue = s + trim, e - trim
        win = min(job["window_s"], max(0.3, ue - us))
        ts, qs = T[sel], Q[sel]
        best_start, best_q = us, -1.0
        for t0 in np.unique(np.clip(np.concatenate([[us], ts]), us, max(us, ue - win))):
            m = (ts >= t0) & (ts <= t0 + win)
            if m.any():
                qv = float(qs[m].mean() - 0.5 * qs[m].std())
                if qv > best_q:
                    best_q, best_start = qv, float(t0)
        shots.append({
            "idx": idx, "start": float(s), "end": float(e), "motion": float(ACT[sel].mean()),
            "shake": float(HF[sel].mean()), "pan": float(np.abs(smooth_x[sel]).mean()),
            "quality": float(Q[sel].mean()), "win_start": best_start, "win_end": min(ue, best_start + win),
            "usable_start": us, "usable_end": ue,
            "subject_x_sal": float(np.median(np.array(sal_x)[sel])),
            "track": [[round(float(t), 2), round(float(x), 3)] for t, x in zip(T[sel], np.array(sal_x)[sel], strict=False)],
        })

    # Pass 2: contact sheet frames per shot
    want: dict[int, list[tuple[int, float]]] = {}
    for sh in shots:
        n = int(max(2, min(job["contact_frames"], math.ceil((sh["end"] - sh["start"]) * 2))))
        a, b = sh["start"] + min(0.1, (sh["end"] - sh["start"]) / 4), sh["end"] - min(0.1, (sh["end"] - sh["start"]) / 4)
        for t in np.linspace(a, b, n):
            want.setdefault(min(n_frames - 1, max(0, int(round(t * pfps)))), []).append((sh["idx"], float(t)))
    grabbed: dict[int, list[tuple[float, Image.Image]]] = {}
    cap = cv2.VideoCapture(str(proxy))
    i = 0
    while want:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            for sidx, t in want.pop(i):
                grabbed.setdefault(sidx, []).append((t, im))
        i += 1
    cap.release()
    for sh in shots:
        fr = sorted(grabbed.get(sh["idx"], []), key=lambda x: x[0])
        if not fr:
            continue
        sheet = contact_sheet([f for _, f in fr], [f"{t:.1f}s" for t, _ in fr], cols=3 if len(fr) > 2 else len(fr))
        sp = cache / "sheets" / h[:2] / f"{h}_{sh['idx']}.jpg"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(sp, quality=88)
        sh["sheet"] = str(sp)
        sh["sheet_n"] = len(fr)
        mid = fr[len(fr) // 2][1]
        sh["phash"] = phash(mid)

    return {
        "metrics": {
            "sharpness": float(np.median(SH)), "brightness": float(BR.mean()),
            "clip_low": float((BR < 0.03).mean()), "clip_high": float((BR > 0.97).mean()),
            "motion": float(ACT.mean()), "shake": float(HF.mean()),
            "phash": shots[0].get("phash"), "proxy_duration": duration, "note": job_log,
        },
        "shots": shots,
    }


# ============================================================================================
# Orchestration
# ============================================================================================
def analyze(cfg: Config, cat: Catalog, *, tag: bool = True, retag: bool = False, only: str | None = None,
            limit: int | None = None, client: LLMClient | None = None) -> AnalyzeReport:
    rep = AnalyzeReport()
    cfg.ensure_dirs()
    assets = cat.assets("(kind IN ('photo','video','live_motion')) AND exclude_reason IS NOT 'missing'")
    done = {r["hash"] for r in cat.query("SELECT hash FROM metrics WHERE version=?", (METRICS_VERSION,))}
    todo = [a for a in assets if a["hash"] not in done and (only is None or a["media"] == only.rstrip("s"))]
    if limit:
        todo = todo[:limit]
    jobs = []
    for a in todo:
        if a["media"] == "photo":
            jobs.append(("photo", a, {"hash": a["hash"], "path": a["path"], "cache_dir": str(cfg.cache_dir)}))
        else:
            it = colormod.input_transform(a, cfg.color, cfg.cache_dir)
            jobs.append(("video", a, {
                "hash": a["hash"], "path": a["path"], "cache_dir": str(cfg.cache_dir), "duration": a["duration"],
                "chain": colormod.transform_chain(it, cfg.color, out_fmt="yuv420p", with_look=False),
                "hw": colormod.hw_args(cfg.color, it),
                "hwdec": ["-hwaccel", cfg.analyze.hwaccel] if cfg.analyze.hwaccel else [],
                "proxy_fps": cfg.analyze.proxy_fps, "proxy_short_side": cfg.analyze.proxy_short_side,
                "flow_fps": cfg.analyze.flow_fps, "shot_threshold": cfg.analyze.shot_threshold,
                "min_shot_s": cfg.analyze.min_shot_s, "window_s": cfg.analyze.window_s,
                "contact_frames": cfg.analyze.contact_frames,
            }))
    if jobs:
        with progress() as prog, ProcessPoolExecutor(max_workers=max(1, cfg.analyze.workers)) as ex:
            t = prog.add_task("analyzing", total=len(jobs))
            futs = {ex.submit(_photo_job if kind == "photo" else _video_job, job): (kind, a)
                    for kind, a, job in jobs}
            for fut in as_completed(futs):
                kind, a = futs[fut]
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001
                    log.error("analysis failed for %s: %s", a["path"], e)
                    rep.errors.append(f"{a['path']}: {e}")
                    prog.advance(t)
                    continue
                if kind == "photo":
                    _store_photo(cat, a["hash"], res)
                    rep.photos += 1
                else:
                    _store_video(cat, a["hash"], res)
                    rep.videos += 1
                    rep.shots += len(res["shots"])
                prog.advance(t)
    group_duplicates(cfg, cat)
    if tag:
        client = client or LLMClient(cfg.llm)
        n, err = tag_assets(cfg, cat, client, retag=retag, only=only, limit=limit)
        rep.tagged, rep.tag_errors = n, err
        group_duplicates(cfg, cat)
    return rep


def _store_photo(cat: Catalog, h: str, m: dict) -> None:
    cat.upsert("metrics", {
        "hash": h, "version": METRICS_VERSION, "sharpness": m["sharpness"], "brightness": m["brightness"],
        "clip_low": m["clip_low"], "clip_high": m["clip_high"], "phash": m["phash"], "motion": 0.0,
        "shake": 0.0, "json": json.dumps({"subject_x_sal": m.get("subject_x_sal")}),
    })


def _store_video(cat: Catalog, h: str, res: dict) -> None:
    m = res["metrics"]
    cat.upsert("metrics", {
        "hash": h, "version": METRICS_VERSION, "sharpness": m["sharpness"], "brightness": m["brightness"],
        "clip_low": m["clip_low"], "clip_high": m["clip_high"], "phash": m["phash"], "motion": m["motion"],
        "shake": m["shake"], "json": json.dumps({k: m[k] for k in ("proxy_duration", "note")}),
    })
    cat.execute("DELETE FROM shots WHERE hash=?", (h,))
    for s in res["shots"]:
        extra = {k: s[k] for k in ("usable_start", "usable_end", "subject_x_sal", "track") if k in s}
        extra["sheet"] = s.get("sheet")
        extra["sheet_n"] = s.get("sheet_n")
        extra["phash"] = s.get("phash")
        cat.upsert("shots", {
            "hash": h, "idx": s["idx"], "start": s["start"], "end": s["end"], "motion": s["motion"],
            "shake": s["shake"], "pan": s["pan"], "quality": s["quality"], "win_start": s["win_start"],
            "win_end": s["win_end"], "json": json.dumps(extra),
        }, key=("hash", "idx"))


# --------------------------------------------------------------------------------------------
# Near-duplicate / burst grouping
# --------------------------------------------------------------------------------------------
def group_duplicates(cfg: Config, cat: Catalog) -> int:
    rows = cat.query(
        "SELECT a.hash, a.time_utc, a.burst_id, a.media, m.sharpness, m.brightness, m.clip_low, m.clip_high, m.phash "
        "FROM assets a JOIN metrics m ON m.hash=a.hash WHERE a.kind IN ('photo','video') "
        "AND a.exclude_reason IS NULL ORDER BY a.time_utc")
    tags = cat.all_latest_tags()
    parent = {r["hash"]: r["hash"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    photos = [r for r in rows if r["media"] == "photo"]
    by_burst: dict[str, str] = {}
    for r in photos:
        if r["burst_id"]:
            if r["burst_id"] in by_burst:
                union(r["hash"], by_burst[r["burst_id"]])
            else:
                by_burst[r["burst_id"]] = r["hash"]
    for i, r in enumerate(photos):
        t0 = _ts(r["time_utc"])
        for r2 in photos[i + 1 : i + 12]:
            if t0 is None or _ts(r2["time_utc"]) is None:
                break
            if _ts(r2["time_utc"]) - t0 > cfg.analyze.burst_gap_s:
                break
            if phash_distance(r["phash"], r2["phash"]) <= cfg.analyze.phash_max_distance:
                union(r["hash"], r2["hash"])
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(find(r["hash"]), []).append(r)
    updates = []
    for gid, members in groups.items():
        def score(r):
            q = quality_score(r["sharpness"], r["brightness"], r["clip_low"], r["clip_high"])
            t = tags.get(r["hash"], {})
            tt = t.get(-1) or (next(iter(t.values())) if t else None)
            return q + (0.08 * tt["aesthetic"]["overall"] if tt else 0)

        ranked = sorted(members, key=lambda r: (-score(r), r["hash"]))
        for rank, r in enumerate(ranked):
            updates.append((gid if len(members) > 1 else None, rank, r["hash"]))
    cat.executemany("UPDATE metrics SET dup_group=?, dup_rank=? WHERE hash=?", updates)
    return sum(1 for m in groups.values() if len(m) > 1)


def _ts(s: str | None) -> float | None:
    return datetime.fromisoformat(s).timestamp() if s else None


# --------------------------------------------------------------------------------------------
# Vision tagging
# --------------------------------------------------------------------------------------------
def _time_of_day(local: str | None) -> str:
    if not local:
        return "unknown time"
    h = datetime.fromisoformat(local).hour
    for upto, name in ((4, "late night"), (7, "early morning"), (11, "morning"), (15, "midday"),
                       (18, "afternoon"), (20, "evening"), (24, "night")):
        if h < upto:
            return name
    return "night"


def tag_context(asset: dict, place_hint: str | None = None) -> str:
    parts = []
    if asset.get("time_local"):
        parts.append(f"captured {asset['time_local'][:16].replace('T', ' ')} local ({_time_of_day(asset['time_local'])})")
    if asset.get("lat") is not None:
        parts.append(f"GPS {asset['lat']:.4f},{asset['lon']:.4f}" + (f" near {place_hint}" if place_hint else ""))
    if asset.get("is_slomo"):
        parts.append(f"slow-motion capture at {asset.get('capture_fps') or 0:.0f} fps")
    return "; ".join(parts) or "no capture metadata"


def tag_assets(cfg: Config, cat: Catalog, client: LLMClient, *, retag: bool = False, only: str | None = None,
               limit: int | None = None) -> tuple[int, int]:
    mc = cfg.llm.tagger
    try:
        from .places import PlaceIndex, ensure_places

        pidx = PlaceIndex.open(cfg) if ensure_places(cfg, cat) else None
    except Exception as e:
        log.info("no place hints for tagging: %s", e)
        pidx = None
    c = cfg.collection
    collection = f"a {c.kind}" + (f' called "{c.title}"' if c.title else "") + (f" ({c.destination})" if c.destination else "")
    system = TAG_SYSTEM.format(collection=collection, rubric=AESTHETIC_RUBRIC)
    items = []
    for a in cat.usable_assets():
        if only and a["media"] != only.rstrip("s"):
            continue
        if a["media"] == "photo" and cfg.analyze.tag_photos:
            if retag or cat.get_tag(a["hash"], -1, mc.model, TAG_PROMPT_VERSION) is None:
                p = proxy_path(cfg.cache_dir, a["hash"])
                if p.exists():
                    items.append({"asset": a, "shot": -1, "image": p})
        elif a["media"] == "video" and cfg.analyze.tag_videos:
            for s in cat.shots(a["hash"]):
                sheet = json.loads(s["json"] or "{}").get("sheet")
                if sheet and Path(sheet).exists() and (
                        retag or cat.get_tag(a["hash"], s["idx"], mc.model, TAG_PROMPT_VERSION) is None):
                    items.append({"asset": a, "shot": s["idx"], "image": Path(sheet), "start": s["start"],
                                  "end": s["end"], "n": json.loads(s["json"] or "{}").get("sheet_n") or "several"})
    if limit:
        items = items[: limit * 4]
    if not items:
        return 0, 0

    async def one(item, http):
        a = item["asset"]
        hint = None
        if pidx is not None and a.get("lat") is not None:
            pl = pidx.lookup(a["lat"], a["lon"])
            hint = pl.short_label() if pl else None
        ctx = tag_context(a, hint)
        if item["shot"] < 0:
            text = PHOTO_USER.format(context=ctx)
        else:
            slomo = f", captured at {a.get('capture_fps') or 0:.0f} fps (slow motion)" if a.get("is_slomo") else ""
            text = VIDEO_USER.format(n=item["n"], start=item["start"], end=item["end"], slomo=slomo, context=ctx)
        msgs = [{"role": "system", "content": system}, user_message(text, [item["image"]], mc.max_image_px)]

        def post(tags: MediaTags) -> MediaTags:
            if item["shot"] < 0:
                tags.best_moment_s = 0.0
                tags.camera_motion = "photo"
            else:
                tags.best_moment_s = float(min(max(tags.best_moment_s, item["start"]), item["end"]))
            if len(tags.defects) > 1 and "none" in tags.defects:
                tags.defects = [d for d in tags.defects if d != "none"]
            return tags

        res = await client.achat(mc, msgs, MediaTags, thinking=False, validate=post, client=http)
        return res.parsed

    ok = err = 0
    with progress() as prog:
        t = prog.add_task(f"tagging ({mc.model})", total=len(items))

        def done(item, out, exc):
            nonlocal ok, err
            if exc is not None or out is None:
                err += 1
                log.warning("tagging failed for %s shot %s: %s", item["asset"]["path"], item["shot"], exc)
            else:
                cat.put_tag(item["asset"]["hash"], item["shot"], mc.model, TAG_PROMPT_VERSION, out.model_dump())
                ok += 1
            prog.advance(t)

        client.map(mc, items, one, on_done=done)
    log.info("tagged %d items (%d failed)", ok, err)
    return ok, err
