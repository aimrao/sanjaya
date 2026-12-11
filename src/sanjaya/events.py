"""Trip -> day -> event segmentation and Director-generated names."""

from __future__ import annotations

import itertools
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np

from .catalog import Catalog
from .config import Config
from .ingest import _haversine_km
from .llm import LLMClient, LLMError
from .prompts import NAME_PROMPT_VERSION, NAME_SYSTEM
from .schemas import DayNames
from .summary import AssetSummary, load_summaries
from .util import log, stable_hash


@dataclass
class Event:
    id: str
    trip: int
    day: date
    day_index: int
    idx: int
    members: list[AssetSummary] = field(default_factory=list)
    name: str = ""
    day_name: str = ""

    @property
    def start(self) -> datetime:
        return datetime.fromisoformat(self.members[0].asset["time_utc"])

    @property
    def end(self) -> datetime:
        return datetime.fromisoformat(self.members[-1].asset["time_utc"])

    @property
    def start_local(self) -> datetime:
        return datetime.fromisoformat(self.members[0].asset["time_local"])

    def _common(self, key: str) -> str | None:
        vals = [m.place.get(key) for m in self.members if m.place and m.place.get(key)]
        return Counter(vals).most_common(1)[0][0] if vals else None

    @property
    def city(self) -> str | None:
        return self._common("city")

    @property
    def place(self) -> str | None:
        return self._common("landmark") or self._common("neighborhood")

    @property
    def centroid(self) -> tuple[float | None, float | None]:
        pts = [(m.asset["lat"], m.asset["lon"]) for m in self.members if m.asset["lat"] is not None]
        if not pts:
            return None, None
        return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)

    @property
    def time_of_day(self) -> str:
        tods = [m.best_tag["time_of_day"] for m in self.members if m.best_tag]
        if tods:
            return Counter(tods).most_common(1)[0][0]
        h = self.start_local.hour
        return "dawn" if 4 <= h < 7 else "morning" if h < 11 else "midday" if h < 15 else \
            "afternoon" if h < 18 else "evening" if h < 20 else "night"


def day_chapters_enabled(cfg: Config, items: list[AssetSummary]) -> bool:
    mode = cfg.organize.day_chapters
    if mode != "auto":
        return mode == "on"
    if cfg.collection.kind != "trip" or not items:
        return False
    first = datetime.fromisoformat(items[0].asset["time_local"]).date()
    last = datetime.fromisoformat(items[-1].asset["time_local"]).date()
    return (last - first).days >= 1


def _content_tokens(s: AssetSummary) -> Counter:
    c: Counter = Counter()
    for t in s.tags.values():
        c[f"scene:{t['scene_type']}"] += 3
        for x in t.get("subjects", []):
            for w in x.lower().split():
                c[w] += 1
        for m in t.get("mood", []):
            c[f"mood:{m}"] += 1
    return c


def _phash_bits(s: AssetSummary) -> np.ndarray | None:
    ph = (s.metrics or {}).get("phash")
    if not ph:
        return None
    return np.array([int(b) for b in bin(int(ph, 16))[2:].zfill(64)], dtype=float)


def content_change(before: list[AssetSummary], after: list[AssetSummary]) -> float | None:
    """0 (same) .. 1 (different) between two windows; tags preferred, else perceptual hashes."""
    if not before or not after:
        return None
    a, b = Counter(), Counter()
    for s in before:
        a.update(_content_tokens(s))
    for s in after:
        b.update(_content_tokens(s))
    if a and b:
        keys = set(a) | set(b)
        va = np.array([a[k] for k in keys], dtype=float)
        vb = np.array([b[k] for k in keys], dtype=float)
        return float(1 - va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))
    pa = [x for x in (_phash_bits(s) for s in before) if x is not None]
    pb = [x for x in (_phash_bits(s) for s in after) if x is not None]
    if pa and pb:
        return float(np.abs(np.mean(pa, axis=0) - np.mean(pb, axis=0)).mean() * 2)
    return None


def _soft_splits(seg: list[AssetSummary], gaps: list[float | None], soft_gap: float, threshold: float,
                 k: int = 4, min_sep: int = 2) -> set[int]:
    """Indices (into seg) where a new chapter starts because content changes after a short gap."""
    scored = []
    for i in range(1, len(seg)):
        if gaps[i] is None or gaps[i] <= soft_gap:
            continue
        ch = content_change(seg[max(0, i - k):i], seg[i:i + k])
        if ch is not None and ch >= threshold:
            scored.append((ch, i))
    chosen: set[int] = set()
    for _ch, i in sorted(scored, reverse=True):
        if all(abs(i - j) >= min_sep for j in chosen):
            chosen.add(i)
    return chosen


def segment(cfg: Config, cat: Catalog) -> list[Event]:
    """Trip -> (optional day) -> event segmentation.

    Hard boundaries: long time gaps, new days (when day chapters are on) and spatial jumps (when GPS
    helps). Inside each segment, shorter gaps split where visual/caption content changes - this is
    what separates the moments of single-venue or no-GPS events."""
    oc = cfg.organize
    items = [s for s in load_summaries(cat) if s.asset["time_utc"] and s.asset["time_local"]]
    items.sort(key=lambda s: (s.asset["time_utc"], s.asset["path"]))
    chapters = day_chapters_enabled(cfg, items)
    times = [datetime.fromisoformat(s.asset["time_utc"]) for s in items]
    gaps: list[float | None] = [None] + [(times[i] - times[i - 1]).total_seconds() / 60 for i in range(1, len(items))]
    dkeys = [(datetime.fromisoformat(s.asset["time_local"]) - timedelta(hours=oc.day_start_hour)).date() for s in items]

    hard: list[tuple[int, str]] = []  # (start index, reason)
    last_geo: tuple[float, float] | None = None
    for i, s in enumerate(items):
        reason = None
        if i == 0 or gaps[i] > oc.trip_gap_h * 60:
            reason, last_geo = "trip", None
        elif chapters and dkeys[i] != dkeys[i - 1]:
            reason = "day"
        elif gaps[i] > oc.event_gap_min:
            reason = "gap"
        elif s.asset["lat"] is not None and last_geo is not None:
            dist = _haversine_km(last_geo[0], last_geo[1], s.asset["lat"], s.asset["lon"])
            if dist > oc.event_jump_km and gaps[i] > oc.event_jump_min_gap_min:
                reason = "jump"
        if reason:
            hard.append((i, reason))
        if s.asset["lat"] is not None:
            last_geo = (s.asset["lat"], s.asset["lon"])

    starts: dict[int, str] = dict(hard)
    bounds = [i for i, _ in hard] + [len(items)]
    for a, b in itertools.pairwise(bounds):
        for j in _soft_splits(items[a:b], gaps[a:b], oc.event_soft_gap_min, oc.event_content_change):
            starts.setdefault(a + j, "content")

    events: list[Event] = []
    trip, trip_start, cur = 0, None, None
    for i, s in enumerate(items):
        reason = starts.get(i)
        if reason == "trip":
            trip += 1
            trip_start = dkeys[i]
        if reason:
            new_day = reason in ("trip", "day")
            idx = 1 if new_day else cur.idx + 1
            day_index = (dkeys[i] - trip_start).days + 1 if chapters else 0
            prefix = dkeys[i].isoformat() if chapters else f"t{trip}"
            cur = Event(id=f"{prefix}-{idx:02d}", trip=trip, day=dkeys[i], day_index=day_index, idx=idx)
            events.append(cur)
        cur.members.append(s)
    for e in events:
        e.name = fallback_event_name(e)
    for _, evs in _by_day(events).items():
        dn = fallback_day_name(evs) if chapters else ""
        for e in evs:
            e.day_name = dn
    return events


def _by_day(events: list[Event]) -> dict[tuple[int, date | int], list[Event]]:
    """Group events by day chapter (or by trip when chapters are off)."""
    out: dict[tuple[int, date | int], list[Event]] = {}
    for e in events:
        out.setdefault((e.trip, e.day if e.day_index else 0), []).append(e)
    return out


TOD_PHRASE = {"dawn": "at dawn", "golden_hour": "at golden hour", "blue_hour": "at blue hour", "night": "at night",
              "evening": "in the evening", "morning": "in the morning", "afternoon": "in the afternoon"}


def fallback_event_name(e: Event) -> str:
    base = e.place or e.city
    if not base:
        themes = Counter(m.theme for m in e.members if m.tags)
        base = themes.most_common(1)[0][0] if themes else "Moments"
    tod = TOD_PHRASE.get(e.time_of_day, "")
    return f"{base} {tod}".strip()


def fallback_day_name(evs: list[Event]) -> str:
    cities = Counter(c for e in evs for c in [e.city] if c)
    best = max(evs, key=lambda e: (sum(m.aesthetic for m in e.members), len(e.members)))
    if cities:
        return f"{cities.most_common(1)[0][0]} / {best.name}"
    return best.name


def day_label(e: Event) -> str:
    return f"Day {e.day_index:02d} · {e.day_name}" if e.day_index else (e.name or "")


def name_with_director(cfg: Config, cat: Catalog, events: list[Event], client: LLMClient) -> int:
    from .context import build_context

    mc = cfg.llm.director
    ctx = build_context(cfg, cat)
    system = NAME_SYSTEM.format(context=ctx.text(), language_name=ctx.language_name)
    named = 0
    for (_, _day), evs in _by_day(events).items():
        payload = []
        for e in evs:
            ranked = sorted(e.members, key=lambda m: -m.aesthetic)[:5]
            payload.append({
                "id": e.id, "start": e.start_local.strftime("%H:%M"),
                "end": datetime.fromisoformat(e.members[-1].asset["time_local"]).strftime("%H:%M"),
                "photos": sum(1 for m in e.members if m.asset["media"] == "photo"),
                "videos": sum(1 for m in e.members if m.asset["media"] == "video"),
                "place": e.place, "city": e.city, "time_of_day": e.time_of_day,
                "captions": [m.caption for m in ranked if m.caption],
                "subjects": sorted({s for m in ranked for t in m.tags.values() for s in t["subjects"]})[:10],
            })
        head = (f"Day {evs[0].day_index} ({evs[0].day.isoformat()})." if evs[0].day_index
                else "The whole collection (no day chapters).")
        text = (f"{head} Chapters in order:\n<events>{json.dumps(payload, ensure_ascii=False)}</events>\n"
                "Name the day and every chapter.")
        key = stable_hash([NAME_PROMPT_VERSION, mc.model, system, text])
        cached = cat.cache_get(key)
        if cached is None:
            try:
                res = client.chat(mc, [{"role": "system", "content": system}, {"role": "user", "content": text}],
                                  DayNames, thinking=False, max_tokens=1500)
            except LLMError as e:
                log.warning("director naming failed for %s: %s (keeping fallback names)", evs[0].day, e)
                continue
            cached = res.parsed.model_dump()
            cat.cache_put(key, mc.model, cached)
        names = {x["id"]: x["title"].strip() for x in cached["events"]}
        for e in evs:
            if names.get(e.id):
                e.name = names[e.id]
                named += 1
            if cached.get("day_title"):
                e.day_name = cached["day_title"].strip()
    return named


def store_events(cat: Catalog, events: list[Event]) -> None:
    cat.execute("DELETE FROM events")
    cat.execute("DELETE FROM asset_events")
    for e in events:
        lat, lon = e.centroid
        cat.upsert("events", {
            "id": e.id, "trip": e.trip, "day": e.day.isoformat(), "day_index": e.day_index, "idx": e.idx,
            "start_utc": e.start.isoformat(), "end_utc": e.end.isoformat(), "lat": lat, "lon": lon,
            "place": e.place, "city": e.city, "name": e.name, "day_name": e.day_name,
            "json": json.dumps({"members": [m.hash for m in e.members], "time_of_day": e.time_of_day}),
        }, key="id")
        cat.executemany("INSERT OR REPLACE INTO asset_events VALUES (?, ?)", [(m.hash, e.id) for m in e.members])
        for m in e.members:
            m.event_id = e.id
