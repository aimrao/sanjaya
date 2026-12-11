"""Reel candidates and a deterministic, diversity-aware shortlist."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

from .catalog import Catalog
from .config import Config
from .imaging import phash_distance
from .summary import SEVERE_DEFECTS, AssetSummary, load_summaries, place_dict


@dataclass
class Candidate:
    id: str
    hash: str  # asset rendered (video clip, Live Photo motion clip, or photo)
    group: str  # no two candidates of one group in a reel; groups never repeat across a run
    kind: str  # photo | video
    path: str
    shot: int | None = None
    window: tuple[float, float] = (0.0, 0.0)  # usable source window (videos)
    best: float = 0.0
    fps: float = 0.0
    slomo: bool = False
    width: int = 0
    height: int = 0
    caption: str = ""
    scene: str = "other"
    mood: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    time_of_day: str = "unknown"
    aesthetic: float = 5.0
    hook: float = 5.0
    camera_motion: str = "photo"
    motion: float = 0.0  # measured activity (videos)
    subject_x: float = 0.5
    quality: float = 0.5
    defects: list[str] = field(default_factory=list)
    event_id: str | None = None
    event_name: str = ""
    city: str = ""
    place: str = ""
    time_utc: str = ""
    phash: str | None = None
    score: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.window[1] - self.window[0])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Candidate:
        d = dict(d)
        d["window"] = tuple(d.get("window") or (0.0, 0.0))
        return cls(**d)

    def brief(self) -> dict:
        """Compact description for the director."""
        out = {"id": self.id, "kind": self.kind, "group": self.group[:8], "caption": self.caption,
               "scene": self.scene, "mood": self.mood, "time": self.time_of_day, "aesthetic": round(self.aesthetic, 1),
               "hook": round(self.hook, 1), "place": self.place or self.city, "chapter": self.event_name}
        if self.kind == "video":
            out.update({"window": [round(self.window[0], 2), round(self.window[1], 2)], "best": round(self.best, 2),
                        "fps": round(self.fps), "camera": self.camera_motion, "activity": round(self.motion, 2)})
            if self.slomo:
                out["slow_motion_capture"] = True
        else:
            out["orientation"] = "landscape" if self.width > self.height else "portrait"
        return out


def _base_score(aesthetic: float, hook: float, quality: float, defects: set[str], is_video: bool,
                motion: float) -> float:
    s = 0.55 * aesthetic / 10 + 0.25 * hook / 10 + 0.20 * quality
    if defects & SEVERE_DEFECTS:
        s -= 0.25
    elif defects:
        s -= 0.05 * len(defects)
    if is_video:
        s += min(0.08, motion * 0.4)
    return s


def build_candidates(cfg: Config, cat: Catalog) -> list[Candidate]:
    sums = load_summaries(cat)
    metrics = {r["hash"]: r for r in cat.query("SELECT * FROM metrics")}
    events = {r["id"]: r for r in cat.query("SELECT id, name, day_index, day_name FROM events")}
    companions = {a["hash"]: a for a in cat.assets("kind='live_motion'")}
    out: list[Candidate] = []

    def common(s: AssetSummary, tag: dict | None) -> dict:
        pl = place_dict(s.place)
        ev = events.get(s.event_id or "")
        return {
            "caption": (tag or {}).get("caption", ""), "scene": (tag or {}).get("scene_type", "other"),
            "mood": (tag or {}).get("mood", []), "subjects": (tag or {}).get("subjects", []),
            "time_of_day": (tag or {}).get("time_of_day", "unknown"),
            "aesthetic": float((tag or {}).get("aesthetic", {}).get("overall", 5)),
            "hook": float((tag or {}).get("hook_potential", 5)),
            "camera_motion": (tag or {}).get("camera_motion", "photo"),
            "subject_x": float((tag or {}).get("subject_x", 50)) / 100,
            "defects": [d for d in (tag or {}).get("defects", []) if d != "none"],
            "event_id": s.event_id, "event_name": (ev or {}).get("name") or "",
            "city": pl.get("city") or "", "place": pl.get("landmark") or pl.get("neighborhood") or "",
            "time_utc": s.asset["time_utc"] or "", "width": s.asset["width"] or 0, "height": s.asset["height"] or 0,
        }

    for s in sums:
        a, m = s.asset, metrics.get(s.hash) or {}
        group = m.get("dup_group") or s.hash
        if a["media"] == "photo":
            if m.get("dup_group") and (m.get("dup_rank") or 0) > 0:
                continue
            tag = s.tags.get(-1)
            c = Candidate(id="", hash=s.hash, group=group, kind="photo", path=a["path"], quality=s.quality,
                          phash=m.get("phash"), **common(s, tag))
            if tag is None:
                c.subject_x = float(json.loads(m.get("json") or "{}").get("subject_x_sal") or 0.5)
            c.score = _base_score(c.aesthetic, c.hook, c.quality, set(c.defects), False, 0)
            out.append(c)
            comp = companions.get(a.get("companion_hash") or "")
            if comp:
                for sh in cat.shots(comp["hash"]):
                    ex = json.loads(sh["json"] or "{}")
                    win = (ex.get("usable_start", sh["start"]), ex.get("usable_end", sh["end"]))
                    if win[1] - win[0] < 0.8:
                        continue
                    lc = Candidate(id="", hash=comp["hash"], group=group, kind="video", path=comp["path"], shot=sh["idx"],
                                   window=win, best=sh["win_start"], fps=comp["capture_fps"] or comp["fps"] or 30,
                                   slomo=bool(comp["is_slomo"]), motion=sh["motion"] or 0, quality=sh["quality"] or 0.5,
                                   phash=ex.get("phash"), **{**common(s, tag), "camera_motion": "static",
                                                             "width": comp["width"], "height": comp["height"]})
                    lc.score = _base_score(lc.aesthetic, lc.hook, lc.quality, set(lc.defects), True, lc.motion) - 0.05
                    out.append(lc)
                    break
        else:
            for sh in cat.shots(s.hash):
                ex = json.loads(sh["json"] or "{}")
                win = (ex.get("usable_start", sh["start"]), ex.get("usable_end", sh["end"]))
                if win[1] - win[0] < 0.6:
                    continue
                tag = s.tags.get(sh["idx"])
                c = Candidate(id="", hash=s.hash, group=s.hash, kind="video", path=a["path"], shot=sh["idx"],
                              window=win, best=float((tag or {}).get("best_moment_s") or sh["win_start"]),
                              fps=a["capture_fps"] or a["fps"] or 30, slomo=bool(a["is_slomo"]),
                              motion=sh["motion"] or 0, quality=sh["quality"] or 0.5, phash=ex.get("phash"),
                              **common(s, tag))
                if tag is None:
                    c.subject_x = float(ex.get("subject_x_sal") or 0.5)
                c.best = min(max(c.best, win[0]), win[1])
                c.score = _base_score(c.aesthetic, c.hook, c.quality, set(c.defects), True, c.motion)
                out.append(c)
    out.sort(key=lambda c: (c.time_utc, c.hash, c.shot or 0))
    return out


def relevance(c: Candidate, keywords: list[str], scenes: list[str]) -> float:
    if not keywords and not scenes:
        return 0.5
    text = " ".join([c.caption, c.scene, c.place, c.city, c.event_name, *c.mood, *c.subjects]).lower()
    kw = [k.lower() for k in keywords if k]
    hits = sum(1 for k in kw if k in text)
    r = 0.6 * (1.0 if c.scene in scenes else 0.0) + 0.4 * min(1.0, hits / max(1, min(3, len(kw))))
    return r


def similarity(a: Candidate, b: Candidate) -> float:
    s = 0.0
    if a.event_id and a.event_id == b.event_id:
        s += 0.3
    if a.place and a.place == b.place:
        s += 0.25
    if a.scene == b.scene:
        s += 0.2
    if a.time_of_day == b.time_of_day:
        s += 0.1
    if a.phash and b.phash and phash_distance(a.phash, b.phash) <= 12:
        s += 0.5
    return s


def shortlist(cands: list[Candidate], n_slots: int, *, factor: float = 2.5, keywords: list[str] = (),
              scenes: list[str] = (), used_groups: set[str] = frozenset(), min_quality: float = 4.5,
              motion_slots: int = 0, lam: float = 0.35) -> list[Candidate]:
    """Deterministic maximal-marginal-relevance selection with diversity across chapters/places/times."""
    need = max(n_slots + 2, math.ceil(n_slots * factor))
    pool = [c for c in cands if c.group not in used_groups]
    good = [c for c in pool if c.aesthetic >= min_quality and not (set(c.defects) & SEVERE_DEFECTS)]
    if len(good) >= n_slots + 2:
        pool = good
    rel = {id(c): c.score * (0.55 + 0.45 * relevance(c, list(keywords), list(scenes))) for c in pool}
    chosen: list[Candidate] = []
    groups: set[str] = set()
    videos_wanted = motion_slots
    while pool and len(chosen) < need:
        def mmr(c: Candidate, videos_wanted=videos_wanted) -> tuple:
            div = max((similarity(c, s) for s in chosen), default=0.0)
            bonus = 0.08 if (c.kind == "video" and videos_wanted > 0) else 0.0
            return (rel[id(c)] + bonus - lam * div, c.hash, c.shot or 0)

        best = max(pool, key=mmr)
        chosen.append(best)
        groups.add(best.group)
        if best.kind == "video":
            videos_wanted -= 1
        pool = [c for c in pool if c.group not in groups]
    for i, c in enumerate(chosen):
        c.id = f"c{i + 1:02d}"
    return chosen
