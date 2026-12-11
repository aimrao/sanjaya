"""Asset-level summaries combining catalog metadata, metrics, places and (per-shot) tags."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from .catalog import Catalog
from .imaging import quality_score

THEME_LABELS = {
    "landmark": "Landmarks", "religious_site": "Sacred Places", "architecture": "Architecture",
    "street": "Streets", "market": "Markets & Shopping", "shopping": "Markets & Shopping", "food": "Food & Drinks",
    "drinks": "Food & Drinks", "nightlife": "Night", "skyline": "Views & Skylines", "interior": "Interiors",
    "transport": "On the Move", "nature": "Nature", "mountain": "Nature", "forest": "Nature",
    "garden_park": "Gardens & Parks", "water_coast": "Water", "beach": "Water", "snow": "Seasons",
    "seasonal_flora": "Seasons", "wildlife_animals": "Animals", "people_portrait": "People", "group": "People",
    "crowd": "Crowds", "ceremony": "Ceremony", "performance_stage": "On Stage", "party_dancing": "Party",
    "sports_action": "Action", "art_museum": "Art & Museums", "festival": "Festivals", "detail_closeup": "Details",
    "other": "Misc",
}
SEVERE_DEFECTS = {"blur", "motion_blur", "out_of_focus", "accidental_shot", "obstruction"}


@dataclass
class AssetSummary:
    asset: dict
    metrics: dict | None
    place: dict | None
    tags: dict[int, dict] = field(default_factory=dict)
    event_id: str | None = None

    @property
    def hash(self) -> str:
        return self.asset["hash"]

    @property
    def best_tag(self) -> dict | None:
        if not self.tags:
            return None
        return max(self.tags.values(), key=lambda t: (t["aesthetic"]["overall"], t["hook_potential"]))

    @property
    def scene_type(self) -> str:
        if not self.tags:
            return "other"
        c = Counter(t["scene_type"] for t in self.tags.values())
        return c.most_common(1)[0][0]

    @property
    def theme(self) -> str:
        return THEME_LABELS.get(self.scene_type, "Misc")

    @property
    def aesthetic(self) -> float:
        bt = self.best_tag
        return float(bt["aesthetic"]["overall"]) if bt else 0.0

    @property
    def defects(self) -> set[str]:
        bt = self.best_tag
        return {d for d in (bt["defects"] if bt else []) if d != "none"}

    @property
    def quality(self) -> float:
        m = self.metrics or {}
        return quality_score(m.get("sharpness"), m.get("brightness"), m.get("clip_low"), m.get("clip_high"))

    @property
    def rating(self) -> int:
        if not self.tags:
            return 0
        a = self.aesthetic
        r = 5 if a >= 9 else 4 if a >= 7 else 3 if a >= 5 else 2 if a >= 3 else 1
        if self.defects & SEVERE_DEFECTS:
            r = min(r, 2)
        return r

    @property
    def caption(self) -> str | None:
        bt = self.best_tag
        return bt["caption"] if bt else None

    def keywords(self) -> list[str]:
        kw: list[str] = []
        for t in self.tags.values():
            kw += t.get("subjects", []) + t.get("mood", [])
        if self.tags:
            kw.append(self.theme)
            kw.append(self.best_tag["time_of_day"].replace("_", " "))
        if self.place:
            pd = place_dict(self.place)
            kw += [x for x in (pd.get("landmark"), pd.get("landmark_local"), pd.get("neighborhood"), pd.get("city"),
                               pd.get("prefecture"), pd.get("country")) if x]
        if self.asset.get("is_slomo"):
            kw.append("slow motion")
        seen, out = set(), []
        for k in kw:
            k2 = k.strip()
            if k2 and k2.lower() not in seen:
                seen.add(k2.lower())
                out.append(k2)
        return out


def load_summaries(cat: Catalog, include_live_motion: bool = False) -> list[AssetSummary]:
    where = "kind IN ('photo','video') AND exclude_reason IS NULL"
    assets = cat.assets(where)
    metrics = {r["hash"]: r for r in cat.query("SELECT * FROM metrics")}
    places = {r["hash"]: r for r in cat.query("SELECT * FROM places")}
    tags = cat.all_latest_tags()
    events = {r["hash"]: r["event_id"] for r in cat.query("SELECT * FROM asset_events")}
    out = []
    for a in assets:
        out.append(AssetSummary(asset=a, metrics=metrics.get(a["hash"]), place=places.get(a["hash"]),
                                tags=tags.get(a["hash"], {}), event_id=events.get(a["hash"])))
    return out


def place_dict(row: dict | None) -> dict:
    if not row:
        return {}
    d = json.loads(row.get("json") or "{}")
    return d or {k: row.get(k) for k in ("landmark", "neighborhood", "city", "prefecture", "country", "country_code")}
