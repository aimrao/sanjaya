"""Collection-level context for prompts: configured by the user + inferred from the catalog."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime

from .catalog import Catalog
from .config import Config

LANGUAGE_NAMES = {
    "en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese (Simplified)", "zh-Hans": "Chinese (Simplified)",
    "zh-Hant": "Chinese (Traditional)", "zh-TW": "Chinese (Traditional)", "hi": "Hindi", "bn": "Bengali",
    "ta": "Tamil", "te": "Telugu", "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "ur": "Urdu", "ar": "Arabic",
    "he": "Hebrew", "fa": "Persian", "tr": "Turkish", "ru": "Russian", "uk": "Ukrainian", "pl": "Polish",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese", "it": "Italian", "nl": "Dutch",
    "sv": "Swedish", "no": "Norwegian", "da": "Danish", "fi": "Finnish", "el": "Greek", "th": "Thai",
    "vi": "Vietnamese", "id": "Indonesian", "ms": "Malay", "tl": "Filipino",
}


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code) or LANGUAGE_NAMES.get(code.split("-")[0]) or code


@dataclass
class CollectionContext:
    kind: str
    title: str
    language: str
    tone: str
    people: list[str] = field(default_factory=list)
    notes: str = ""
    hashtags: list[str] = field(default_factory=list)
    destination: str = ""
    countries: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    landmarks: list[str] = field(default_factory=list)
    start: str | None = None
    end: str | None = None
    days: int = 0
    geotagged_fraction: float = 0.0

    @property
    def language_name(self) -> str:
        return language_name(self.language)

    @property
    def is_multi_location(self) -> bool:
        return len(self.cities) > 1 or len(self.countries) > 1

    def text(self) -> str:
        lines = [f"Collection kind: {self.kind}" + (f' - "{self.title}"' if self.title else "")]
        if self.destination:
            lines.append(f"Destination: {self.destination}")
        if self.start:
            span = f"{self.start} to {self.end}" if self.end and self.end != self.start else self.start
            lines.append(f"Dates: {span} ({self.days} day{'s' if self.days != 1 else ''})")
        if self.people:
            lines.append(f"People: {', '.join(self.people)}")
        if self.landmarks:
            lines.append(f"Notable places in the media: {', '.join(self.landmarks[:10])}")
        if self.geotagged_fraction < 0.2:
            lines.append("Location data: little or none (rely on what is visible)")
        if self.tone:
            lines.append(f"Tone: {self.tone}")
        if self.notes:
            lines.append(f"Notes from the owner: {self.notes}")
        lines.append(f"Language for any text shown to the audience: {self.language_name}")
        return "\n".join(lines)


def build_context(cfg: Config, cat: Catalog) -> CollectionContext:
    c = cfg.collection
    rows = cat.query("SELECT a.time_local, a.lat, p.city, p.country, p.landmark FROM assets a "
                     "LEFT JOIN places p ON p.hash=a.hash WHERE a.kind IN ('photo','video') AND a.exclude_reason IS NULL")
    times = sorted(r["time_local"] for r in rows if r["time_local"])
    countries = [k for k, _ in Counter(r["country"] for r in rows if r["country"]).most_common()]
    cities = [k for k, _ in Counter(r["city"] for r in rows if r["city"]).most_common(8)]
    landmarks = [k for k, _ in Counter(r["landmark"] for r in rows if r["landmark"]).most_common(12)]
    dest = c.destination
    if not dest and cities:
        dest = ", ".join(cities[:5]) + (f" ({', '.join(countries[:3])})" if countries else "")
    elif not dest and countries:
        dest = ", ".join(countries[:3])
    start = times[0][:10] if times else None
    end = times[-1][:10] if times else None
    days = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).days + 1 if start and end else 0
    return CollectionContext(
        kind=c.kind, title=c.title, language=c.language, tone=c.tone or default_tone(c.kind), people=c.people,
        notes=c.notes, hashtags=c.hashtags, destination=dest, countries=countries, cities=cities,
        landmarks=landmarks, start=start, end=end, days=days,
        geotagged_fraction=(sum(1 for r in rows if r["lat"] is not None) / len(rows)) if rows else 0.0,
    )


def default_tone(kind: str) -> str:
    return {"trip": "warm, personal and curious", "event": "joyful, heartfelt and celebratory"}.get(
        kind, "warm and personal")
