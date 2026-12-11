"""Structured-output schemas for every LLM call (grammar constrained + pydantic validated)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

Short = Annotated[str, StringConstraints(max_length=40)]
Word = Annotated[str, StringConstraints(max_length=32)]

SceneType = Literal[
    "landmark", "religious_site", "architecture", "street", "market", "shopping", "food", "drinks",
    "nightlife", "skyline", "interior", "transport", "nature", "mountain", "forest", "garden_park",
    "water_coast", "beach", "snow", "seasonal_flora", "wildlife_animals", "people_portrait", "group",
    "crowd", "ceremony", "performance_stage", "party_dancing", "sports_action", "art_museum", "festival",
    "detail_closeup", "other",
]
TimeOfDay = Literal["dawn", "morning", "midday", "afternoon", "golden_hour", "blue_hour", "night", "unknown"]
CameraMotion = Literal["static", "pan", "tilt", "tracking", "walking", "handheld_shaky", "zoom", "vehicle", "photo"]
Defect = Literal[
    "blur", "motion_blur", "out_of_focus", "overexposed", "underexposed", "tilted_horizon", "obstruction",
    "finger_or_flare", "heavy_noise", "accidental_shot", "none",
]


class Aesthetic(BaseModel):
    composition: int = Field(ge=1, le=10)
    light: int = Field(ge=1, le=10)
    subject: int = Field(ge=1, le=10)
    technical: int = Field(ge=1, le=10)
    overall: int = Field(ge=1, le=10)


class MediaTags(BaseModel):
    caption: str = Field(max_length=240)
    subjects: list[Short] = Field(max_length=8)
    scene_type: SceneType
    place_guess: str = Field(max_length=80)
    time_of_day: TimeOfDay
    mood: list[Word] = Field(max_length=5)
    aesthetic: Aesthetic
    hook_potential: int = Field(ge=1, le=10)
    camera_motion: CameraMotion
    subject_x: int = Field(ge=0, le=100, description="horizontal centre of the main subject, % from left")
    defects: list[Defect] = Field(max_length=4)
    best_moment_s: float = Field(description="video only: best in-point in seconds as printed on the sheet")


class EventTitle(BaseModel):
    id: str = Field(max_length=40)
    title: str = Field(max_length=60)


class DayNames(BaseModel):
    day_title: str = Field(max_length=60)
    events: list[EventTitle] = Field(max_length=40)


class ReelConcept(BaseModel):
    title: str = Field(max_length=60)
    theme: str = Field(max_length=200)
    keywords: list[Word] = Field(max_length=12)
    scene_types: list[SceneType] = Field(max_length=6)
    mood: list[Word] = Field(max_length=5)
    energy: Literal["chill", "medium", "high"]
    hook_text: str = Field(max_length=42)
    music_vibe: str = Field(max_length=120)
    song_ideas: list[Annotated[str, StringConstraints(max_length=80)]] = Field(max_length=5)
    label_places: bool = Field(description="show place labels (useful for trips, rarely for single-venue events)")


class ConceptList(BaseModel):
    concepts: list[ReelConcept] = Field(max_length=8)


Motion = Literal["none", "zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down"]
Transition = Literal["cut", "whip", "zoom", "flash", "crossfade"]


class EDLSlot(BaseModel):
    slot: int = Field(ge=0, le=200)
    clip: str = Field(max_length=12)
    in_s: float
    speed: float
    motion: Motion
    transition_in: Transition
    label: str = Field(max_length=40)


class EDLPlan(BaseModel):
    title: str = Field(max_length=60)
    hook_text: str = Field(max_length=42)
    hero_slot: int = Field(ge=0, le=200)
    slots: list[EDLSlot] = Field(max_length=120)
    rationale: str = Field(max_length=800)


class CritiqueScore(BaseModel):
    score: int = Field(ge=1, le=10)
    notes: str = Field(max_length=300)


class CritiqueIssue(BaseModel):
    slot: int = Field(ge=-1, le=200)
    problem: str = Field(max_length=200)
    severity: Literal["low", "medium", "high"]


class SwapSuggestion(BaseModel):
    slot: int = Field(ge=0, le=200)
    replace_with: str = Field(max_length=12, description="candidate id, or empty to let the planner choose")
    reason: str = Field(max_length=200)


class Critique(BaseModel):
    hook: CritiqueScore
    pacing: CritiqueScore
    repetition: CritiqueScore
    color_consistency: CritiqueScore
    bad_frames: CritiqueScore
    text_legibility: CritiqueScore
    overall: int = Field(ge=1, le=10)
    issues: list[CritiqueIssue] = Field(max_length=12)
    swaps: list[SwapSuggestion] = Field(max_length=8)
    verdict: Literal["ship", "revise"]


class InstagramCaption(BaseModel):
    caption: str = Field(max_length=2000)
    hashtags: list[Annotated[str, StringConstraints(max_length=40)]] = Field(min_length=5, max_length=20)
    location_tag: str = Field(max_length=80)
    alt_text: str = Field(max_length=500)


class SmokeTest(BaseModel):
    shape: Literal["circle", "square", "triangle", "star", "other"]
    color: Literal["red", "green", "blue", "yellow", "black", "white", "other"]
