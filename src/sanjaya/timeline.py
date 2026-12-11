"""Resolved timeline of a planned reel: the contract between planning, rendering and exports.

All times on the reel timeline are frame-exact (``fps`` CFR). Source times refer to the ORIGINAL
media (seconds from the first frame of the file), so exports can re-grade from HDR/Log originals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class TimelineColor(BaseModel):
    kind: Literal["sdr", "hlg", "pq", "apple_log", "apple_log2"] = "sdr"
    lut: str | None = None  # input LUT used for Log footage (absolute path), if any


class TimelineClip(BaseModel):
    slot: int
    start_frame: int  # first frame on the reel timeline
    frames: int  # nominal duration in frames (cut to cut)
    kind: Literal["video", "photo"]
    source: str  # absolute path of the ORIGINAL file
    asset_hash: str
    source_in_s: float = 0.0  # video in-point (seconds from first frame of the source)
    source_out_s: float = 0.0  # = source_in_s + frames / fps * speed
    speed: float = 1.0  # 0.5 = half speed (slow motion)
    source_fps: float | None = None
    source_duration_s: float | None = None
    source_width: int | None = None
    source_height: int | None = None
    timecode: str | None = None  # start timecode of the source (e.g. "10:23:44:12"), if any
    color: TimelineColor = TimelineColor()
    motion: str = "none"  # photo motion: zoom_in/zoom_out/pan_*
    crop_x: list[list[float]] = Field(default_factory=list)  # [[t_rel_s, x_center 0..1], ...] for 9:16 reframe
    transition_in: Literal["cut", "whip", "zoom", "flash", "crossfade"] = "cut"
    transition_frames: int = 0
    label: str = ""
    hook_text: str = ""
    caption: str = ""


class TimelineBeat(BaseModel):
    t: float  # seconds on the reel timeline (t=0 is the first video frame)
    frame: int
    downbeat: bool = False


class TimelineSection(BaseModel):
    name: str  # intro | build | drop | outro
    start_s: float
    end_s: float


class TimelineMusic(BaseModel):
    path: str  # absolute path of the music file
    title: str = ""
    start_s: float  # offset into the music file that plays at reel t=0
    duration_s: float
    bpm: float | None = None
    first_downbeat_s: float | None = None  # in the music file


class Timeline(BaseModel):
    title: str = ""
    fps: int = 30
    width: int = 1080
    height: int = 1920
    total_frames: int
    music: TimelineMusic | None = None
    beats: list[TimelineBeat] = Field(default_factory=list)
    sections: list[TimelineSection] = Field(default_factory=list)
    clips: list[TimelineClip] = Field(default_factory=list)
    hook_text: str = ""
    max_cut_error_s: float = 0.0

    @property
    def duration_s(self) -> float:
        return self.total_frames / self.fps

    def save(self, path: Path) -> None:
        from .util import atomic_write_text

        atomic_write_text(Path(path), self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> Timeline:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
