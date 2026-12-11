"""Configuration loaded from ``sakuga.toml`` with sane defaults for the user's Fedora build."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

LinkMode = Literal["hardlink", "reflink", "symlink", "copy"]


def _expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


class ModelCfg(BaseModel):
    model: str
    concurrency: int = 1
    temperature: float = 0.2
    max_tokens: int = 2048
    thinking: bool = False
    max_image_px: int = 1024


class LLMCfg(BaseModel):
    base_url: str = "http://127.0.0.1:8081/v1"
    api_key: str = "local-ai"
    timeout_s: float = 600.0
    connect_timeout_s: float = 10.0
    max_retries: int = 3
    tagger: ModelCfg = ModelCfg(model="Qwen3.5-9B-UD-Q4_K_XL", concurrency=4, temperature=0.2, max_tokens=1200)
    director: ModelCfg = ModelCfg(
        model="Qwen3.6-35B-A3B-Q4_K_M", concurrency=1, temperature=0.6, max_tokens=12000, thinking=True,
        max_image_px=1536,
    )
    # Free VRAM before Vulkan-heavy rendering (libplacebo / VAAPI) by unloading router models.
    unload_before_render: bool = True
    # Send candidate thumbnail sheets to the director when planning (it is vision-capable).
    director_vision: bool = True

    @property
    def server_root(self) -> str:
        """Router root (``/models`` endpoints live outside ``/v1``)."""
        url = self.base_url.rstrip("/")
        return url[: -len("/v1")] if url.endswith("/v1") else url


class IngestCfg(BaseModel):
    workers: int = 8
    exiftool_batch: int = 64
    default_timezone: str = "Asia/Tokyo"
    gps_interpolate_window_min: float = 30.0
    gps_interpolate_max_speed_kmh: float = 320.0
    live_photo_max_gap_s: float = 4.0
    exclude_globs: list[str] = Field(default_factory=lambda: ["*.AAE", "*.aae", ".*", "*.xmp", "*.XMP", "*.json"])


class AnalyzeCfg(BaseModel):
    workers: int = 8
    hwaccel: str | None = None  # e.g. "vaapi" on Fedora for faster proxy decoding
    proxy_short_side: int = 480
    proxy_fps: float = 10.0
    flow_fps: float = 4.0
    contact_frames: int = 6
    shot_threshold: float = 27.0
    min_shot_s: float = 0.8
    window_s: float = 3.0
    burst_gap_s: float = 8.0
    phash_max_distance: int = 10
    tag_videos: bool = True
    tag_photos: bool = True


class PlacesCfg(BaseModel):
    geonames_country_url: str = "https://download.geonames.org/export/dump/JP.zip"
    geonames_altnames_url: str = "https://download.geonames.org/export/dump/alternatenames/JP.zip"
    country_name: str = "Japan"
    country_code: str = "JP"
    landmark_radius_m: dict[str, float] = Field(
        default_factory=lambda: {
            "SHRN": 350, "TMPL": 350, "CSTL": 600, "PRK": 900, "GDN": 500, "MUS": 250, "MNMT": 250,
            "TOWR": 300, "PGDA": 250, "PAL": 600, "HSTS": 400, "BDG": 200, "STNR": 250, "MKT": 250,
            "OBPT": 400, "AMUS": 700, "ZOO": 600, "MT": 1200, "VLC": 2500, "LK": 1500, "WTRF": 600,
            "ONSN": 600, "SPA": 400, "ISL": 3000, "BCH": 600, "RUIN": 300, "SQR": 200, "STDM": 400,
            "ATTR": 300, "VIEW": 300, "WRSHP": 300, "OSMPARK": 600,
        }
    )
    neighborhood_radius_m: float = 2500
    city_radius_m: float = 30000
    city_min_population: int = 50000


class OrganizeCfg(BaseModel):
    library: Path = Path("~/Pictures/sakuga-library")
    link_mode: LinkMode = "hardlink"
    views: list[str] = Field(default_factory=lambda: ["by-day", "by-place", "by-theme", "best"])
    xmp_naming: Literal["ext", "base"] = "ext"
    trip_gap_h: float = 72.0
    day_start_hour: int = 4
    event_gap_min: float = 75.0
    event_jump_km: float = 3.0
    event_jump_min_gap_min: float = 8.0
    best_min_aesthetic: float = 7.0
    name_with_director: bool = True

    @field_validator("library", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v)


class ColorOverride(BaseModel):
    """Per camera / folder input transform override (first match wins)."""

    path_glob: str | None = None
    camera: str | None = None  # substring of "Make Model" or Software (e.g. "Blackmagic")
    input: Literal["auto", "sdr", "hlg", "pq", "apple_log", "apple_log2"] = "auto"
    lut: Path | None = None

    @field_validator("lut", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v) if v else None


class ColorCfg(BaseModel):
    tonemap: Literal["auto", "libplacebo", "zscale", "fallback"] = "auto"
    tonemap_curve: str = "bt.2390"
    vulkan_device: str | None = None  # e.g. "0" -> -init_hw_device vulkan=vk:0
    apple_log_lut: Path | None = None
    apple_log2_lut: Path | None = None
    look_lut: Path | None = None
    overrides: list[ColorOverride] = Field(default_factory=list)

    @field_validator("apple_log_lut", "apple_log2_lut", "look_lut", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v) if v else None


class SafeZone(BaseModel):
    top: float = 0.14
    bottom: float = 0.35
    side: float = 0.06


class ReelCfg(BaseModel):
    width: int = 1080
    height: int = 1920
    fps: int = 30
    duration_s: float = 20.0
    count: int = 3
    cut_offset_ms: float = 0.0
    encoder: Literal["libx264", "vaapi"] = "libx264"
    vaapi_codec: Literal["h264", "hevc"] = "h264"
    vaapi_device: str = "/dev/dri/renderD128"
    crf: int = 17
    preset: str = "slow"
    audio_bitrate: str = "256k"
    loudness_lufs: float = -14.0
    true_peak_db: float = -1.0
    fade_in_s: float = 0.03
    fade_out_s: float = 1.2
    ig_start_quantum_s: float = 1.0
    font_path: Path | None = None
    font_index: int = 0
    place_labels: bool = True
    render_workers: int = 4
    max_repairs: int = 2
    min_slot_s: float = 0.4
    max_photo_hold_s: float = 3.2
    max_accent_transitions: int = 3
    shortlist_factor: float = 2.5
    min_quality: float = 4.5
    safe_zone: SafeZone = SafeZone()

    @field_validator("font_path", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v) if v else None


class MusicCfg(BaseModel):
    beat_backend: Literal["auto", "beat_this", "dsp"] = "auto"
    beat_checkpoint: str = "final0"
    library: Path | None = None
    clap_model: str = "laion/larger_clap_music"
    analysis_cache: bool = True

    @field_validator("library", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v) if v else None


class ResolveCfg(BaseModel):
    formats: list[Literal["otio", "fcpxml"]] = Field(default_factory=lambda: ["otio", "fcpxml"])
    heic: Literal["convert", "reference"] = "convert"
    transcode: Literal["none", "dnxhr", "prores"] = "none"
    handle_s: float = 1.0
    path_map: dict[str, str] = Field(default_factory=dict)


class Config(BaseModel):
    workdir: Path = Path("~/sakuga-work")
    sources: list[Path] = Field(default_factory=list)
    llm: LLMCfg = LLMCfg()
    ingest: IngestCfg = IngestCfg()
    analyze: AnalyzeCfg = AnalyzeCfg()
    places: PlacesCfg = PlacesCfg()
    organize: OrganizeCfg = OrganizeCfg()
    color: ColorCfg = ColorCfg()
    reel: ReelCfg = ReelCfg()
    music: MusicCfg = MusicCfg()
    resolve: ResolveCfg = ResolveCfg()

    @field_validator("workdir", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v)

    @field_validator("sources", mode="before")
    @classmethod
    def _exp_list(cls, v):
        return [_expand(x) for x in (v or [])]

    # Derived locations -----------------------------------------------------------------
    @property
    def catalog_path(self) -> Path:
        return self.workdir / "catalog.sqlite"

    @property
    def cache_dir(self) -> Path:
        return self.workdir / "cache"

    @property
    def places_dir(self) -> Path:
        return self.workdir / "places"

    @property
    def reels_dir(self) -> Path:
        return self.workdir / "reels"

    @property
    def logs_dir(self) -> Path:
        return self.workdir / "logs"

    def ensure_dirs(self) -> None:
        for d in (self.workdir, self.cache_dir, self.places_dir, self.reels_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


DEFAULT_CONFIG_PATHS = (Path("sakuga.toml"), Path("~/.config/sakuga/sakuga.toml").expanduser())


def load_config(path: Path | None = None, overrides: dict | None = None) -> Config:
    data: dict = {}
    candidates = [path] if path else [p for p in DEFAULT_CONFIG_PATHS if p.exists()]
    for p in candidates:
        if p and Path(p).exists():
            with open(p, "rb") as f:
                data = tomllib.load(f)
            break
        if path:
            raise FileNotFoundError(f"config file not found: {path}")
    if overrides:
        _deep_merge(data, overrides)
    return Config.model_validate(data)


def _deep_merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        elif v is not None:
            base[k] = v
    return base
