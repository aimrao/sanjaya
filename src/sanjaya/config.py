"""Configuration loaded from ``sanjaya.toml`` with sane defaults for the user's Fedora build."""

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
    # Used only when neither metadata, GPS nor neighbouring media give a zone. None = system zone.
    default_timezone: str | None = None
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
    # Shared across collections (public dumps only; coordinates never leave the machine).
    data_dir: Path | None = None  # default: ~/.local/share/sanjaya/places
    base_url: str = "https://download.geonames.org/export/dump"
    # ISO country codes to use instead of auto-detection from GPS (e.g. ["JP"] or ["FR", "IT"]).
    countries: list[str] = Field(default_factory=list)
    auto_download: bool = True
    min_assets_per_country: int = 1
    cities500: bool = False  # optional global populated-places layer (border areas / small towns)
    osm_pbfs: list[Path] = Field(default_factory=list)  # optional Geofabrik extracts, filtered with osmium
    landmark_radius_m: dict[str, float] = Field(
        default_factory=lambda: {
            "SHRN": 350, "TMPL": 350, "CH": 250, "MSQE": 250, "SYG": 200, "MNST": 400, "CTRR": 300,
            "CSTL": 600, "PAL": 600, "MUS": 250, "MNMT": 250, "TOWR": 300, "PGDA": 250, "HSTS": 400,
            "RUIN": 300, "ANS": 400, "PRK": 900, "GDN": 500, "ZOO": 600, "AMUS": 700, "STDM": 400,
            "OPRA": 200, "THTR": 150, "SQR": 200, "BDG": 200, "STNR": 250, "MKT": 250, "MALL": 250,
            "OBPT": 400, "LTHSE": 300, "PIER": 250, "BCH": 600, "ISL": 3000, "MT": 1200, "VLC": 2500,
            "PK": 1200, "LK": 1500, "WTRF": 600, "ONSN": 600, "SPA": 400, "CAVE": 400, "GLCR": 2500,
            "CNYN": 2500, "RSRT": 800,
            "ATTR": 300, "VIEW": 300, "WRSHP": 300, "OSMPARK": 600,
        }
    )
    neighborhood_radius_m: float = 2500
    city_radius_m: float = 30000
    city_min_population: int = 50000

    @field_validator("data_dir", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v) if v else None

    @field_validator("osm_pbfs", mode="before")
    @classmethod
    def _exp_list(cls, v):
        return [_expand(x) for x in (v or [])]


class OrganizeCfg(BaseModel):
    library: Path | None = None  # default: ~/Pictures/sanjaya/<collection name>
    link_mode: LinkMode = "hardlink"
    views: list[str] = Field(default_factory=lambda: ["by-day", "by-place", "by-theme", "best"])
    xmp_naming: Literal["ext", "base"] = "ext"
    trip_gap_h: float = 72.0
    day_start_hour: int = 4
    event_gap_min: float = 75.0
    event_jump_km: float = 3.0
    event_jump_min_gap_min: float = 8.0
    # Single-venue / no-GPS events: split on a shorter gap when the content changes.
    event_soft_gap_min: float = 12.0
    event_content_change: float = 0.6
    day_chapters: Literal["auto", "on", "off"] = "auto"
    best_min_aesthetic: float = 7.0
    name_with_director: bool = True

    @field_validator("library", mode="before")
    @classmethod
    def _exp(cls, v):
        return _expand(v) if v else None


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
    place_labels: bool = True
    render_workers: int = 4
    max_repairs: int = 2
    min_slot_s: float = 0.4
    max_photo_hold_s: float = 3.2
    max_accent_transitions: int = 3
    shortlist_factor: float = 2.5
    min_quality: float = 4.5
    safe_zone: SafeZone = SafeZone()


class FontsCfg(BaseModel):
    """Text overlay fonts. Values are fontconfig family names or font file paths.

    The script of each text run is detected and mapped to a font; missing glyphs fall back along
    ``fallback``. Defaults are the Noto families (Fedora: google-noto-sans-*-fonts)."""

    default: str = "Noto Sans"
    weight: str = "Bold"
    by_script: dict[str, str] = Field(default_factory=lambda: {
        "latin": "Noto Sans", "greek": "Noto Sans", "cyrillic": "Noto Sans",
        "cjk_ja": "Noto Sans CJK JP", "cjk_ko": "Noto Sans CJK KR", "cjk_sc": "Noto Sans CJK SC",
        "cjk_tc": "Noto Sans CJK TC", "thai": "Noto Sans Thai", "devanagari": "Noto Sans Devanagari",
        "bengali": "Noto Sans Bengali", "tamil": "Noto Sans Tamil", "arabic": "Noto Sans Arabic",
        "hebrew": "Noto Sans Hebrew", "georgian": "Noto Sans Georgian", "armenian": "Noto Sans Armenian",
        "khmer": "Noto Sans Khmer", "lao": "Noto Sans Lao", "myanmar": "Noto Sans Myanmar",
        "sinhala": "Noto Sans Sinhala", "ethiopic": "Noto Sans Ethiopic",
    })
    # Han characters are shared by Chinese/Japanese; pick the regional CJK face from this language
    # (defaults to the collection language).
    cjk_language: str | None = None
    fallback: list[str] = Field(default_factory=lambda: ["Noto Sans", "Noto Sans CJK JP", "DejaVu Sans"])


class MusicCfg(BaseModel):
    beat_backend: Literal["auto", "beat_this", "dsp"] = "auto"
    beat_checkpoint: str = "final0"
    library: Path | None = None
    # laion/larger_clap_music ships untrained projection heads (near-zero similarities); use this one.
    clap_model: str = "laion/larger_clap_music_and_speech"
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


class CollectionCfg(BaseModel):
    """Collection-level context: nothing about destinations or events is hard-coded."""

    name: str = "default"
    title: str = ""  # e.g. "Japan, spring 2025" or "Asha & Rohan's wedding"
    kind: Literal["trip", "event", "other"] = "trip"
    destination: str = ""  # optional; otherwise inferred from places
    people: list[str] = Field(default_factory=list)
    tone: str = ""  # e.g. "warm and nostalgic", "high-energy and playful"
    language: str = "en"  # language for captions, hashtags and hook text (BCP 47, e.g. "en", "ja", "hi")
    notes: str = ""  # free-form context for the director
    hashtags: list[str] = Field(default_factory=list)  # seed hashtags to always consider


class Config(BaseModel):
    collection: CollectionCfg = CollectionCfg()
    workdir: Path = Path("~/sanjaya/collections/default")
    sources: list[Path] = Field(default_factory=list)
    llm: LLMCfg = LLMCfg()
    ingest: IngestCfg = IngestCfg()
    analyze: AnalyzeCfg = AnalyzeCfg()
    places: PlacesCfg = PlacesCfg()
    organize: OrganizeCfg = OrganizeCfg()
    color: ColorCfg = ColorCfg()
    reel: ReelCfg = ReelCfg()
    fonts: FontsCfg = FontsCfg()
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
        return self.places.data_dir or data_home() / "places"

    @property
    def library(self) -> Path:
        return self.organize.library or Path.home() / "Pictures" / "sanjaya" / self.collection.name

    @property
    def reels_dir(self) -> Path:
        return self.workdir / "reels"

    @property
    def logs_dir(self) -> Path:
        return self.workdir / "logs"

    def ensure_dirs(self) -> None:
        for d in (self.workdir, self.cache_dir, self.places_dir, self.reels_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)


def sanjaya_home() -> Path:
    """Root for collections (``SANJAYA_HOME``, default ``~/sanjaya``)."""
    return _expand(os.environ.get("SANJAYA_HOME", "~/sanjaya"))


def data_home() -> Path:
    return _expand(os.environ.get("XDG_DATA_HOME", "~/.local/share")) / "sanjaya"


def global_config_path() -> Path:
    return _expand(os.environ.get("XDG_CONFIG_HOME", "~/.config")) / "sanjaya" / "config.toml"


def collection_dir(name: str) -> Path:
    return sanjaya_home() / "collections" / name


def _read_toml(p: Path) -> dict:
    with open(p, "rb") as f:
        return tomllib.load(f)


def resolve_config_path(path: Path | None = None, collection: str | None = None) -> Path | None:
    if path:
        return Path(path)
    collection = collection or os.environ.get("SANJAYA_COLLECTION")
    if collection:
        return collection_dir(collection) / "sanjaya.toml"
    local = Path("sanjaya.toml")
    return local if local.exists() else None


def load_config(path: Path | None = None, overrides: dict | None = None, collection: str | None = None,
                use_global: bool = True) -> Config:
    """Merge: defaults < global ~/.config/sanjaya/config.toml < collection sanjaya.toml < overrides.

    A collection's ``workdir`` defaults to the folder containing its ``sanjaya.toml``."""
    data: dict = {}
    g = global_config_path()
    if use_global and g.exists():
        _deep_merge(data, _read_toml(g))
    cpath = resolve_config_path(path, collection)
    if cpath is not None:
        if not cpath.exists():
            hint = f" (create it with `sanjaya init {collection}`)" if collection else ""
            raise FileNotFoundError(f"config file not found: {cpath}{hint}")
        cdata = _read_toml(cpath)
        _deep_merge(data, cdata)
        if "workdir" not in cdata:
            data["workdir"] = str(cpath.parent.resolve())
        data.setdefault("collection", {}).setdefault("name", cpath.parent.resolve().name)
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
