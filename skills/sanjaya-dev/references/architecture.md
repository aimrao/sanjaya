# sanjaya architecture reference

## Contents
- Configuration and collections
- Directory layout
- Catalog schema
- Caches and invalidation
- LLM client and router model swapping
- Reel artefacts: `plan.json` and `Timeline`
- Render and colour pipeline
- Places, events and shortlisting

## Configuration and collections

`config.load_config()` merges, in order: pydantic defaults < `~/.config/sanjaya/config.toml`
(`config.global_config_path()`, honours `XDG_CONFIG_HOME`) < the collection's `sanjaya.toml` < CLI
overrides (`--workdir`). `config.resolve_config_path()` picks the collection file from `--config`, then
`--collection`/`SANJAYA_COLLECTION` (`config.collection_dir()` under `SANJAYA_HOME`, default
`~/sanjaya`), then `./sanjaya.toml`. A collection's `workdir` defaults to the folder holding its
`sanjaya.toml`, and `collection.name` to that folder's name.

Sections of `Config`: `collection` (title, kind trip/event/other, destination, people, tone, language,
notes, hashtags), `llm` (with `llm.tagger` / `llm.director` as `ModelCfg`), `ingest`, `analyze`,
`places`, `organize`, `color` (plus `color.overrides`), `reel` (plus `reel.safe_zone`), `fonts`, `music`,
`resolve`. Derived paths are properties: `Config.catalog_path`, `Config.cache_dir`, `Config.places_dir`,
`Config.library`, `Config.reels_dir`, `Config.logs_dir`.

## Directory layout

```
~/.config/sanjaya/config.toml                 shared settings (LLM, fonts, LUTs, render quality)
~/sanjaya/collections/<name>/                 collection workdir
  sanjaya.toml
  catalog.sqlite                              see "Catalog schema" (WAL mode)
  cache/proxy/<h2>/<hash>.jpg                 photo proxies, sRGB (imaging.ensure_photo_proxy)
  cache/vproxy/<h2>/<hash>.mp4                SDR analysis proxies (analyze.proxy_short_side, analyze.proxy_fps)
  cache/sheets/<h2>/<hash>_<shot>.jpg         per-shot contact sheets (tagger input, planner thumbnails)
  cache/music/<filehash>_<backend>_<VERSION>.json   music analysis (music.analyze_music)
  cache/clap/<filehash>.npy                   CLAP audio embeddings (optional)
  cache/luts/sanjaya_approx_applelog_to_rec709_33.cube   generated approximate Apple Log LUT
  reels/<YYYYmmdd-HHMMSS>/run.json            reels of one run + used clip groups
  reels/<YYYYmmdd-HHMMSS>/<NN-title>/         one reel (plan.json, timeline.json, reel.mp4, ...)
  logs/sanjaya-YYYYMMDD.log                   debug log incl. every external command
~/.local/share/sanjaya/places/                shared places data (Config.places_dir, XDG_DATA_HOME)
  geonames/countryInfo.txt, <CC>.zip, alternatenames/<CC>.zip, cities500.zip
  places.sqlite                               tables features(id, source, country, name, en, local, lat,
                                              lon, fclass, fcode, admin1, population) and meta (build stamps)
~/Pictures/sanjaya/<name>/                    library (Config.library; organize.library overrides)
  By Day/ By Place/ By Theme/ Best/ Timeline/ links + .xmp sidecars
  .sanjaya/manifest.json                      every entry sanjaya created (type, src, hash, mode, ino, dev, size)
  README-sanjaya.txt                          link-mode warning for the user
~/.cache/torch/hub/checkpoints/               Beat This checkpoint (first use)
```

`<h2>` is the first two hex characters of the BLAKE2b-128 content hash (`util.hash_file()`).

## Catalog schema

`catalog.SCHEMA` (created with `CREATE TABLE IF NOT EXISTS`; `meta.schema_version` records
`catalog.SCHEMA_VERSION`). All rows are keyed by content hash, so renamed/moved files keep their data.

| Table | Key | Contents |
|---|---|---|
| `files` | `path` | `hash`, `size`, `mtime_ns`, `dev`, `ino`, `last_seen`, `missing` (path → content hash; drives incremental hashing) |
| `assets` | `hash` | one row per unique content: `path`, `ext`, `media` (photo/video), `kind`, `parent_hash`/`companion_hash` (Live Photo pair), size/rotation/duration/fps/`capture_fps`/frames, codec and colour fields (`color_primaries`, `color_transfer`, `color_space`, `color_range`, `hdr`, `log_profile`, `dovi_profile`, `bit_depth`), `timecode`, camera (`make`, `model`, `lens`, `software`, `content_id`, `burst_id`), time (`time_utc`, `tz_offset_min`, `tz_name`, `tz_source`, `time_local`), GPS (`lat`, `lon`, `alt`, `gps_source`, `gps_gap_s`), `is_slomo`, `exclude_reason`, `meta_json`, `probe_json` |
| `metrics` | `hash` | `version`, `sharpness`, `brightness`, `clip_low`, `clip_high`, `phash`, `motion`, `shake`, `dup_group`, `dup_rank`, `json` |
| `shots` | `(hash, idx)` | `start`, `end`, `motion`, `shake`, `pan`, `quality`, `win_start`, `win_end`, `json` (`usable_start`, `usable_end`, `subject_x_sal`, `track` = [[t, x], ...], `sheet`, `sheet_n`, `phash`) |
| `tags` | `(hash, shot, model, prompt_version)` | `json` = `schemas.MediaTags`; `shot` is -1 for photos |
| `places` | `hash` | `landmark`, `landmark_kind`, `landmark_m`, `neighborhood`, `city`, `prefecture` (first-level admin region), `country`, `country_code`, `json` (`places.Place`) |
| `events` | `id` | chapters: `trip`, `day`, `day_index` (0 when day chapters are off), `idx`, `start_utc`, `end_utc`, centroid, `place`, `city`, `name`, `day_name`, `json` |
| `asset_events` | `hash` | `event_id` |
| `llm_cache` | `key` | director outputs (names, concepts, captions) as JSON |

Value vocabularies: `assets.kind` is photo, video, live_motion, screenshot or screen_recording;
`exclude_reason` is screenshot, screen_recording, live_motion or missing (`Catalog.usable_assets()` keeps
photo/video rows without one); `tz_source` is exif_offset, quicktime_offset, gps, neighbor, default or
file_mtime; `gps_source` is exif or interpolated; `hdr` is sdr, hlg or pq; `log_profile` is apple_log or
apple_log2. `meta_json` holds `ingest_version`, `base_kind`, `raw_time` (`media.RawTime`), `gps_exif`
and the raw exiftool tags, so `ingest.resolve_all()` can recompute time zones/GPS/pairs without exiftool.

There is no migration framework yet: adding a column means an `ALTER TABLE` guarded by a column check in
`Catalog.__init__` plus a `catalog.SCHEMA_VERSION` bump (see extending.md).

## Caches and invalidation

| Data | Cache key / condition | Recomputed when |
|---|---|---|
| content hash | `files` row with same `size` and `mtime_ns` | the file changes |
| asset metadata | `meta_json.ingest_version == ingest.INGEST_VERSION` | `ingest.INGEST_VERSION` is bumped |
| time zones, GPS interpolation, Live Photo pairs, exclusions | none | every `sanjaya ingest` (`ingest.resolve_all()`) |
| metrics, shots, contact sheets | `metrics.version == analyze.METRICS_VERSION` | `analyze.METRICS_VERSION` is bumped |
| proxies (`cache/proxy`, `cache/vproxy`) | file exists | you delete them (needed if the proxy recipe changes) |
| duplicate groups | none | every `sanjaya analyze` (`analyze.group_duplicates()`) |
| tags | `(hash, shot, model, TAG_PROMPT_VERSION)` | tagger model id or `prompts.TAG_PROMPT_VERSION` changes, or `sanjaya analyze --retag` |
| chapter names, concepts, captions | `llm_cache.key = util.stable_hash([VERSION, model, system, text])` | prompt version, model, collection context or input data change |
| edit plans, critiques | not cached | every run (results are in the reel directory) |
| music analysis | `cache/music/<filehash>_<backend>_<music.VERSION>.json` | `music.VERSION` bump or `music.analysis_cache = false` |
| CLAP embeddings | `cache/clap/<filehash>.npy` | you delete them |
| places index | `places.sqlite` meta stamp = `places.PLACES_VERSION` + dump mtimes | `places.PLACES_VERSION` bump, new dumps (`sanjaya places download --force`) |
| catalog `places` / `events` | none | every `sanjaya organize` (`places.assign_places()`, `events.store_events()`) |

Safe to delete at any time: `cache/` (recomputed, LLM tags stay in the catalog), `reels/`, the library
(only links/sidecars), the shared places data. Deleting `catalog.sqlite` loses tags and names (they would
be regenerated by the models).

## LLM client and router model swapping

`llm.LLMClient` talks to the OpenAI-compatible router at `llm.base_url` with `llm.api_key`.

- `LLMClient.achat()` posts `/chat/completions` with `model`, `messages`, `temperature`, `max_tokens`,
  `chat_template_kwargs.enable_thinking` (from `ModelCfg.thinking` unless overridden) and, with a schema,
  `response_format = {"type": "json_schema", "json_schema": {"name", "strict", "schema"}}`.
- `llm.grammar_schema()` turns the pydantic schema into something llama.cpp's json-schema-to-grammar
  handles: `$defs` inlined, titles/defaults dropped, `minimum`/`maximum` removed from floats, every
  property required and `additionalProperties: false`. Therefore schema fields cannot be optional: use
  sentinel values (e.g. `MediaTags.best_moment_s` is 0 for photos) and enforce float ranges in code.
- `llm.extract_json()` tolerates code fences and leaked `<think>` blocks. The reply is validated with
  pydantic plus an optional `validate` callback (may fix values or raise `ValueError`). Invalid output
  is sent back as an assistant message with the error, up to `llm.max_retries` extra attempts. 5xx, 429
  and transport errors back off and retry; other 4xx raise `LLMError` at once. `reasoning_content` is
  kept in `ChatResult.reasoning`.
- `LLMClient.map()` runs many requests concurrently, bounded by `ModelCfg.concurrency` (the tagger's 4
  matches the router's 4 slots), and reports each result through an `on_done` callback.
- Router endpoints: `LLMClient.health()` (`/health`), `LLMClient.list_models()` (`/models`, falling back
  to `/v1/models`), `LLMClient.load()` / `LLMClient.unload()` / `LLMClient.unload_all()`
  (`/models/load`, `/models/unload`).

The router runs with `--models-max 1`: naming another model unloads the current one and loads the new one,
which takes a while, so sanjaya keeps one model per phase:
`sanjaya analyze` uses only the tagger; naming, concepts, planning, critique and captions use only the
director; `sanjaya doctor` touches both. Before rendering, `reel.render_reel()` calls
`LLMClient.unload_all()` when `llm.unload_before_render` is on and the reel needs Vulkan (HDR via
libplacebo) or VAAPI, so the GPU memory is free for ffmpeg.

Prompts carry their data in tagged blocks (`<grid>`, `<candidates>`, `<events>`, `<stats>`, `<reel>`,
`<edl>`, `<beats>`). The mock server in `tests/mockllm.py` parses these tags, so keep them when editing
prompts.

## Reel artefacts: `plan.json` and `Timeline`

`reel.plan_reels()` writes one `plan.json` per reel with keys: `version`, `concept`
(`schemas.ReelConcept`), `context` (`context.CollectionContext`), `music` (`path`, `title`, `bpm`,
`backend`, or null), `window` (`music.MusicWindow`: `audio_start_s`, `first_downbeat_s`, `duration_s`,
`drop_s`, `sections`, `beats`, `bpm`), `grid` (`music.CutGrid.to_json()`: `fps`, `total_frames`, `slots`,
`drop_slot`, `max_error_s`, `cut_times_s`), `candidates` (`shortlist.Candidate` dicts with ids `c01`...),
`edl` (`schemas.EDLPlan`), `planner` (director or heuristic), `validation` (`errors`, `warnings`),
`revision` and, after a revise, `feedback`.

`reel.build_timeline()` resolves the plan into `timeline.Timeline`, the contract shared by
`render.render_timeline()`, `qc.run_qc()`, `critique.critique()` and `resolve_export.export_resolve()`:
reel-level `fps`, `width`, `height`, `total_frames`, `music` (`TimelineMusic.start_s` = offset into the
file at reel t=0), `beats`, `sections`, `hook_text`, `max_cut_error_s`, and `clips`
(`TimelineClip`: `start_frame`, `frames`, `kind`, `source` = absolute path of the ORIGINAL file,
`source_in_s`/`source_out_s`, `speed`, `timecode`, `color` (`TimelineColor.kind`, `lut`), `motion`,
`crop_x` (output-time keyframes [[t, x], ...]), `transition_in`, `transition_frames`, `label`).
Clips are contiguous: `start_frame` of clip k+1 equals `start_frame + frames` of clip k.

## Render and colour pipeline

1. `render.plan_segments()` gives each clip handle frames for incoming/outgoing transitions.
2. Video: `render.render_video_segment()` runs ffmpeg with the input transform from
   `color.transform_chain()` (HLG/PQ tone mapping via `libplacebo`, `zscale`+`tonemap` or an approximate
   `colorspace` fallback, chosen by `color.tonemap_backend()`; Apple Log via `lut3d` with the configured
   or generated LUT; optional `color.look_lut`), then speed (`setpts`), `fps`, `motion.crop_filter()`
   (9:16 window following `crop_x`), scale and `tpad`, writing lossless FFV1 (`render.SEG_FMT`).
   Photos: `render.render_photo_segment()` pipes `motion.kenburns_frames()` (subpixel affine warps) into
   ffmpeg. Every segment's frame count is verified with `render.count_frames()`.
3. `render.assemble()` concatenates runs of hard cuts, joins blocks with `xfade` at accent/crossfade
   transitions (`render.XFADE`), composites text overlays from `text.render_overlay()` by frame range,
   and writes `work/master.nut` (graph saved as `work/master.filtergraph.txt`).
4. `render.prepare_music()` trims the window, fades, and applies two-pass `loudnorm` to
   `reel.loudness_lufs` / `reel.true_peak_db`; `render.encode()` makes the H.264 (libx264 or VAAPI) master
   with BT.709 tags and `+faststart`; the no-music file is a stream copy; `render.make_cover()` grabs the
   hero frame and adds the title.

## Places, events and shortlisting

- `places.detect_countries()` maps exif GPS points to ISO codes offline (timezonefinder polygon →
  tzdata `zone.tab`); `places.download()` fetches `<CC>.zip`, `alternatenames/<CC>.zip` and
  `countryInfo.txt`; `places.build()` keeps landmark feature codes (`places.landmark_radius_m` keys),
  populated places and ADM1, with English and local-language names; `places.import_osm()` adds osmium-
  filtered OSM features. `places.PlaceIndex.lookup()` scores landmarks by distance / per-code radius and
  picks neighbourhood, city, first-level region and country.
- `events.segment()` sets hard boundaries (trip gap `organize.trip_gap_h`, new day when
  `events.day_chapters_enabled()`, gaps over `organize.event_gap_min`, spatial jumps over
  `organize.event_jump_km`), then splits each segment where `events.content_change()` (tags, else pHash)
  exceeds `organize.event_content_change` after a gap over `organize.event_soft_gap_min`.
- `shortlist.build_candidates()` makes one candidate per best-of-burst photo, per Live Photo motion clip
  and per usable video shot; `shortlist.shortlist()` is a deterministic maximal-marginal-relevance pick
  (`shortlist.relevance()` to the concept, `shortlist.similarity()` for diversity) that never reuses a
  clip group already used in the run.
- `planner.plan_edit()` sends the grid, candidates and (with `llm.director_vision`) a thumbnail sheet
  from `planner.candidate_sheet()` to the director, validates with `planner.validate_plan()`, repairs up
  to `reel.max_repairs` times, and otherwise falls back to `planner.heuristic_plan()`.
