---
name: sanjaya-dev
description: Developer guide for the sanjaya codebase, a local-first pipeline that organizes personal photo/video collections (trips, weddings, concerts, any country or language) and renders beat-synced Instagram reels using a local llama.cpp server. Use when changing, extending, debugging, testing or reviewing sanjaya; when adding tag fields, prompts, analysis metrics, organize views, transitions, text styles, export formats, music backends, models, CLI commands or camera/codec/log support; when a rendered reel looks wrong (off-beat cuts, bad crops, washed-out HDR, fallback planner); or when you need the catalog schema, workdir layout, cache invalidation rules, test fixtures or the Fedora runbook.
compatibility: Python 3.12 with uv; needs ffmpeg, ffprobe and exiftool on PATH. The llama.cpp router (OpenAI-compatible, default 127.0.0.1:8081) is optional for tests, which mock it.
metadata:
  version: "1.0"
---

# sanjaya developer skill

sanjaya ingests a collection of original photos/videos, analyses them (metrics, shots, motion, vision
tags), organizes them into a linked library with XMP sidecars, and plans/renders/critiques beat-synced
9:16 reels plus a DaVinci Resolve timeline. All ML runs through a local llama.cpp router (Vulkan) or on the
CPU; nothing is sent to cloud services. Read this file first, then the reference you need:

- [references/architecture.md](references/architecture.md): workdir/collection layout, catalog schema,
  caches and what invalidates them, LLM client and router model swapping, plan/timeline contracts.
- [references/extending.md](references/extending.md): step-by-step recipes (files, functions, tests, docs).
- [references/testing.md](references/testing.md): fixtures, mock LLM/GeoNames, markers, adding tests.
- [references/operations.md](references/operations.md): Fedora runbook, `sanjaya doctor`, common failures.

User-facing docs live in `README.md`; the example global config is `sanjaya.example.toml`.

## Non-negotiable invariants

Break none of these. Each has tests; keep them passing and extend them when you touch the area.

1. **Originals are never modified, moved or deleted.** Sources are only read (`media.exiftool_batch()`
   runs exiftool read-only; ffmpeg only uses them as inputs). Everything sanjaya writes goes to the
   collection workdir or the library. Guarded by `fixtures.snapshot()` (sha256 + size + mtime) in
   `tests/test_ingest.py`, `tests/test_analyze.py`, `tests/test_organize.py` and `tests/test_reel.py`.
2. **Library links get sidecars only.** Hard links share the original's inode, so editing a link edits the
   original. `organize.apply_plan()` creates/removes directory entries and writes separate `.xmp` files
   with `util.atomic_write_text()`; it refuses to write a sidecar that shares an inode with an original,
   only removes entries recorded in its manifest (`.sanjaya/manifest.json`) whose inode still matches,
   and leaves unknown files alone. Never call exiftool or any writer on a linked file.
3. **Frame-exact beat sync.** `music.cut_grid()` derives every boundary frame from absolute beat times,
   `round((t + cut_offset_ms / 1000) * fps)` (cumulative rounding, never summed durations), so the max
   cut-to-beat error is at most half a frame and nothing drifts. Rendered segments must have exactly
   `Segment.frames` frames (checked with `render.count_frames()`); transitions borrow handle frames
   (`Segment.pre`/`Segment.post`) instead of shifting cuts. `qc.run_qc()` fails if the error exceeds
   `0.5 / fps`.
4. **Nothing is hard-coded to one country, language or event type.** Prompts receive `{context}` from
   `context.build_context()` (collection config + what the catalog shows). Countries come from GPS
   offline (`places.detect_countries()`); fonts are chosen per script (`text.detect_scripts()`); the scene
   taxonomy (`schemas.SceneType`) is generic. Tests cover Japan, France and a no-GPS event. Place names in
   docs/tests are examples only.
5. **Every LLM call is schema-constrained and validated.** Use `LLMClient.chat()`, `LLMClient.achat()` or
   `LLMClient.map()` with a pydantic model from `src/sanjaya/schemas.py`; the client sends
   `response_format: json_schema` built by `llm.grammar_schema()`, validates with pydantic, feeds
   validation errors back, retries with backoff, and sets `chat_template_kwargs.enable_thinking`
   explicitly. Results are cached by content hash + model id + prompt version: tags in the `tags` table
   keyed `(hash, shot, model, prompt_version)`, everything else in `llm_cache` under
   `util.stable_hash([<PROMPT>_VERSION, model, system, text])`. Bump the version constant in
   `src/sanjaya/prompts.py` whenever a prompt or its schema changes. Every LLM step has a deterministic
   fallback (`planner.heuristic_plan()`, `concepts.fallback_concepts()`, `events.fallback_event_name()`,
   the simple caption in `caption.generate_caption()`).
6. **Network use is limited and explicit.** Allowed: the configured llama-server (`llm.base_url`), public
   GeoNames dumps requested by country code only (`places.download()`), OSM extracts the user downloads
   and passes in, the Beat This checkpoint and optional CLAP weights. Never send media, coordinates,
   captions or prompts anywhere else; never scrape Instagram/TikTok or download copyrighted audio (users
   bring their own music; `instagram.txt` gives the in-app audio start).
7. **Collections are generic and isolated.** One workdir + `sanjaya.toml` per trip/event
   (`cli.init()`), merged over the shared `~/.config/sanjaya/config.toml` by `config.load_config()`.
   Places data is shared (`Config.places_dir`); catalogs, caches, reels and libraries are per collection.
8. **GPU work goes through llama-server and ffmpeg only.** PyTorch is CPU-only (PyTorch CPU index on Linux
   in `pyproject.toml`); never add CUDA/ROCm requirements. Python is pinned to 3.12.

## End-to-end data flow

| Step (CLI) | Entry point | Main work | Writes |
|---|---|---|---|
| `sanjaya init NAME` | `cli.init()` | collection config from `cli.COLLECTION_TEMPLATE` | `~/sanjaya/collections/NAME/sanjaya.toml` |
| `sanjaya ingest` | `ingest.ingest()` | `ingest.scan()`, BLAKE2b hashing (`util.hash_file()`), batched exiftool + ffprobe (`media.probe_video()`, `media.classify_color()`, `media.apple_log_marker()`), then `ingest.resolve_all()`: time zones, bounded GPS interpolation, Live Photo pairing, screenshot exclusion | `files`, `assets` |
| `sanjaya analyze` | `analyze.analyze()` | process pool of `analyze._photo_job()` / `analyze._video_job()` (proxies, sharpness/exposure/pHash, PySceneDetect shots, Farneback motion/shake, usable windows, contact sheets), `analyze.group_duplicates()`, `analyze.tag_assets()` with the tagger | `metrics`, `shots`, `tags`, `cache/` |
| (inside analyze/organize) | `places.ensure_places()` | offline country detection, GeoNames download/build, `places.assign_places()` | `places` table, shared places data |
| `sanjaya organize` | `organize.organize()` | `events.segment()`, `events.name_with_director()`, `events.store_events()`, `organize.plan_views()`, `organize.apply_plan()` | `events`, `asset_events`, library + manifest |
| `sanjaya reel plan` | `reel.plan_reels()` | `context.build_context()`, `shortlist.build_candidates()`, `concepts.propose_concepts()`, `reel.assign_music()`, `music.analyze_music()`, `music.choose_window()`, `music.cut_grid()`, `shortlist.shortlist()`, `planner.plan_edit()` | `reels/RUN/NN-title/plan.json`, `run.json` |
| `sanjaya reel render` | `reel.render_reel()` | `reel.build_timeline()`, `render.render_timeline()`, `qc.run_qc()` | `reel.mp4`, `reel_nomusic.mp4`, `cover.jpg`, `timeline.json`, `edl.json`, `beats.json`, `qc.json` |
| `sanjaya reel critique` | `reel.critique_reel()` | `critique.critique()` on contact sheets + EDL + beat map | `critique.json`, `contact_N.jpg` |
| `sanjaya reel make` | `reel.make_reels()` | plan → render → critique → `reel._critique_loop()` (re-plan via `reel.replan_with_feedback()`, keep the best) → caption → Resolve | all of the above |
| `sanjaya caption` | `reel.caption_reel()` | `caption.generate_caption()`, `caption.write_instagram_txt()` | `caption.json`, `instagram.txt` |
| `sanjaya reel resolve` | `reel.export_resolve_reel()` | `resolve_export.export_resolve()` | `resolve/` (OTIO, FCPXML, marker script, RESOLVE.txt) |

## Module map (`src/sanjaya/`)

| Module | Responsibility |
|---|---|
| `cli.py` | typer app: `app`, `reel_app`, `places_app`; `State` loads config + catalog lazily |
| `config.py` | pydantic config (`Config` and sections), path helpers, `load_config()` merge order |
| `catalog.py` | SQLite catalog (`Catalog`, `SCHEMA`), thread-safe single connection, WAL |
| `util.py` | logging, `run()` subprocess wrapper, hashing, atomic writes, progress bars |
| `media.py` | exiftool/ffprobe parsing: times, GPS, camera, colour class (HDR/Dolby Vision/Apple Log), slo-mo, screenshots |
| `ingest.py` | scanning, incremental hashing, metadata rows, `resolve_all()` post-pass |
| `imaging.py` | still decoding to sRGB (HEIC/DNG), proxies, metrics, saliency/faces, contact sheets |
| `analyze.py` | pre-filters, shots, motion, duplicate groups, vision tagging |
| `places.py` | offline countries, GeoNames/OSM import, KD-tree `PlaceIndex`, `assign_places()` |
| `summary.py` | `AssetSummary` (asset + metrics + place + tags), themes, ratings, keywords |
| `events.py` | trip/day/chapter segmentation (time, distance, content change), naming |
| `organize.py` | link modes, filesystem checks, XMP sidecars, views, manifest |
| `context.py` | `CollectionContext` for prompts (kind, title, people, tone, language, inferred places) |
| `prompts.py` | all system prompts + `*_PROMPT_VERSION` constants |
| `schemas.py` | pydantic schemas for every LLM call |
| `llm.py` | OpenAI-compatible client, grammar schemas, retries, router `/models` endpoints |
| `music.py` | decoding, beats/downbeats (Beat This or DSP), drops, `choose_window()`, `cut_grid()` |
| `clap.py` | optional CLAP track ranking (`--extra clap`) |
| `shortlist.py` | `Candidate`, `build_candidates()`, diversity-aware `shortlist()` |
| `concepts.py` | director reel concepts with heuristic fallback |
| `planner.py` | director EDL, `validate_plan()`, repair loop, `heuristic_plan()` |
| `timeline.py` | `Timeline` contract shared by render, QC, critique and Resolve export |
| `motion.py` | 9:16 crop paths for video, subpixel Ken Burns for photos |
| `color.py` | input transforms: HLG/PQ tone mapping (libplacebo/zscale/fallback), Apple Log LUTs |
| `text.py` | script detection, font resolution/fallback, overlay layout in safe zones |
| `render.py` | lossless exact-frame segments, transitions, overlays, loudness, encode, cover |
| `qc.py` | deterministic QC (spec, black/freeze, loudness, cut error, safe zones) |
| `critique.py` | reel contact sheets + director vision critique, feedback text |
| `caption.py` | captions/hashtags/alt text and `instagram.txt` |
| `reel.py` | reel orchestration (plan, render, critique loop, caption, export) |
| `resolve_export.py` | OTIO + FCPXML 1.10, markers + `resolve_add_markers.py`, DNxHR/ProRes transcodes |
| `doctor.py` | environment checks behind `sanjaya doctor` |

## Development loop

```bash
uv sync                                   # Python 3.12 env (CPU torch); add --extra clap / --extra raw if needed
uv run ruff check src tests               # lint (config in pyproject.toml)
uv run pytest                             # full suite, about a minute; renders tiny reels end to end
uv run pytest -m "not slow"               # skip end-to-end renders
uv run pytest -m "not network"            # fully offline (skips the Beat This / CLAP download tests)
uv run pytest tests/test_reel.py -k end_to_end --basetemp=/tmp/sj   # keep outputs to inspect
uv run sanjaya --help
```

Commit in logical steps, keep `uv run ruff check src tests && uv run pytest` green, and update
`README.md`, `sanjaya.example.toml` and this skill when behaviour, config keys or commands change.
`tests/test_agent_docs.py` fails when a path, function, config key or CLI command named in these docs
disappears, so stale docs are caught by the test suite.

## Running it

```bash
sanjaya init japan-2025 --kind trip --title "Japan, spring 2025" -s /path/to/media
export SANJAYA_COLLECTION=japan-2025        # or pass -c japan-2025 to every command
sanjaya doctor                              # tools, codecs, GPU paths, fonts, models, vision smoke tests
sanjaya ingest
sanjaya analyze
sanjaya organize --dry-run
sanjaya organize
sanjaya reel make -n 3 -m song.m4a --revise 1
```

Without a running llama-server use `sanjaya analyze --no-tag`, `sanjaya organize --no-llm` and
`sanjaya reel make --no-llm` (heuristic concepts and plans, simple captions). Reel outputs land in
`<workdir>/reels/<YYYYmmdd-HHMMSS>/<NN-title>/`; commands that take a target default to the latest run.

## Debugging a bad reel

Start with `sanjaya -v reel render <reel_dir> --keep-work` (keeps `work/`) and the debug log at
`<workdir>/logs/sanjaya-YYYYMMDD.log`, which records every ffmpeg/exiftool command (`util.run()`).

| Symptom | Look at | Typical cause / fix |
|---|---|---|
| Cuts off the beat | `beats.json` (`beats`, `cuts`, `max_cut_error_s`); `plan.json` keys `music` (its `backend`) and `window` | DSP fallback picked half/double tempo: allow Beat This (`music.beat_backend`); check `reel.cut_offset_ms` |
| Drop/hero in the wrong place | `plan.json` → `window.drop_s`, `window.sections`, `grid.drop_slot`, `edl.hero_slot` | weak drop detection: inspect `drops` in `<workdir>/cache/music/*.json` |
| Plan is `heuristic` | `plan.json` → `planner`, `validation`; log lines "plan attempt N rejected" | llama-server unreachable or repeated hard-constraint violations; see `planner.validate_plan()` |
| Clip repeated / near-duplicates | `plan.json` → `candidates[].group`, `run.json` → `used_groups`; catalog `metrics.dup_group` | tune `analyze.phash_max_distance`, `analyze.burst_gap_s` |
| Subject cropped out | `timeline.json` → `clips[].crop_x`; catalog table `shots`, column `json` → `track`; tag `subject_x` | saliency and tag disagree; see `motion.crop_path()` |
| Washed-out / wrong colours | `timeline.json` → `clips[].color`; `sanjaya doctor` row "HDR tone mapping" | ffmpeg without libplacebo/zimg, missing `color.apple_log_lut`, wrong `color.overrides` entry |
| Black/frozen frames, spec errors | `qc.json` → `issues`, `black`, `freezes`, `spec` | failed decode or too-short source; check `work/master.filtergraph.txt` |
| Text outside safe zone / tofu | `qc.json` key `text` (its `violations`); `work/ov_*.png` | missing font for the script (`fonts.by_script`), no libraqm for complex scripts |
| Loudness off | `qc.json` → `loudness`, `loudness.json` | very dynamic track; `reel.loudness_lufs`, `reel.true_peak_db` |
| Critique loop made it worse | `critique.json`, `plan.json` → `revision`, `feedback` | the loop restores the best-scoring revision; compare scores in the log |

Catalog spot checks (`sqlite3 <workdir>/catalog.sqlite`): `SELECT kind, exclude_reason, COUNT(*) FROM
assets GROUP BY 1, 2;`, `SELECT shot, json FROM tags WHERE hash = '...';`, `SELECT * FROM shots WHERE
hash = '...';`. To redo one stage, delete only its rows or cache (architecture.md, "Caches and
invalidation").

## Extending safely

1. Find the recipe in [references/extending.md](references/extending.md) and follow its file list.
2. Keep the invariants above; if a change touches originals, links, the cut grid, prompts or network use,
   add or extend the guarding test first.
3. Changing what the LLM sees or returns means bumping the matching `*_PROMPT_VERSION` and updating
   `tests/mockllm.py` so the mock still returns schema-valid JSON.
4. Changing what is computed from media means bumping `ingest.INGEST_VERSION` or `analyze.METRICS_VERSION`
   so existing catalogs are recomputed incrementally.
5. New config keys go into the right section in `src/sanjaya/config.py` with a safe default, plus
   `sanjaya.example.toml` and `README.md` if users should know about them.
6. Prefer deterministic code paths with the LLM as an optional enhancer, and keep work local.
7. Run `uv run ruff check src tests && uv run pytest`, then update the docs and this skill.
