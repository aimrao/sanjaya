# Extending sanjaya: recipes

Every recipe lists the files and functions to touch, the tests to add and the docs to update. All paths
are relative to the repository root. After any recipe run `uv run ruff check src tests && uv run pytest`.

## Contents
1. Add a field to the vision tags or change a prompt
2. Add a new LLM-driven step
3. Add an analysis metric
4. Add or change a catalog column
5. Add a config key
6. Add an organize view
7. Add a transition
8. Add a text overlay style
9. Add a reel output or QC check
10. Add an export format
11. Add a music backend
12. Swap models or add a model role
13. Add a CLI command
14. Support a new camera, codec, colour or log profile
15. Support a new language or script
16. Add a place data source

## 1. Add a field to the vision tags or change a prompt

1. `src/sanjaya/schemas.py`: add the field to `MediaTags`. Fields cannot be optional (the grammar makes
   every property required); use a sentinel (as `best_moment_s` does) and `Literal` enums for categories.
   Float `ge`/`le` bounds are dropped from the grammar, so clamp floats in code.
2. `src/sanjaya/prompts.py`: explain the field in `TAG_SYSTEM` and bump `TAG_PROMPT_VERSION`. The version
   is part of the tag cache key, so the next `sanjaya analyze` re-tags everything (with the old tags still
   readable through `Catalog.latest_tags()` until then).
3. Post-process in the `post()` callback inside `analyze.tag_assets()` if the model needs correcting.
4. Consume it: candidates in `shortlist.build_candidates()` (the nested `common()` builds candidate fields)
   and `shortlist.Candidate.brief()` (what the director sees); organizing in `summary.AssetSummary`
   (`keywords()`, `rating`) and `organize.xmp_sidecar()`.
5. `tests/mockllm.py`: return the field from `MockLLM.h_MediaTags()`.
6. Tests: extend `tests/test_analyze.py::test_analyze_and_tag`. Docs: README if user visible.

The same pattern applies to every prompt: edit the text in `src/sanjaya/prompts.py`, bump its
`*_PROMPT_VERSION`, keep the tagged data blocks (`<grid>`, `<candidates>`, `<events>`, ...) the mock reads,
and keep `{context}` so collection context still flows in. Never put a destination, language or event type
into a prompt; it comes from `context.build_context()`.

## 2. Add a new LLM-driven step

1. Schema in `src/sanjaya/schemas.py` (pydantic, all fields required, bounded strings/lists).
2. System prompt + `NEW_PROMPT_VERSION` in `src/sanjaya/prompts.py`, including `{context}` and, for
   audience-facing text, `{language_name}`.
3. Call it through `LLMClient.chat()` (or `LLMClient.map()` for many items) with the schema and an explicit
   `thinking=` choice. Cache the parsed result with `Catalog.cache_get()` / `Catalog.cache_put()` under
   `util.stable_hash([NEW_PROMPT_VERSION, mc.model, system, text])`, as `concepts.propose_concepts()` does.
4. Catch `LLMError` and fall back to deterministic output, and make the step skippable with `--no-llm`.
5. `tests/mockllm.py`: add `h_<SchemaName>()`; `MockLLM.respond()` dispatches on the schema name.
6. Tests for the happy path (mock handler) and the fallback: `make_config()` in `tests/conftest.py` points
   the LLM at an unreachable URL unless you pass the mock's URL, so `reel._llm()`-style health checks fall
   back; `test_event_reel_without_music_or_llm` covers the `--no-llm` path end to end.

## 3. Add an analysis metric

1. Photos: compute it in `analyze._photo_job()` (or `imaging.photo_metrics()`), store it in
   `analyze._store_photo()`. Videos: compute per frame/shot in `analyze._video_job()` and store it in
   `analyze._store_video()` (per-shot extras go into the `shots.json` column, asset-level ones into
   `metrics.json`). Prefer the JSON columns to avoid a schema change.
2. Bump `analyze.METRICS_VERSION` so existing catalogs recompute (proxies are reused).
3. Use it: quality in `imaging.quality_score()` or `shortlist._base_score()`, duplicates in
   `analyze.group_duplicates()`, chapters in `events.content_change()`.
4. Tests: assertions in `tests/test_analyze.py::test_analyze_and_tag` with the synthetic media.
5. Workers run in a process pool, so job functions must stay top-level and picklable.

## 4. Add or change a catalog column

1. Add the column to `catalog.SCHEMA` for new catalogs.
2. Existing catalogs: in `Catalog.__init__`, after `executescript(SCHEMA)`, check `PRAGMA table_info(<table>)`
   and run `ALTER TABLE <table> ADD COLUMN ...` when missing; bump `catalog.SCHEMA_VERSION` and update the
   `meta` row.
3. Write it where the row is built (`ingest._build_row()`, `analyze._store_photo()`, ...) and update
   `references/architecture.md` (schema table).
4. Test: open a catalog created with the old schema (create the table by hand in a temp dir) and check
   the column appears.

## 5. Add a config key

1. Add the field with a safe default to the right section class in `src/sanjaya/config.py` (`ReelCfg`,
   `OrganizeCfg`, ...). Path fields need the `_expand` validator pattern used there.
2. Read it as `cfg.<section>.<key>`. Never read environment variables or global state instead.
3. Document it in `sanjaya.example.toml` and README if users should change it; `cli.COLLECTION_TEMPLATE`
   only if it belongs to every new collection.
4. Test the behaviour through `make_config(..., <section>={...})` in `tests/conftest.py`.

## 6. Add an organize view

1. Add the view name to the `OrganizeCfg.views` default (users can opt out per collection).
2. In `organize.plan_views()`, add a block that calls the local `add(folder, summary, event)` helper for
   the assets that belong in the view. `add()` handles name collisions, the XMP sidecar and the Live Photo
   companion. Use `util.safe_name()` for folder names (NTFS-safe, Unicode kept).
3. Do not touch `organize.apply_plan()`: it already creates links per mode, writes sidecars atomically,
   records the manifest and removes stale entries.
4. Tests in `tests/test_organize.py`: folder exists, links share the original's inode, re-run is a no-op,
   removing the view from `organize.views` removes only sanjaya's entries, originals unchanged.
5. README "The organized library" section.

## 7. Add a transition

1. `src/sanjaya/schemas.py`: add it to the `Transition` literal; `src/sanjaya/timeline.py`: to
   `TimelineClip.transition_in`.
2. `src/sanjaya/render.py`: add its length at 30 fps to `TRANSITION_FRAMES_30` and its ffmpeg `xfade`
   name to `XFADE` (or a custom expression). Transitions use handle frames (`Segment.pre`/`Segment.post`)
   so cut times never move.
3. `src/sanjaya/planner.py`: add it to `ACCENTS` if it is an accent; adjust `validate_plan()` rules and
   optionally `heuristic_plan()`.
4. `src/sanjaya/prompts.py`: describe when to use it in `PLAN_SYSTEM`; bump `PLAN_PROMPT_VERSION`.
5. `src/sanjaya/resolve_export.py`: accents become cuts with a marker (`_ACCENTS`); crossfade-like ones
   become dissolves. Decide and document.
6. Tests: a unit test on `validate_plan()` and an end-to-end render where the mock uses it
   (`MockLLM.h_EDLPlan()` picks transitions).

## 8. Add a text overlay style

1. `src/sanjaya/text.py`: add the role to `TextItem.role` and a `_RoleStyle` entry in `_ROLES` (start size,
   floor size, max lines, alignment). Layout must stay inside `reel.safe_zone`; `text.check_safe_zone()`
   enforces it.
2. Create the overlay in `render.render_timeline()` (as the hook/label overlays are) with the frame range it
   is visible; QC (`qc.run_qc()`) checks every returned box.
3. Tests in `tests/test_text.py` (safe zone at 1080x1920 and 270x480, pixels drawn) and an end-to-end
   assertion in `tests/test_reel.py`.

## 9. Add a reel output or QC check

- Output: write it in `reel.render_reel()` (render artefacts) or `reel.make_reels()` (post-steps), add it to
  `reel._DELIVERABLES` if a revise must restore it, assert it in
  `tests/test_reel.py::test_make_reels_end_to_end`, and list it in README "Reels" outputs.
- QC: add the check in `qc.run_qc()` (hard failures to `issues`, soft ones to `warnings`), keep it
  deterministic, and make sure the end-to-end test still passes `qc["passed"]`.

## 10. Add an export format

1. Implement `export_<format>(proj, path, path_map)` in `src/sanjaya/resolve_export.py` on top of
   `resolve_export.prepare_resolve()` (which already lays out clips in timecode-origin coordinates,
   converts HEIC stills, optionally transcodes and collects markers).
2. Add the format to `ResolveCfg.formats` and dispatch it in `resolve_export.export_resolve()`.
3. Tests in `tests/test_resolve_export.py` (parse the output, check clip count, in-points, timecode
   origin, contiguity). README "DaVinci Resolve workflow".
4. Keep references to ORIGINAL media; never bake the reel's colour transform into exports.

## 11. Add a music backend

1. In `src/sanjaya/music.py`, add a function returning `(beats, downbeats)` as ascending numpy arrays in
   seconds (downbeats a subset of beats) and dispatch it in `music._track()`. Return the backend name
   as the third value; `music.analyze_music()` keys the cache by it.
2. Add the name to `MusicCfg.beat_backend` and to the cache lookup in `music.analyze_music()`.
3. CPU only; heavy dependencies go into an optional extra in `pyproject.toml` and are imported lazily.
4. Tests in `tests/test_music.py` with `fixtures.click_track()` (tempo within 1 BPM, beats within ~15 ms,
   downbeat phase). Mark download-dependent tests `network` and `slow`.
5. `music.cut_grid()` must stay the only place that turns beat times into frames.

## 12. Swap models or add a model role

- Swap: change `llm.tagger.model` / `llm.director.model` in the config (or the `LLMCfg` defaults plus
  README and `sanjaya.example.toml`). The model id is part of every cache key, so new tags/names are
  generated automatically. Check with `sanjaya doctor` (vision smoke test per model).
- Thinking, concurrency, image size and token limits are per role in `ModelCfg`.
- New role: add a `ModelCfg` field to `LLMCfg`, use it at the call site, add it to the role loop in
  `doctor.check_llm()`, add the id to `MockLLM.__init__` defaults in `tests/mockllm.py`, and document it
  in the README model table. Keep at most one model per pipeline phase (the router holds one model).

## 13. Add a CLI command

1. `src/sanjaya/cli.py`: decorate a function with `@app.command()`, `@reel_app.command("name")` or
   `@places_app.command("name")`; its docstring is the help text. Load config/catalog via `state.cfg()`
   and `state.cat()`; reel commands resolve targets with `cli._reel_dirs()`.
2. Keep business logic in a module function so it is testable without the CLI.
3. Tests in `tests/test_cli.py` with `typer.testing.CliRunner` (call `_reset()` between invocations).
4. README workflow/commands and the data-flow table in `skills/sanjaya-dev/SKILL.md`;
   `tests/test_agent_docs.py` verifies every `sanjaya ...` command and flag mentioned in the docs.

## 14. Support a new camera, codec, colour or log profile

1. Extensions: `media.PHOTO_EXTS` / `media.VIDEO_EXTS`. Decoding of stills happens in
   `imaging.load_image()`; videos go through ffmpeg (check `doctor.DECODERS`).
2. Detection: extend `media.classify_color()` (and `media.apple_log_marker()` for container markers) to
   return the new `hdr`/`log_profile` value; bump `ingest.INGEST_VERSION` so existing assets are re-read.
3. Transform: add the kind to `ColorOverride.input`, `TimelineColor.kind`, `color._auto_kind()`,
   `color._log_lut()` (and a `ColorCfg` LUT key) and a branch in `color.transform_chain()`. Update the
   asset dict built in `render.render_video_segment()` and the Vulkan check in `reel.render_reel()` if the
   path needs libplacebo. Never bundle vendor LUTs whose licence forbids it; document where to get them.
4. Resolve: map the kind in `resolve_export._FCP_COLORSPACE` if FCPXML has a matching colour space.
5. Tests: a synthetic clip in `tests/fixtures.py` (ffmpeg can tag primaries/transfer, see the HLG clip in
   `fixtures.make_media()`), assertions in `tests/test_ingest.py`, a render through the new chain.
6. README "What gets ingested" / "Colour".

## 15. Support a new language or script

1. Captions/hook language: nothing to code; users set `collection.language`. Add a display name to
   `context.LANGUAGE_NAMES` if the code is unusual.
2. Fonts: add a `fonts.by_script` default (family name or file path) and teach `text.detect_scripts()`
   the Unicode ranges if the script is missing; complex scripts need libraqm (`text.warn_if_shaping_missing()`).
3. Tests in `tests/test_text.py` (detection, wrapping, safe zone). README font packages.

## 16. Add a place data source

1. Parse it into feature rows with the columns of the `features` table (see
   `places.parse_geojsonseq()`), give it a distinct `source` key and write it with `places._write()` so
   rebuilds are stamped and incremental.
2. Hook it into `places.ensure_places()` behind a `PlacesCfg` option. Download only public dumps by
   region/country code; never send coordinates.
3. Map new feature codes to labels in `places.KIND_LABEL` and radii in `places.landmark_radius_m`.
4. Tests in `tests/test_analyze.py` (`places.PlaceIndex.lookup()` on known points) using a fixture file;
   add it to `fixtures.geonames_tree()` if it should be served over HTTP. Credit the data licence in README.
