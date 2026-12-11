# Testing sanjaya

## Contents
- Commands and markers
- Test files
- Fixtures (`tests/conftest.py`, `tests/fixtures.py`)
- The mock llama.cpp router (`tests/mockllm.py`)
- What is not covered off the Fedora machine
- Adding tests

## Commands and markers

```bash
uv run pytest                                  # everything, about a minute (network tests skip offline)
uv run pytest -m "not slow"                    # no end-to-end renders, no downloads
uv run pytest -m "not network"                 # fully offline
uv run pytest tests/test_reel.py -k end_to_end --basetemp=/tmp/sj   # keep the rendered reels
uv run pytest -x -q tests/test_organize.py     # one area
uv run ruff check src tests
```

Markers (declared in `pyproject.toml`): `slow` (end-to-end renders, model downloads), `network` (Beat
This checkpoint, CLAP weights; they skip themselves when offline), `gpu` (needs the Fedora AMD GPU, e.g.
VAAPI; skips elsewhere). `tests/conftest.py` skips every test when ffmpeg, ffprobe or exiftool is missing.

## Test files

| File | Covers |
|---|---|
| `tests/test_ingest.py` | metadata, time zones, GPS interpolation, Live Photo pairing, screenshots, HDR/slo-mo detection, incremental re-ingest, no-GPS event |
| `tests/test_analyze.py` | metrics, shots, duplicate groups, tagging via the mock, cache hits, places download/lookup in two countries, OSM parser, LLM client retries, router unload |
| `tests/test_organize.py` | views, hard links/inodes, XMP via exiftool, idempotency, user files untouched, other link modes, cross-filesystem errors, no-GPS chapters, content-change segmentation |
| `tests/test_music.py` | DSP beats/tempo/downbeats, drops, windows, cut grid accuracy/drift/offset, caches, Beat This (network), CLAP (network, needs `--extra clap`) |
| `tests/test_reel.py` | plan validation, repair loop, Ken Burns smoothness, crop expressions, end-to-end reels (spec, loudness, cut frames, no reuse, safe zones), no-music/no-LLM event, VAAPI (gpu) |
| `tests/test_text.py` | script detection, font resolution/fallback, wrapping, safe zones |
| `tests/test_resolve_export.py` | OTIO/FCPXML structure, timecode origin, speed, markers, DNxHR transcodes, path mapping |
| `tests/test_cli.py` | `sanjaya init`, config merge, `collections`, `ingest`, `status`, `doctor` against the mock |
| `tests/test_agent_docs.py` | the agent docs (this skill, `AGENTS.md`, `README.md`) only reference paths, functions, config keys and CLI commands that exist |

## Fixtures (`tests/conftest.py`, `tests/fixtures.py`)

- `media_root` (session): `fixtures.make_media()` builds a small trip: Kyoto/Osaka/Tokyo photos and clips
  with EXIF/QuickTime times, offsets and GPS written by exiftool, a photo without GPS (interpolation), a
  naive-time photo (zone from GPS), a Live Photo pair (same stem), a burst pair, a two-shot clip, an HLG
  HEVC clip, a 120 fps clip, a Blackmagic-style clip with only a UTC `CreateDate`, three Paris items, a
  screenshot PNG and a screen recording. Expected counts in tests: 20 files, 16 with EXIF GPS.
- `event_root` (session): `fixtures.make_event_media()`, a no-GPS evening in three phases (16:00, 18:30,
  21:00) for event segmentation.
- `geonames_server` (session): serves `fixtures.geonames_tree()` (miniature `countryInfo.txt`, `JP.zip`,
  `FR.zip` and alternate names) over HTTP and records requested paths, so the real download code runs
  offline.
- `mock_llm`: a fresh `MockLLM` server per test; `mock_llm.url` is its `/v1` base URL.
- `make_config(tmp, sources, llm_url=None, geonames_url=None, **over)`: a `Config` with tiny render
  settings (270x480, 6 s, `veryfast`), the DSP beat backend, an unreachable LLM URL unless you pass one,
  places downloads only when `geonames_url` is given, and per-section overrides
  (`make_config(tmp, [root], collection={"kind": "event"})`).
- Helpers: `fixtures.photo()`, `fixtures.video()`, `fixtures.exif()`, `fixtures.click_track()` (4/4 clicks
  at a known BPM with a loud drop at `drop_bar`; returns the true beats/downbeats/drop time) and
  `fixtures.snapshot()` (sha256, size, mtime of every file under a root).

Session fixtures are shared, so tests must never modify `media_root`/`event_root`; assert
`snapshot(root) == before` instead.

## The mock llama.cpp router (`tests/mockllm.py`)

`MockLLM.start()` runs a threaded HTTP server with `/health`, `/models` and `/v1/models` (router-style
status), `/models/load`, `/models/unload` (recorded in `MockLLM.unloads`) and `/v1/chat/completions`
(requires `Authorization: Bearer local-ai`). `MockLLM.respond()` dispatches on
`response_format.json_schema.name` to `h_<SchemaName>()` and returns deterministic, schema-valid JSON:

- `h_MediaTags()` derives values from a hash of the image; video tags pick the middle of the shot.
- `h_EDLPlan()` reads `<grid>`/`<candidates>` from the prompt, fills slots with fitting clips, uses a
  flash on the drop and a crossfade into the outro. `fail_first_plan = True` makes the first answer
  invalid to exercise the repair loop (`plan_attempts` counts calls).
- `h_Critique()` returns "revise" on the first call and "ship" afterwards (`critique_calls`).
- `h_DayNames()`, `h_ConceptList()`, `h_InstagramCaption()`, `h_SmokeTest()`.

All requests are kept in `MockLLM.calls`, so tests can assert on prompts (collection context, place
hints), `chat_template_kwargs` and `response_format`. When you add a schema, add its handler.

## What is not covered off the Fedora machine

- VAAPI encoding (`test_vaapi_preview_encode`, marker `gpu`) and libplacebo/zscale tone mapping (macOS
  Homebrew ffmpeg lacks both, so the HLG clip uses the approximate `colorspace` fallback).
- The real Qwen models (prompt quality, JSON with thinking on, speed); the mock only checks plumbing.
- Real iPhone/Blackmagic files: Dolby Vision, Apple Log (`media.apple_log_marker()` is untested on real
  files), ProRAW DNG, spatial audio.
- DaVinci Resolve import of the exported timelines and markers.
- Noto fonts and libraqm shaping (tests probe whatever fonts the machine has).

## Adding tests

- Put tests next to the area (`tests/test_<area>.py`); reuse `make_config()` and the session media.
- Build new media with ffmpeg/Pillow/exiftool in `tests/fixtures.py`; never commit binaries or real media.
- Keep renders tiny (270x480, a few seconds) and mark long ones `slow`; downloads are `network` and
  must skip offline; GPU paths are `gpu`.
- Every command that touches media asserts originals are unchanged with `fixtures.snapshot()`.
- Test behaviour, not constants: e.g. cut frames from frame differences, inode equality for links,
  exiftool reading back XMP, QC results of real renders.
