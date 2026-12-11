# AGENTS.md

sanjaya is a local-first Python 3.12 pipeline that organizes personal photo/video collections (trips or
events, any country or language) into a linked library with XMP sidecars and renders beat-synced 9:16
Instagram reels plus DaVinci Resolve timelines. All ML runs locally: vision/LLM calls go to a llama.cpp
router (OpenAI-compatible, default `http://127.0.0.1:8081/v1`), torch is CPU-only.

**Before changing code, read `skills/sanjaya-dev/SKILL.md`** (architecture, invariants, debugging,
extension recipes in `skills/sanjaya-dev/references/`). User docs: `README.md`.

## Commands

```bash
uv sync                          # environment (Python 3.12, CPU torch); --extra clap / --extra raw optional
uv run ruff check src tests      # lint
uv run pytest                    # tests (about a minute); -m "not slow" or -m "not network" for quick/offline runs
uv run sanjaya --help            # CLI
```

Tests need `ffmpeg`, `ffprobe` and `exiftool` on PATH; they mock the LLM server and GeoNames.

## Layout

- `src/sanjaya/`: the package (module map in the skill). Entry point `sanjaya.cli:app`.
- `tests/`: pytest suite; synthetic media in `tests/fixtures.py`, mock router in `tests/mockllm.py`.
- `skills/sanjaya-dev/`: agent skill (also linked from `.claude/skills/` and `.agents/skills/`).
- `sanjaya.example.toml`: example global config.

## Invariants (never break)

1. Original media is never modified, moved or deleted; only the workdir and the library are written.
2. Library links get separate `.xmp` sidecars only; never write into a linked file (hard links share the
   original's inode).
3. Cuts come from `music.cut_grid()` with cumulative frame rounding (max error half a frame); renders keep
   exact frame counts.
4. Nothing is hard-coded to one country, language or event type; context comes from the collection config
   and the data.
5. Every LLM call uses a pydantic schema via `response_format: json_schema`, is validated, has a
   deterministic fallback, and is cached by content hash + model id + prompt version (bump the
   `*_PROMPT_VERSION` in `src/sanjaya/prompts.py` when a prompt or schema changes).
6. Network use is limited to the configured llama-server, public dumps by country code, and model
   checkpoints. Never send media, coordinates or captions elsewhere; never scrape social media or
   download copyrighted audio.
7. Collections (one workdir + `sanjaya.toml` per trip/event) stay isolated.
8. No CUDA/ROCm dependencies; GPU work goes through llama-server and ffmpeg.

## Conventions

- Keep `uv run ruff check src tests && uv run pytest` green; add focused tests for new behaviour.
- Update `README.md`, `sanjaya.example.toml` and the skill when commands, config keys or behaviour
  change; `tests/test_agent_docs.py` fails when the docs name something that no longer exists.
- No user media, models or large binaries in git.
