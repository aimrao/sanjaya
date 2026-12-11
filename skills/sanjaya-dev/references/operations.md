# Operations runbook (Fedora target)

## Contents
- One-time setup
- Daily use
- `sanjaya doctor` checks
- Common failures
- Performance and GPU memory
- Maintenance

## One-time setup

The target is Fedora with an AMD GPU (Vulkan/VAAPI, no CUDA/ROCm). README "Fedora setup" has the full
command list; in short:

1. RPM Fusion free, then `sudo dnf swap ffmpeg-free ffmpeg --allowerasing` (Fedora's `ffmpeg-free` lacks
   libx264 and cannot decode iPhone H.264/HEVC) and `sudo dnf install mesa-va-drivers-freeworld` (VAAPI
   H.264/HEVC encode on AMD).
2. `sudo dnf install perl-Image-ExifTool libva-utils vulkan-tools google-noto-sans-fonts
   google-noto-sans-cjk-fonts libraqm` (+ `google-noto-sans-<script>-fonts` as needed, `osmium-tool`
   for OSM extracts).
3. `uv sync` in the repository (Python 3.12, CPU-only torch from the PyTorch CPU index).
   Optional: `uv sync --extra clap` (music library ranking), `uv sync --extra raw` (LibRaw for DNG).
4. Models come from the dotfiles: `ai-models` downloads the GGUF files, `ai-start` starts the llama.cpp
   router on `http://127.0.0.1:8081/v1` (`--models-max 1`), `ai-stop` stops it. sanjaya only needs the
   HTTP API; ids and URL are in `llm.*` config.
5. Copy `sanjaya.example.toml` to `~/.config/sanjaya/config.toml`; set `color.apple_log_lut` if you shoot
   Apple Log (Apple's LUT must be downloaded from Apple Developer; it cannot be bundled).
6. `sanjaya init <name> --kind trip|event -s <media dir>`, then `sanjaya -c <name> doctor`.

## Daily use

```bash
export SANJAYA_COLLECTION=<name>
ai-start                     # dotfiles: start the llama.cpp router
sanjaya doctor
sanjaya ingest && sanjaya analyze && sanjaya organize
sanjaya reel make -n 3 -m ~/Music/song.m4a --revise 1
ai-stop                      # free the GPU when done
```

Every command is incremental and safe to re-run. Interrupted runs resume: metadata batches, metrics,
tags and chapter names are stored as they complete (file hashes are stored at the end of the hashing
pass, which is the cheap part).

## `sanjaya doctor` checks

| Check | Meaning when not ok | Fix |
|---|---|---|
| `python` | not 3.12 | run through `uv run` |
| `exiftool`, `ffmpeg`, `ffprobe` | missing from PATH | `perl-Image-ExifTool`, RPM Fusion ffmpeg |
| `ffmpeg decoders` | h264/hevc/prores/aac missing | `sudo dnf swap ffmpeg-free ffmpeg --allowerasing` |
| `encoder libx264` | no x264 | RPM Fusion ffmpeg |
| `encoder h264_vaapi` / `hevc_vaapi` | no VAAPI encoders in ffmpeg | RPM Fusion ffmpeg; only needed for `--encoder vaapi` |
| `encoder dnxhd` / `prores_ks` | Resolve transcodes unavailable | RPM Fusion ffmpeg |
| `ffmpeg filters` | a required filter (xfade, lut3d, loudnorm, ...) is missing | RPM Fusion ffmpeg |
| `HDR tone mapping` | backend is `fallback` (approximate) | ffmpeg with libplacebo or zimg; `color.tonemap` forces a backend |
| `VAAPI device` / `VAAPI H.264 encode` / `VAAPI HEVC encode` | `/dev/dri/renderD128` or encode entrypoints missing | `mesa-va-drivers-freeworld`; `reel.vaapi_device` |
| `vainfo` / `Vulkan` | inspection tools missing or no Vulkan GPU | `libva-utils`, `vulkan-tools`, Mesa RADV |
| `python <module>` | dependency missing | `uv sync` |
| `CLAP (optional)` | skip: extra not installed | `uv sync --extra clap` |
| `Beat This checkpoint` | not downloaded yet | downloads on first music analysis (needs network once) |
| `libraqm (complex scripts)` | Arabic/Indic text unshaped | `sudo dnf install libraqm` |
| `font latin` / `font cjk_ja` | configured font not found | Noto packages or `fonts.*` paths |
| `Apple Log LUT` / `Apple Log 2 LUT` / `look LUT` | configured file missing | fix the path in config |
| `places data` | no country index yet | happens automatically on first analyze/organize, or `sanjaya places download` |
| `llama-server` | router not reachable | `ai-start`; check `llm.base_url` |
| `model tagger` / `model director` | id missing or no image input | `ai-models`; ids in `llm.tagger.model` / `llm.director.model`; mmproj present |
| `vision smoke tagger` / `vision smoke director` | model answered wrongly or errored | model/projector mismatch, server logs |

`sanjaya doctor --no-llm` skips the server checks; `--no-smoke` skips the vision smoke tests (they load
both models in turn).

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `hard links need the same filesystem` (LinkError) | media on another partition (e.g. Windows NTFS) | library on that partition (`organize.library`), or `--link-mode symlink` / `copy`; `reflink` on btrfs |
| exFAT/FAT library errors | no hard links/symlinks there | `--link-mode copy` |
| conflicts listed by organize | files in the library not created by sanjaya | left untouched by design; move or delete them yourself |
| tagging very slow or timing out | director/tagger swapping, low slots | run `sanjaya analyze` alone; `llm.tagger.concurrency` up to router slots; `llm.timeout_s` |
| `director planning failed` warnings, `planner: heuristic` | server down or invalid plans | `sanjaya doctor`; plan.json `validation`; the heuristic plan is still valid |
| HDR clips grey/flat | fallback tone mapping | RPM Fusion ffmpeg (libplacebo/zimg) |
| libplacebo/Vulkan errors | wrong device or VRAM full | `color.vulkan_device`, `llm.unload_before_render = true`, `color.tonemap = "zscale"` |
| VAAPI encode fails | missing freeworld driver | `mesa-va-drivers-freeworld`; or use libx264 |
| tofu boxes in text | font missing for the script | install the Noto package; set `fonts.by_script` |
| times off by hours | media without offsets and no GPS | `ingest.default_timezone` for that collection; re-run `sanjaya ingest` (time zones are recomputed every run) |
| wrong places | GPS interpolated over a long gap | lower `ingest.gps_interpolate_window_min`; check `assets.gps_source` |
| Resolve on Linux shows offline/black clips | free Resolve on Linux cannot decode H.264/HEVC/AAC | `sanjaya reel resolve --transcode dnxhr` |
| Resolve on Windows cannot find media | Linux paths in the timeline | `sanjaya reel resolve --path-map /run/media/me/Data=D:/` or Relink Media |
| Instagram sound starts off-beat | Instagram's edit differs from your file | nudge the start in the Audio tool; `reel.mp4` has the exact mix |

## Performance and GPU memory

- CPU stages (hashing, metrics, optical flow, beat tracking) scale with `ingest.workers` and
  `analyze.workers` (8 suits an 8-core/16-thread CPU). `analyze.hwaccel = "vaapi"` decodes analysis
  proxies on the GPU.
- Tagging throughput is bounded by `llm.tagger.concurrency` and the router's slots; keep the director out
  of the way while tagging (the router holds one model).
- Rendering uses `reel.render_workers` parallel ffmpeg segment jobs; `--encoder vaapi` is for fast
  previews, libx264 (`reel.crf`, `reel.preset`) for the final upload.
- With `llm.unload_before_render` sanjaya unloads router models before Vulkan/VAAPI work; `ai-stop`
  frees everything.

## Maintenance

- After `git pull`: `uv sync`, then `uv run pytest -m "not slow"` for a quick check.
- Logs: `<workdir>/logs/sanjaya-YYYYMMDD.log` (debug level, includes external commands).
- Safe to delete: `<workdir>/cache/`, `<workdir>/reels/`, the library, the shared places data
  (`~/.local/share/sanjaya/places`). Keep `catalog.sqlite` to avoid re-tagging.
- Moving media: re-run `sanjaya ingest` (content hashes keep tags; old paths are marked missing), then
  `sanjaya organize`.
- New camera/codec or model: see extending.md recipes 12 and 14.
