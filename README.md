# sanjaya

> In the Mahabharata, Vyasa gives Sanjaya *divya drishti* (divine vision): he sees the whole Kurukshetra war
> from afar and narrates it to Dhritarashtra. This tool likewise sees all your footage and tells its story.

`sanjaya` is a local-first pipeline for personal photo/video collections: a trip, a wedding, a concert,
a weekend in one city. It runs entirely on your machine against a local llama.cpp server and:

- **organizes** media into a linked library (by day/chapter, place, theme, best) with XMP sidecars, without
  ever modifying, moving or deleting an original;
- **makes Instagram reels**: beat-synced to *your* music track (frame-exact), with smart 9:16 reframing, HDR/Log
  colour handling, hook text in the safe zones, a caption/hashtags sheet, an AI critique/revise loop and a
  DaVinci Resolve timeline that points at the original media.

Nothing is tied to one country or language: places are detected offline from GPS, prompts get the collection's
own context (kind, title, people, tone, caption language), and text overlays pick fonts per script.

## Architecture

```mermaid
flowchart LR
  src[(Originals: HEIC/JPEG/PNG/DNG,<br/>MOV HEVC/ProRes, HDR/Log)] --> ingest
  ingest[ingest<br/>exiftool + ffprobe<br/>tz / GPS / Live Photos] --> cat[(SQLite catalog<br/>keyed by content hash)]
  cat --> analyze[analyze<br/>sharpness, exposure, pHash,<br/>shots, optical flow,<br/>contact sheets]
  analyze -- tagger model --> llm{{llama-server router<br/>:8081/v1}}
  cat --> places[places<br/>offline GeoNames / OSM]
  cat --> organize[organize<br/>chapters + names,<br/>links + XMP]
  organize -- director --> llm
  cat --> reel[reel plan<br/>concepts, music, cut grid,<br/>shortlist, EDL]
  music[(your music)] --> beats[Beat This + energy/drop] --> reel
  reel -- director --> llm
  reel --> render[render<br/>ffmpeg segments, Ken Burns,<br/>tone mapping, text, loudness]
  render --> qc[QC + vision critique<br/>revise loop]
  qc -- director --> llm
  render --> out[reel.mp4, reel_nomusic.mp4,<br/>cover.jpg, instagram.txt,<br/>Resolve OTIO/FCPXML]
```

| Module | Role |
|---|---|
| `ingest.py`, `media.py` | scan, hash (BLAKE2b), exiftool/ffprobe metadata, time zones, GPS interpolation, Live Photo pairing, screenshot/screen-recording exclusion, HDR/Dolby Vision/Apple Log detection |
| `analyze.py`, `imaging.py` | photo proxies + metrics, video proxies, PySceneDetect shots, Farneback motion/shake, usable windows, contact sheets, burst/duplicate groups, schema-constrained vision tagging |
| `places.py` | offline country detection (time-zone polygons), per-country GeoNames dumps, optional `osmium` extracts, KD-tree reverse geocoding |
| `events.py`, `organize.py` | trip → day → chapter segmentation (time, distance, content change), director naming, link views + XMP sidecars + manifest |
| `music.py`, `clap.py` | beats/downbeats (Beat This, DSP fallback), energy/drop detection, start window, frame-exact cut grid; optional CLAP track ranking |
| `shortlist.py`, `concepts.py`, `planner.py` | diversity-aware candidates, director concepts, director EDL with validation, repair and a heuristic fallback |
| `render.py`, `motion.py`, `color.py`, `text.py` | lossless exact-frame segments, subpixel Ken Burns, smoothed reframing, tone mapping/LUTs, script-aware text |
| `qc.py`, `critique.py`, `caption.py`, `reel.py` | deterministic QC, vision critique, captions, orchestration |
| `resolve_export.py` | OTIO + FCPXML 1.10 timelines, marker script, optional DNxHR/ProRes transcodes |

## Fedora setup

Target: Fedora with an AMD GPU (the author's RX 9070 XT + Ryzen 7 5800X3D). There is no CUDA/ROCm here:
all GPU ML goes through llama-server (Vulkan); PyTorch is used CPU-only for beat tracking (and optional CLAP).

```bash
# RPM Fusion (free) for real ffmpeg (libx264, h264/hevc decoders, libplacebo, zimg) and VAAPI H.264/HEVC encode
sudo dnf install https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm
sudo dnf swap ffmpeg-free ffmpeg --allowerasing      # Fedora's ffmpeg-free cannot decode iPhone H.264/HEVC
sudo dnf install mesa-va-drivers-freeworld libva-utils vulkan-tools
sudo dnf install perl-Image-ExifTool                 # exiftool
sudo dnf install google-noto-sans-fonts google-noto-sans-cjk-fonts libraqm
# more scripts as needed: google-noto-sans-thai-fonts google-noto-sans-devanagari-fonts
#   google-noto-sans-arabic-fonts google-noto-sans-hebrew-fonts (pattern: google-noto-sans-<script>-fonts)
sudo dnf install osmium-tool                         # optional, for OpenStreetMap landmark extracts

curl -LsSf https://astral.sh/uv/install.sh | sh      # or: sudo dnf install uv
git clone git@github.com:aimrao/sanjaya.git && cd sanjaya
uv sync                       # Python 3.12, CPU-only torch from the PyTorch CPU index (no CUDA wheels)
uv sync --extra clap          # optional: CLAP music-library ranking (transformers)
uv sync --extra raw           # optional: LibRaw decoding of ProRAW DNG (else the embedded preview is used)
uv run sanjaya --help
```

The first `uv sync` resolves the lock against the PyTorch CPU index and can take several minutes. The first
beat analysis downloads the Beat This checkpoint (~78 MB) into the torch hub cache.

## Local models (from the dotfiles)

The LLM server comes from the dotfiles: `ai-models` downloads the GGUF weights and projectors (`ai-models
tagger`, `ai-models director`), `ai-start` starts the llama.cpp router (Vulkan) on `http://127.0.0.1:8081/v1`
with `--models-max 1`, and `ai-stop` stops it. sanjaya only uses the HTTP API:

| Role | Default model id | Used for |
|---|---|---|
| tagger | `Qwen3.5-9B-UD-Q4_K_XL` | bulk vision tagging (thinking off, 4 parallel slots) |
| director | `Qwen3.6-35B-A3B-Q4_K_M` | chapter names, reel concepts, edit plans, critique, captions |

All calls use grammar-constrained JSON (`response_format: json_schema`) validated with pydantic, retries with
backoff, and `chat_template_kwargs.enable_thinking`. The router swaps models automatically when a request names
another model; each sanjaya step uses one model (`analyze` the tagger, everything after it the director), so
a command triggers at most one swap. Before Vulkan/VAAPI-heavy rendering sanjaya (optionally) calls
`POST /models/unload` to free VRAM. Base URL, API key, model ids and concurrency are configurable.
`sanjaya doctor` checks reachability, that both ids exist with image input, and runs a vision smoke test per model.

## Collections and configuration

Each trip or event is a **collection**: its own workdir (catalog, caches, reels, logs) and `sanjaya.toml`.
Shared settings (LLM, fonts, LUTs, render quality) live in `~/.config/sanjaya/config.toml` (copy
[`sanjaya.example.toml`](sanjaya.example.toml)).

```bash
sanjaya init japan-2025 --kind trip --title "Japan, spring 2025" -s /mnt/media/Japan2025 --language en
sanjaya init asha-rohan --kind event --title "Asha & Rohan's wedding" -s ~/Pictures/wedding \
    --person Asha --person Rohan --tone "joyful and heartfelt" --language hi
sanjaya collections
export SANJAYA_COLLECTION=japan-2025      # or pass -c japan-2025 to every command
```

Collections live under `~/sanjaya/collections/<name>` (`SANJAYA_HOME` to move them); the default library is
`~/Pictures/sanjaya/<name>`. Without `-c`/`SANJAYA_COLLECTION`, sanjaya uses `./sanjaya.toml` if present,
otherwise a collection called `default`. The `[collection]` section (title, kind, destination, people, tone, language,
notes, seed hashtags) is injected into every director prompt together with what the data shows (countries,
cities, landmarks, dates). Hook text, captions and hashtags are written in the collection language.

## End-to-end workflow

```bash
sanjaya doctor                     # tools, codecs, VAAPI/Vulkan, fonts, models, vision smoke tests
sanjaya ingest                     # incremental; re-run any time new media appears
sanjaya analyze                    # pre-filters, shots, motion, tagging (cached by hash + model + prompt version)
sanjaya organize --dry-run         # preview; then without --dry-run
sanjaya reel make -n 3 -m ~/Music/track1.mp3 -m ~/Music/track2.m4a --revise 1
sanjaya caption latest             # regenerate captions only
sanjaya reel resolve latest --transcode dnxhr
```

`reel make` = `reel plan` (concepts, music windows, grids, shortlists, EDLs) → `reel render` → QC → `reel critique`
(→ re-plan with the critique and re-render, at most `--revise N` times, keeping the best) → caption → Resolve
export. Each step is also a separate command working on a reel or run directory (default: the latest run).
`--theme "night markets" --theme "quiet temples"` fixes the concepts; otherwise the director proposes them from
the footage statistics. No clip (or near-duplicate group) is reused across the reels of a run.

Reels land in `~/sanjaya/collections/<name>/reels/<YYYYmmdd-HHMMSS>/<NN-title>/`. Without a running
llama-server, `sanjaya analyze --no-tag`, `sanjaya organize --no-llm` and `sanjaya reel make --no-llm` still work
(heuristic chapter names, concepts and edit plans, simple captions); tags and director output make the results
much better.

| Command | What it does |
|---|---|
| `sanjaya init NAME` / `sanjaya collections` | create / list collections |
| `sanjaya doctor` | check tools, codecs, GPU paths, fonts, places data, models (`--no-llm`, `--no-smoke`) |
| `sanjaya ingest` | scan sources, hash, read metadata, resolve time zones/GPS/Live Photos |
| `sanjaya analyze` | quality metrics, shots, motion, duplicates, vision tags (`--retag`, `--only photos`) |
| `sanjaya organize` | chapters, names and the linked library (`--dry-run`, `--link-mode`) |
| `sanjaya places detect` / `sanjaya places download` / `sanjaya places osm FILE` | offline place data |
| `sanjaya reel plan` / `sanjaya reel render` / `sanjaya reel critique` | the reel steps one by one |
| `sanjaya reel make` | all reel steps plus captions and the Resolve export |
| `sanjaya reel resolve` | (re)export the Resolve timeline (`--transcode`, `--path-map`) |
| `sanjaya caption` | (re)write `caption.json` and `instagram.txt` |
| `sanjaya status` | catalog statistics |

### What gets ingested

- iPhone HEIC/HEIF/JPEG/PNG/ProRAW DNG, MOV (HEVC/H.264, 10-bit HLG/Dolby Vision, slo-mo up to 240 fps),
  Blackmagic Camera app clips (ProRes/HEVC/H.264, Apple Log).
- Capture time: `OffsetTimeOriginal`/`OffsetTime`, QuickTime `Keys:CreationDate` offsets, GPS time stamps and
  QuickTime UTC `CreateDate`; missing zones come from the item's own GPS (`timezonefinder`, offline), then
  time-adjacent items, then `ingest.default_timezone` or the system zone.
- Missing GPS is interpolated from geotagged neighbours within `ingest.gps_interpolate_window_min` (and marked
  as interpolated in the catalog and the XMP).
- Live Photos (ContentIdentifier, else same name + time) become one asset; the motion clip is a companion and a
  potential micro-clip. Screenshots and screen recordings are excluded from organizing and reels.
- Apple Log is detected from the `logs` box in the MOV sample description (`com.apple.rec2020.apple-log`,
  Apple Log 2 `com.apple.apple-wide-gamut.apple-log`), which exiftool/ffprobe do not expose.

## The organized library

```
~/Pictures/sanjaya/japan-2025/
  By Day/Day 03 · 2025-04-07 · Kyoto – Fushimi Inari at dawn/01 · 06.12 · Fushimi Inari at dawn/
      2025-04-07 06.12.30 IMG_0001.HEIC  (+ IMG_0001.HEIC.xmp, + the Live Photo .MOV)
  By Place/Kyoto/Fushimi Inari Taisha/...
  By Theme/Sacred Places/...
  Best/...
  Timeline/01 · 16.00 · Vows under the arch/...   (events without day chapters)
```

- **Link modes** (`--link-mode`): `hardlink` (default), `reflink` (copy-on-write clone: a great choice on
  Fedora's default btrfs — no extra space, and edits do *not* touch the original), `symlink`, `copy`.
- **Hard links share the inode with the original: editing a linked file in place edits the original.** sanjaya
  never writes into linked files; XMP sidecars are separate files written atomically next to the links
  (`IMG.HEIC.xmp`; `organize.xmp_naming = "base"` for `IMG.xmp`). Use reflink/copy if you edit in the library.
- Hard links need the library and the originals on the same filesystem. If your media is on the Windows NTFS
  partition, put the library on that partition too (ntfs3 supports hard links) or use `symlink`/`copy`;
  sanjaya detects cross-filesystem and exFAT/FAT cases before touching anything.
- Re-runs are idempotent (`.sanjaya/manifest.json`); sanjaya only removes entries it created and never touches
  files you put in the library. Tests verify originals stay byte-identical (and keep their mtimes) after every
  command.
- XMP contains keywords (`dc:subject`), hierarchical subjects (`lr:hierarchicalSubject`, digiKam tags),
  caption, rating, city/state/country/location and GPS. digiKam, darktable and Lightroom read them.

### Places (offline)

Countries are detected from GPS without network access (time-zone polygons → ISO code via tzdata). For each
detected country sanjaya downloads the public GeoNames dump (`XX.zip`, landmarks such as temples, churches,
castles, museums, parks, viewpoints) plus alternate names, so landmarks get English and local-language names
(e.g. *Fushimi Inari Taisha* / 伏見稲荷大社). Only country codes appear in the URLs; your coordinates never leave
the machine. Data is cached once for all collections in `~/.local/share/sanjaya/places`. Options:
`places.countries` override, `places.cities500 = true`, and OpenStreetMap extracts from Geofabrik
(`sanjaya places osm japan-latest.osm.pbf`, filtered with `osmium`). Place data © GeoNames (CC BY 4.0),
© OpenStreetMap contributors (ODbL).

### Events without GPS

Weddings, concerts, birthdays: chapters come from time gaps, and inside a long sequence from changes in what
the tags/visuals show (e.g. ceremony → dinner → dancing). Day chapters are automatic for multi-day trips and
off for events (`organize.day_chapters = "on"|"off"|"auto"`). Place labels in reels are only used when they
help (the director decides per concept; `reel.place_labels = false` turns them off).

## Reels

- **Music**: bring your own files (`--music`, or `music.library` ranked per concept with CLAP (`laion/larger_clap_music_and_speech`; the music-only checkpoint ships untrained projection heads) when installed —
  distinct tracks per reel preferred). Beat This (CPU) gives beats and downbeats; energy and novelty find the
  drop. The start window is snapped to a downbeat with the drop at ~40 %; the cut grid follows the sections
  (intro/build/drop/outro). Without a track, a virtual 120 BPM grid is used and the director suggests songs
  (labelled as possibly outdated).
- **Exact sync**: cut times come from beat timestamps relative to the music start and are quantised with
  cumulative rounding from absolute times, so there is no drift; `qc.json` reports the max cut-to-beat error
  (≤ half a frame). `reel.cut_offset_ms` shifts all cuts.
- **Edit**: strongest hook first with hook text for ~1.5 s, hero shot on the drop, slow motion only from
  high-fps clips (e.g. 120/240 fps at 0.5×/0.25×), mostly hard cuts, whip/zoom/flash accents at section changes,
  crossfades only in calm sections. Photos get smooth subpixel Ken Burns toward the subject; video is reframed to
  9:16 following the tagger's subject position and saliency/faces, smoothed.
- **Colour**: HLG/PQ/Dolby Vision are tone-mapped to SDR BT.709 with `libplacebo` (Vulkan) or `zscale`+`tonemap`.
  Apple Log uses a `.cube` LUT (`color.apple_log_lut`, per camera/folder overrides in `[[color.overrides]]`);
  an optional global look LUT is supported.
- **Master**: 1080×1920, 30 fps CFR (`--fps 60` optional), H.264 High yuv420p tagged BT.709, x264 CRF 17 slow,
  AAC 48 kHz, `+faststart`, music at −14 LUFS / −1 dBTP with short fades. `--encoder vaapi` uses
  `h264_vaapi`/`hevc_vaapi` on `/dev/dri/renderD128` for fast previews.
- **Outputs** per reel: `reel.mp4`, `reel_nomusic.mp4`, `cover.jpg`, `instagram.txt`, `caption.json`,
  `plan.json` (concept, music window, cut grid, candidates, EDL), `timeline.json`, `edl.json`, `beats.json`,
  `qc.json`, `loudness.json`, `resolve/`, and after a critique `critique.json` plus `contact_*.jpg`.

### Apple Log LUT

Apple's official Apple Log → Rec.709 LUTs are distributed by Apple Developer (Downloads → search "Apple Log
profile", Apple ID sign-in required). There is no public licence that allows redistribution, so sanjaya does not
bundle them: download the zip and set `color.apple_log_lut` (and `apple_log2_lut` for Apple Log 2 footage).
Without it, sanjaya generates an *approximate* transform from the published Apple Log curve and warns.

### Instagram trending-audio workflow

No local tool can fetch Instagram's trending audio, and sanjaya never scrapes Instagram/TikTok or downloads
copyrighted audio. Instead:

1. Pick the trending sound in Instagram and get the same song as a file you own/licensed.
2. `sanjaya reel make -m song.m4a`. `instagram.txt` says e.g. **"Set Instagram audio start to 00:42"**:
   with `reel.ig_start_quantum_s = 1` the audio start lands on a whole second; the song's first downbeat
   follows within that second and every cut after the hook lands on a beat.
3. Upload `reel_nomusic.mp4`, add the sound in the Audio tool, and set its start to that time. Instagram's
   version can differ from your file (edit, intro length), so check the first cut. `reel.mp4` (music baked in) is
   always frame-exact.

## DaVinci Resolve workflow

`resolve/` holds an OTIO timeline (Resolve 18.5+: File → Import → Timeline) and FCPXML 1.10, both referencing the
**original** media with in/out points (so you can re-grade from the original HDR/Log), the music track, beat/
section markers, and `resolve_add_markers.py` (marker import from OTIO/FCPXML is not documented by Blackmagic; run
the script from Workspace → Console or the Scripts menu to add them via the scripting API). Set the project frame
rate before importing. Ken Burns moves and 9:16 reframing are not exported; reframe in Resolve.

- **Free Resolve on Linux cannot decode H.264/H.265 (Studio only) or AAC.** Use
  `sanjaya reel resolve --transcode dnxhr` (DNxHR HQX 10-bit) or `prores` (ProRes 422 HQ): only the used
  ranges ± handles are transcoded with PCM audio and the original colour tags (no tone mapping), and the music
  becomes WAV.
- **Free Resolve on Windows** decodes 8/10-bit HEVC through Windows' HEVC Video Extensions and AAC, so on the
  Windows boot you can reference the originals directly. Paths differ between the OSes: relink (Relink Media /
  Change Source Folder) or export a Windows variant with `--path-map /run/media/me/Data=D:/`.

## Privacy and network use

Everything runs locally. Network access is limited to: model downloads (dotfiles), the Beat This checkpoint
(first use), CLAP weights (optional), and public GeoNames/OSM dumps requested by country code. No media,
coordinates, captions or prompts are sent anywhere except your own llama-server.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `doctor`: missing h264/hevc decoders, no libx264 | `sudo dnf swap ffmpeg-free ffmpeg --allowerasing` (RPM Fusion) |
| VAAPI encode fails / no `VAEntrypointEncSlice` | `sudo dnf install mesa-va-drivers-freeworld`; check `vainfo` |
| HDR clips look flat / washed out | install RPM Fusion ffmpeg (libplacebo/zimg); `doctor` shows the tone-map backend |
| libplacebo errors about Vulkan | set `color.vulkan_device`, or `color.tonemap = "zscale"` |
| Out of VRAM while rendering with models loaded | keep `llm.unload_before_render = true` or run `ai-stop` |
| `llama-server not reachable` | `ai-start`; check `llm.base_url`; `curl http://127.0.0.1:8081/health` |
| tagging slow | raise `llm.tagger.concurrency` up to the router's slots; `analyze --only photos` first |
| tofu boxes / wrong glyphs in text | install the Noto font for that script; set `[fonts]`; `libraqm` for Arabic/Indic shaping |
| `hard links need the same filesystem` | library on the media partition, or `--link-mode symlink/copy` (reflink on btrfs) |
| Instagram sound starts off-beat | Instagram's edit differs from your file: nudge the start in the Audio tool |
| Apple Log footage looks wrong | set `color.apple_log_lut` to Apple's official LUT or add a `[[color.overrides]]` entry |

## Development

```bash
uv sync && uv run ruff check src tests && uv run pytest            # full suite (about a minute)
uv run pytest -m "not slow"                                         # skip end-to-end renders
uv run pytest -m "not network"                                      # fully offline (no checkpoint downloads)
```

The full suite includes `network` tests that download the Beat This checkpoint once (and CLAP weights when
`--extra clap` is installed); they skip themselves when offline.

Tests build synthetic media with ffmpeg/Pillow/exiftool (JPEG/HEIC/MOV with fake EXIF/GPS in two countries,
an HLG clip, a 120 fps clip, Live Photo pairs, screenshots, a no-GPS event, a click track with a known BPM and
drop), mock the llama.cpp router (OpenAI API + `/models` endpoints) and a GeoNames mirror, render reels end to end
at low resolution with libx264 and assert originals are unchanged. Only VAAPI/libplacebo paths need the Fedora
GPU and are skipped elsewhere. No user media, models or large binaries are committed.

## Contributing / for AI agents

Coding agents (Claude Code, Codex, GitHub Copilot, Cursor, Gemini CLI, ...) should start with
[`AGENTS.md`](AGENTS.md) and the project skill [`skills/sanjaya-dev/SKILL.md`](skills/sanjaya-dev/SKILL.md):
architecture, the non-negotiable invariants (originals untouched, sidecars only, frame-exact cuts, nothing
hard-coded to one country or language, schema-validated and cached LLM calls, limited network use), how to
debug a bad reel, and step-by-step recipes for extending the code (`skills/sanjaya-dev/references/`). The skill
follows the open [Agent Skills](https://agentskills.io) format and is linked into `.claude/skills/` (Claude
Code, Copilot) and `.agents/skills/` (Codex, Copilot); `CLAUDE.md` imports `AGENTS.md`.

Humans: same rules. Keep `uv run ruff check src tests && uv run pytest` green, add focused tests, and update
this README, `sanjaya.example.toml` and the skill when commands, config keys or behaviour change
(`tests/test_agent_docs.py` fails if the docs mention something that no longer exists).
