"""Reel orchestration: plan -> render -> QC -> critique (-> revise) -> caption -> Resolve export."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from . import color as colormod
from .catalog import Catalog
from .config import Config
from .context import CollectionContext, build_context
from .llm import LLMClient, LLMError
from .planner import plan_edit
from .render import render_timeline, transition_frames
from .schemas import Critique, EDLPlan, ReelConcept
from .shortlist import Candidate, build_candidates, shortlist
from .timeline import Timeline, TimelineBeat, TimelineClip, TimelineColor, TimelineMusic, TimelineSection
from .util import log, read_json, safe_name, write_json

AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".wav", ".flac", ".ogg", ".opus", ".aiff", ".aif"}


# ------------------------------------------------------------------------------------------
# Music selection
# ------------------------------------------------------------------------------------------
def library_tracks(cfg: Config) -> list[Path]:
    lib = cfg.music.library
    if not lib or not Path(lib).exists():
        return []
    return sorted(p for p in Path(lib).rglob("*") if p.suffix.lower() in AUDIO_EXTS)


def assign_music(cfg: Config, concepts: list[ReelConcept], music: list[Path]) -> list[Path | None]:
    tracks = list(dict.fromkeys([*music, *library_tracks(cfg)]))
    if not tracks:
        return [None] * len(concepts)
    if len(tracks) > 1:
        try:
            from .clap import assign_tracks, clap_available, rank_tracks

            if clap_available():
                texts = [f"{c.music_vibe}. {c.theme}. mood: {', '.join(c.mood)}; energy {c.energy}" for c in concepts]
                idx = assign_tracks(rank_tracks(texts, tracks, cfg))
                return [tracks[i] for i in idx]
        except Exception as e:  # noqa: BLE001
            log.info("CLAP ranking unavailable (%s); assigning tracks in order", e)
    return [tracks[i % len(tracks)] for i in range(len(concepts))]


def virtual_window(duration_s: float, bpm: float = 120.0):
    """A synthetic 4/4 grid when no music is supplied (the user attaches a sound in Instagram)."""
    from .music import MusicWindow

    beat = 60.0 / bpm
    beats = [(round(i * beat, 6), i % 4 == 0) for i in range(int(duration_s / beat) + 1) if i * beat < duration_s]
    bar = 4 * beat
    n_bars = int(duration_s / bar)
    drop = round(max(1, round(n_bars * 0.4)) * bar, 6)
    outro = max(drop + bar, (n_bars - 1) * bar)
    sections = [("intro", 0.0, min(bar, drop)), ("build", min(bar, drop), drop), ("drop", drop, outro),
                ("outro", outro, duration_s)]
    sections = [s for s in sections if s[2] - s[1] > 1e-6]
    return MusicWindow(audio_start_s=0.0, first_downbeat_s=0.0, duration_s=duration_s, drop_s=drop,
                       sections=sections, beats=beats, bpm=bpm)


# ------------------------------------------------------------------------------------------
# Planning
# ------------------------------------------------------------------------------------------
def _llm(cfg: Config, use_llm: bool, client: LLMClient | None) -> LLMClient | None:
    if not use_llm:
        return None
    client = client or LLMClient(cfg.llm)
    if not client.health():
        log.warning("llama-server not reachable at %s; using heuristic planning", cfg.llm.base_url)
        return None
    return client


def plan_reels(cfg: Config, cat: Catalog, *, count: int | None = None, themes: list[str] = (),
               music: list[Path] = (), duration: float | None = None, use_llm: bool = True,
               client: LLMClient | None = None, run_name: str | None = None) -> list[Path]:
    from .concepts import propose_concepts
    from .music import analyze_music, choose_window, cut_grid

    count = count or (len(themes) or cfg.reel.count)
    duration = duration or cfg.reel.duration_s
    client = _llm(cfg, use_llm, client)
    ctx = build_context(cfg, cat)
    cands_all = build_candidates(cfg, cat)
    if len(cands_all) < 4:
        raise ValueError(f"only {len(cands_all)} usable clips; run `sanjaya analyze` first")
    concepts = propose_concepts(cfg, cat, ctx, cands_all, count, list(themes), client)
    tracks = assign_music(cfg, concepts, [Path(m) for m in music])
    run_dir = cfg.reels_dir / (run_name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    used_groups: set[str] = set()
    used_windows: dict[str, list[tuple[float, float]]] = {}
    out = []
    for i, (concept, track) in enumerate(zip(concepts, tracks, strict=True)):
        analysis = None
        if track is not None:
            analysis = analyze_music(track, cfg)
            excl = used_windows.get(str(track), [])
            win = choose_window(analysis, duration, cfg.reel.ig_start_quantum_s, exclude=excl)
            used_windows.setdefault(str(track), []).append((win.audio_start_s, win.audio_start_s + win.duration_s))
        else:
            win = virtual_window(duration)
        grid = cut_grid(win, cfg.reel.fps, cut_offset_ms=cfg.reel.cut_offset_ms, min_slot_s=cfg.reel.min_slot_s)
        gj = grid.to_json()
        motion_slots = sum(1 for s in gj["slots"] if s["section"] == "drop" or s.get("energy", 0) >= 0.6)
        sl = shortlist(cands_all, len(gj["slots"]), factor=cfg.reel.shortlist_factor, keywords=concept.keywords,
                       scenes=list(concept.scene_types), used_groups=used_groups, min_quality=cfg.reel.min_quality,
                       motion_slots=motion_slots)
        if len(sl) < len(gj["slots"]):
            log.warning("reel %d: only %d unused clips for %d slots; stopping", i + 1, len(sl), len(gj["slots"]))
            break
        plan, val, source = plan_edit(cfg, ctx, concept, gj, sl, client)
        cmap = {c.id: c for c in sl}
        used_groups |= {cmap[s.clip].group for s in plan.slots}
        reel_dir = run_dir / f"{i + 1:02d}-{safe_name(concept.title, 40).replace(' ', '-').lower()}"
        reel_dir.mkdir(parents=True, exist_ok=True)
        data = {
            "version": 1, "concept": concept.model_dump(), "context": asdict(ctx),
            "music": ({"path": str(Path(track).resolve()), "title": Path(track).stem, "bpm": analysis.bpm,
                       "backend": analysis.backend} if track else None),
            "window": asdict(win), "grid": gj, "candidates": [c.to_dict() for c in sl],
            "edl": plan.model_dump(), "planner": source,
            "validation": {"errors": val.errors, "warnings": val.warnings}, "revision": 0,
        }
        write_json(reel_dir / "plan.json", data)
        log.info("planned %s (%s planner, %d slots, %d warnings)", reel_dir.name, source, len(plan.slots),
                 len(val.warnings))
        out.append(reel_dir)
    write_json(run_dir / "run.json", {"reels": [p.name for p in out], "used_groups": sorted(used_groups)})
    return out


# ------------------------------------------------------------------------------------------
# Timeline
# ------------------------------------------------------------------------------------------
def build_timeline(cfg: Config, cat: Catalog, data: dict) -> Timeline:
    from .motion import crop_path

    fps = data["grid"]["fps"]
    cands = {c["id"]: Candidate.from_dict(c) for c in data["candidates"]}
    edl = EDLPlan.model_validate(data["edl"])
    gslots = data["grid"]["slots"]
    clips = []
    for s, g in zip(edl.slots, gslots, strict=True):
        c = cands[s.clip]
        a = cat.asset(c.hash) or {}
        frames = g["frames"]
        it = colormod.input_transform(a, cfg.color, cfg.cache_dir) if c.kind == "video" else None
        crop = [[0.0, c.subject_x]]
        if c.kind == "video":
            track = []
            for sh in cat.shots(c.hash):
                if sh["idx"] == c.shot:
                    track = json.loads(sh["json"] or "{}").get("track") or []
            tag_x = c.subject_x if c.caption else None
            crop = crop_path(track, tag_x, s.in_s, s.in_s + frames / fps * s.speed, s.speed)
        clips.append(TimelineClip(
            slot=s.slot, start_frame=g["start_frame"], frames=frames, kind=c.kind, source=c.path, asset_hash=c.hash,
            source_in_s=s.in_s, source_out_s=round(s.in_s + frames / fps * s.speed, 6), speed=s.speed,
            source_fps=a.get("fps"), source_duration_s=a.get("duration"), source_width=a.get("width") or c.width,
            source_height=a.get("height") or c.height, timecode=a.get("timecode"),
            color=TimelineColor(kind=it.kind if it else "sdr", lut=str(it.lut) if it and it.lut else None),
            motion=s.motion, crop_x=crop, transition_in=s.transition_in,
            transition_frames=transition_frames(s.transition_in, fps), label=s.label,
            hook_text=edl.hook_text if s.slot == 0 else "", caption=c.caption,
        ))
    win = data["window"]
    music = None
    if data.get("music"):
        m = data["music"]
        music = TimelineMusic(path=m["path"], title=m.get("title", ""), start_s=win["audio_start_s"],
                              duration_s=data["grid"]["total_frames"] / fps, bpm=m.get("bpm"),
                              first_downbeat_s=win.get("first_downbeat_s"))
    return Timeline(
        title=edl.title, fps=fps, width=cfg.reel.width, height=cfg.reel.height,
        total_frames=data["grid"]["total_frames"], music=music,
        beats=[TimelineBeat(t=t, frame=round(t * fps), downbeat=bool(d)) for t, d in win["beats"]],
        sections=[TimelineSection(name=n, start_s=a, end_s=b) for n, a, b in win["sections"]],
        clips=clips, hook_text=edl.hook_text, max_cut_error_s=data["grid"]["max_error_s"],
    )


# ------------------------------------------------------------------------------------------
# Render / critique / caption / export
# ------------------------------------------------------------------------------------------
def render_reel(cfg: Config, cat: Catalog, reel_dir: Path, *, encoder: str | None = None,
                unload: bool | None = None, keep_work: bool = False) -> dict:
    from .qc import run_qc

    data = read_json(reel_dir / "plan.json")
    tl = build_timeline(cfg, cat, data)
    vulkan = any(c.color.kind in ("hlg", "pq") for c in tl.clips) and colormod.tonemap_backend(cfg.color) == "libplacebo"
    if (cfg.llm.unload_before_render if unload is None else unload) and (vulkan or (encoder or cfg.reel.encoder) == "vaapi"):
        try:
            LLMClient(cfg.llm).unload_all()
        except Exception as e:  # noqa: BLE001
            log.info("could not unload LLM models: %s", e)
    res = render_timeline(tl, reel_dir, cfg, encoder=encoder, keep_work=keep_work, hero_slot=data["edl"]["hero_slot"])
    tl.save(reel_dir / "timeline.json")
    write_json(reel_dir / "edl.json", data["edl"])
    write_json(reel_dir / "beats.json", {"bpm": (data.get("music") or {}).get("bpm"), "fps": tl.fps,
                                         "audio_start_s": data["window"]["audio_start_s"],
                                         "beats": [b.model_dump() for b in tl.beats],
                                         "sections": [s.model_dump() for s in tl.sections],
                                         "cuts": [{"slot": c.slot, "frame": c.start_frame} for c in tl.clips],
                                         "cut_times_s": data["grid"].get("cut_times_s"),
                                         "max_cut_error_s": tl.max_cut_error_s})
    qc = run_qc(reel_dir, tl, cfg, res.text_boxes)
    write_json(reel_dir / "qc.json", qc)
    if not keep_work:
        shutil.rmtree(reel_dir / "work" / "frames", ignore_errors=True)
    lvl = log.info if qc["passed"] else log.warning
    lvl("rendered %s: QC %s, max cut error %.2f ms", reel_dir.name, "passed" if qc["passed"] else qc["issues"],
        tl.max_cut_error_s * 1000)
    return qc


def critique_reel(cfg: Config, cat: Catalog, reel_dir: Path, client: LLMClient | None = None) -> Critique:
    from .critique import critique

    data = read_json(reel_dir / "plan.json")
    tl = Timeline.load(reel_dir / "timeline.json")
    qc = read_json(reel_dir / "qc.json") if (reel_dir / "qc.json").exists() else {}
    ctx = CollectionContext(**data["context"]) if data.get("context") else build_context(cfg, cat)
    crit = critique(cfg, ctx, reel_dir, tl, data, qc, client or LLMClient(cfg.llm))
    write_json(reel_dir / "critique.json", crit.model_dump())
    return crit


def replan_with_feedback(cfg: Config, cat: Catalog, reel_dir: Path, feedback: str, client: LLMClient) -> None:
    data = read_json(reel_dir / "plan.json")
    ctx = CollectionContext(**data["context"])
    cands = [Candidate.from_dict(c) for c in data["candidates"]]
    concept = ReelConcept.model_validate(data["concept"])
    plan, val, source = plan_edit(cfg, ctx, concept, data["grid"], cands, client, feedback=feedback)
    data.update({"edl": plan.model_dump(), "planner": source, "revision": data.get("revision", 0) + 1,
                 "validation": {"errors": val.errors, "warnings": val.warnings}, "feedback": feedback})
    write_json(reel_dir / "plan.json", data)


def caption_reel(cfg: Config, cat: Catalog, reel_dir: Path, client: LLMClient | None = None,
                 use_llm: bool = True) -> Path:
    from .caption import generate_caption, write_instagram_txt

    data = read_json(reel_dir / "plan.json")
    ctx = CollectionContext(**data["context"]) if data.get("context") else build_context(cfg, cat)
    cap = generate_caption(cfg, cat, ctx, data, _llm(cfg, use_llm, client))
    write_json(reel_dir / "caption.json", cap.model_dump())
    return write_instagram_txt(reel_dir, cap, data)


def export_resolve_reel(cfg: Config, reel_dir: Path) -> list[Path]:
    from .resolve_export import export_resolve

    tl = Timeline.load(reel_dir / "timeline.json")
    return export_resolve(tl, reel_dir / "resolve", cfg)


def make_reels(cfg: Config, cat: Catalog, *, count: int | None = None, themes: list[str] = (),
               music: list[Path] = (), duration: float | None = None, revise: int = 0, encoder: str | None = None,
               use_llm: bool = True, resolve: bool = True, client: LLMClient | None = None) -> list[Path]:
    client = _llm(cfg, use_llm, client)
    dirs = plan_reels(cfg, cat, count=count, themes=themes, music=music, duration=duration, use_llm=client is not None,
                      client=client)
    for d in dirs:
        qc = render_reel(cfg, cat, d, encoder=encoder)
        if client is not None:
            try:
                best = _critique_loop(cfg, cat, d, client, revise, encoder, qc)
                log.info("%s: critique %s", d.name, best)
            except LLMError as e:
                log.warning("critique failed for %s: %s", d.name, e)
    for d in dirs:
        caption_reel(cfg, cat, d, client, use_llm=client is not None)
        if resolve:
            try:
                export_resolve_reel(cfg, d)
            except Exception as e:  # noqa: BLE001
                log.warning("Resolve export failed for %s: %s", d.name, e)
    return dirs


def _critique_loop(cfg: Config, cat: Catalog, reel_dir: Path, client: LLMClient, revise: int, encoder, qc) -> float:
    from .critique import critique_score, feedback_text

    crit = critique_reel(cfg, cat, reel_dir, client)
    best_score = critique_score(crit)
    snapshot = reel_dir / "best"
    for r in range(revise):
        if crit.verdict == "ship":
            break
        _stash(reel_dir, snapshot)
        replan_with_feedback(cfg, cat, reel_dir, feedback_text(crit), client)
        render_reel(cfg, cat, reel_dir, encoder=encoder)
        crit = critique_reel(cfg, cat, reel_dir, client)
        score = critique_score(crit)
        log.info("%s revision %d: critique %.1f (best %.1f)", reel_dir.name, r + 1, score, best_score)
        if score + 1e-9 < best_score:
            _restore(snapshot, reel_dir)
            crit = Critique.model_validate(read_json(reel_dir / "critique.json"))
        else:
            best_score = score
    shutil.rmtree(snapshot, ignore_errors=True)
    return best_score


_DELIVERABLES = ("plan.json", "timeline.json", "edl.json", "beats.json", "qc.json", "critique.json", "reel.mp4",
                 "reel_nomusic.mp4", "cover.jpg", "loudness.json")


def _stash(reel_dir: Path, snap: Path) -> None:
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir(parents=True)
    for n in _DELIVERABLES:
        if (reel_dir / n).exists():
            shutil.copy2(reel_dir / n, snap / n)


def _restore(snap: Path, reel_dir: Path) -> None:
    for n in _DELIVERABLES:
        if (snap / n).exists():
            shutil.copy2(snap / n, reel_dir / n)
