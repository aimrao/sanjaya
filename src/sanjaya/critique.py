"""Director vision critique of a rendered reel + feedback text for the revise loop."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from .config import Config
from .context import CollectionContext
from .imaging import contact_sheet
from .llm import LLMClient, user_message
from .prompts import CRITIQUE_SYSTEM
from .schemas import Critique
from .timeline import Timeline
from .util import run


def reel_frames(video: Path, tl: Timeline, out_dir: Path) -> list[tuple[int, float, Path]]:
    """One frame from the middle of every slot (frame-exact select)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    picks = [(c.slot, c.start_frame + c.frames // 2) for c in tl.clips]
    expr = "+".join(f"eq(n\\,{f})" for _, f in picks)
    for old in out_dir.glob("f_*.jpg"):
        old.unlink()
    run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(video), "-vf", f"select='{expr}'",
         "-fps_mode", "passthrough", "-q:v", "3", str(out_dir / "f_%03d.jpg")])
    files = sorted(out_dir.glob("f_*.jpg"))
    return [(slot, f / tl.fps, p) for (slot, f), p in zip(picks, files, strict=False)]


def reel_sheets(video: Path, tl: Timeline, reel_dir: Path, per_sheet: int = 12) -> list[Path]:
    frames = reel_frames(video, tl, reel_dir / "work" / "frames")
    sheets = []
    for i in range(0, len(frames), per_sheet):
        chunk = frames[i: i + per_sheet]
        ims = [Image.open(p).convert("RGB") for _, _, p in chunk]
        sheet = contact_sheet(ims, [f"#{s} {t:.1f}s" for s, t, _ in chunk], cols=6, cell_w=240)
        p = reel_dir / f"contact_{i // per_sheet + 1}.jpg"
        sheet.save(p, quality=88)
        sheets.append(p)
    return sheets


def critique(cfg: Config, ctx: CollectionContext, reel_dir: Path, tl: Timeline, plan_data: dict,
             qc: dict, client: LLMClient) -> Critique:
    mc = cfg.llm.director
    video = reel_dir / "reel.mp4" if (reel_dir / "reel.mp4").exists() else reel_dir / "reel_nomusic.mp4"
    sheets = reel_sheets(video, tl, reel_dir)
    cands = {c["id"]: c for c in plan_data["candidates"]}
    used = {s["clip"] for s in plan_data["edl"]["slots"]}
    edl = []
    for s, c in zip(plan_data["edl"]["slots"], tl.clips, strict=False):
        cd = cands.get(s["clip"], {})
        edl.append({"slot": s["slot"], "clip": s["clip"], "kind": cd.get("kind"), "caption": cd.get("caption"),
                    "dur": round(c.frames / tl.fps, 2), "section": plan_data["grid"]["slots"][s["slot"]]["section"],
                    "speed": s["speed"], "transition": s["transition_in"], "label": s["label"]})
    beat_map = {"bpm": plan_data.get("music", {}).get("bpm"), "drop_s": plan_data.get("window", {}).get("drop_s"),
                "sections": plan_data.get("window", {}).get("sections"),
                "max_cut_error_ms": round(tl.max_cut_error_s * 1000, 2)}
    spare = [c for cid, c in cands.items() if cid not in used]
    text = (f"Hook text: {tl.hook_text!r}\nEDL:\n<edl>{json.dumps(edl, ensure_ascii=False)}</edl>\n"
            f"Beat map: <beats>{json.dumps(beat_map)}</beats>\n"
            f"Automated QC: issues={qc.get('issues', [])} warnings={qc.get('warnings', [])}\n"
            f"Unused candidates available for swaps:\n<candidates>{json.dumps(spare, ensure_ascii=False)}</candidates>")
    msgs = [{"role": "system", "content": CRITIQUE_SYSTEM.format(context=ctx.text())},
            user_message(text, sheets, mc.max_image_px)]
    res = client.chat(mc, msgs, Critique)
    return res.parsed


def feedback_text(c: Critique) -> str:
    lines = [f"Overall {c.overall}/10. Scores: hook {c.hook.score} ({c.hook.notes}); pacing {c.pacing.score} "
             f"({c.pacing.notes}); repetition {c.repetition.score} ({c.repetition.notes}); colour "
             f"{c.color_consistency.score}; bad frames {c.bad_frames.score} ({c.bad_frames.notes}); text "
             f"{c.text_legibility.score}."]
    lines += [f"- slot {i.slot}: {i.problem} [{i.severity}]" for i in c.issues]
    lines += [f"- swap slot {s.slot} -> {s.replace_with or 'a better clip'}: {s.reason}" for s in c.swaps]
    return "\n".join(lines)


def critique_score(c: Critique) -> float:
    axes = [c.hook.score, c.pacing.score, c.repetition.score, c.color_consistency.score, c.bad_frames.score,
            c.text_legibility.score]
    return 0.5 * c.overall + 0.5 * sum(axes) / len(axes)
