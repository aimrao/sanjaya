"""Instagram caption / hashtags / alt text generation and the instagram.txt hand-off sheet."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .catalog import Catalog
from .config import Config
from .context import CollectionContext
from .llm import LLMClient, LLMError
from .prompts import CAPTION_PROMPT_VERSION, CAPTION_SYSTEM
from .schemas import InstagramCaption
from .util import atomic_write_text, fmt_mmss, log, stable_hash


def normalize_hashtags(tags: list[str], seeds: list[str] = (), limit: int = 20) -> list[str]:
    out, seen = [], set()
    for t in [*seeds, *tags]:
        t = re.sub(r"[\s#]+", "", t.strip()).lower()
        t = re.sub(r"[^\w]", "", t)
        if t and t not in seen:
            seen.add(t)
            out.append("#" + t)
    return out[:limit]


def reel_facts(plan_data: dict) -> dict:
    cands = {c["id"]: c for c in plan_data["candidates"]}
    used = [cands[s["clip"]] for s in plan_data["edl"]["slots"] if s["clip"] in cands]
    places, seen = [], set()
    for c in used:
        for p in (c.get("place"), c.get("city")):
            if p and p not in seen:
                seen.add(p)
                places.append(p)
    return {"concept": plan_data["concept"]["title"], "theme": plan_data["concept"]["theme"],
            "hook_text": plan_data["edl"]["hook_text"], "places": places[:10],
            "chapters": list(dict.fromkeys(c.get("event_name") for c in used if c.get("event_name")))[:8],
            "moments": [c.get("caption") for c in used if c.get("caption")][:14],
            "music": (plan_data.get("music") or {}).get("title")}


def generate_caption(cfg: Config, cat: Catalog, ctx: CollectionContext, plan_data: dict,
                     client: LLMClient | None) -> InstagramCaption:
    facts = reel_facts(plan_data)
    seeds = ctx.hashtags
    if client is not None:
        mc = cfg.llm.director
        system = CAPTION_SYSTEM.format(context=ctx.text(), language_name=ctx.language_name, tone=ctx.tone)
        text = (f"Reel information:\n<reel>{json.dumps(facts, ensure_ascii=False)}</reel>\n"
                f"Seed hashtags: {' '.join(seeds) or '(none)'}")
        key = stable_hash([CAPTION_PROMPT_VERSION, mc.model, system, text])
        cached = cat.cache_get(key) if cat else None
        try:
            if cached is None:
                res = client.chat(mc, [{"role": "system", "content": system}, {"role": "user", "content": text}],
                                  InstagramCaption, thinking=False, max_tokens=2000, temperature=0.8)
                cached = res.parsed.model_dump()
                if cat:
                    cat.cache_put(key, mc.model, cached)
            cap = InstagramCaption.model_validate(cached)
            cap.hashtags = normalize_hashtags(cap.hashtags, seeds)
            return cap
        except LLMError as e:
            log.warning("caption generation failed (%s); writing a simple caption", e)
    where = ", ".join(facts["places"][:3]) or ctx.destination or ctx.title
    generic = {"trip": ["travel", "travelreels", "wanderlust", "instatravel", "reels", "memories"],
               "event": ["reels", "memories", "celebration", "goodtimes", "moments", "instareels"]}.get(
        ctx.kind, ["reels", "memories", "moments", "instareels", "life"])
    title_tags = [w for w in re.findall(r"\w+", ctx.title.lower()) if len(w) > 3][:3]
    tags = normalize_hashtags([*facts["places"][:5], *title_tags, *generic], seeds)
    return InstagramCaption(caption=f"{facts['hook_text']}\n{where}".strip(), hashtags=tags,
                            location_tag=facts["places"][0] if facts["places"] else "",
                            alt_text=f"A short reel: {facts['theme']}.")


def write_instagram_txt(reel_dir: Path, cap: InstagramCaption, plan_data: dict) -> Path:
    music = plan_data.get("music") or {}
    window = plan_data.get("window") or {}
    lines = [cap.caption.strip(), "", " ".join(cap.hashtags), "", "-" * 60]
    if cap.location_tag:
        lines.append(f"Location tag: {cap.location_tag}")
    lines.append(f"Alt text: {cap.alt_text}")
    lines.append("")
    if music.get("path"):
        start = window.get("audio_start_s", 0.0)
        lines += [
            f"Track: {music.get('title') or Path(music['path']).stem}",
            f"Set Instagram audio start to {fmt_mmss(start, 0 if abs(start - round(start)) < 1e-6 else 1)}"
            f"  (exact: {start:.3f} s into the track)",
            "reel.mp4 has the music baked in (frame-exact sync). To use Instagram's own sound instead, upload",
            "reel_nomusic.mp4, add the same song in the Audio tool, and set its start to the time above.",
            "Instagram's version of a song can differ from your file (edit, intro length) - check the first cut.",
        ]
        if window.get("drop_s") is not None:
            lines.append(f"The drop / hero shot lands at {fmt_mmss(window['drop_s'])} in the reel.")
    else:
        lines += ["No music file was given: reel_nomusic.mp4 is cut to a virtual 120 BPM grid.",
                  "Pick an Instagram sound around 120 BPM (or re-run with --music <file>)."]
    ideas = (plan_data.get("concept") or {}).get("song_ideas") or []
    if ideas:
        lines += ["", "Song ideas from the local model (may be outdated or unavailable on Instagram):"]
        lines += [f"  - {s}" for s in ideas]
    p = reel_dir / "instagram.txt"
    atomic_write_text(p, "\n".join(lines) + "\n")
    return p
