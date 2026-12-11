"""Reel concepts: proposed by the director from collection statistics, or given via --theme."""

from __future__ import annotations

import json
from collections import Counter

from .catalog import Catalog
from .config import Config
from .context import CollectionContext
from .llm import LLMClient, LLMError
from .prompts import CONCEPT_PROMPT_VERSION, CONCEPT_SYSTEM
from .schemas import ConceptList, ReelConcept
from .shortlist import Candidate
from .summary import THEME_LABELS
from .util import log, stable_hash


def theme_stats(cands: list[Candidate]) -> list[dict]:
    by: dict[str, list[Candidate]] = {}
    for c in cands:
        by.setdefault(c.scene, []).append(c)
    rows = []
    for scene, cs in by.items():
        rows.append({"scene_type": scene, "theme": THEME_LABELS.get(scene, scene), "count": len(cs),
                     "videos": sum(1 for c in cs if c.kind == "video"),
                     "avg_aesthetic": round(sum(c.aesthetic for c in cs) / len(cs), 1),
                     "top_captions": [c.caption for c in sorted(cs, key=lambda c: -c.aesthetic)[:3] if c.caption]})
    return sorted(rows, key=lambda r: -(r["count"] * r["avg_aesthetic"]))


def fallback_concepts(ctx: CollectionContext, cands: list[Candidate], n: int, themes: list[str]) -> list[ReelConcept]:
    out = []
    stats = theme_stats(cands)
    where = ctx.destination or ctx.title or ""
    base_hook = {"trip": f"{where.split(',')[0]} in 20 seconds" if where else "Best moments",
                 "event": ctx.title or "The best night"}.get(ctx.kind, ctx.title or "Best moments")
    if themes:
        for t in themes[:n]:
            out.append(ReelConcept(title=t[:60], theme=t[:200], keywords=t.lower().split()[:12], scene_types=[],
                                   mood=[], energy="medium", hook_text=t[:42], music_vibe="", song_ideas=[],
                                   label_places=ctx.is_multi_location))
    out.append(ReelConcept(title="Highlights", theme=f"The best moments of {where or 'the collection'}",
                           keywords=[], scene_types=[], mood=["upbeat"], energy="high", hook_text=base_hook[:42],
                           music_vibe="upbeat, punchy", song_ideas=[], label_places=ctx.is_multi_location))
    for st in stats:
        if len(out) >= n:
            break
        if st["count"] < 4:
            continue
        out.append(ReelConcept(title=st["theme"][:60], theme=f"{st['theme']} of {where}".strip()[:200],
                               keywords=[st["scene_type"]], scene_types=[st["scene_type"]], mood=[],
                               energy="medium", hook_text=st["theme"][:42], music_vibe="", song_ideas=[],
                               label_places=ctx.is_multi_location))
    while len(out) < n:
        out.append(out[len(out) % max(1, len(out))].model_copy())
    return out[:n]


def propose_concepts(cfg: Config, cat: Catalog, ctx: CollectionContext, cands: list[Candidate], n: int,
                     themes: list[str], client: LLMClient | None) -> list[ReelConcept]:
    if client is None:
        return fallback_concepts(ctx, cands, n, themes)
    mc = cfg.llm.director
    chapters = [r["name"] for r in cat.query("SELECT name FROM events ORDER BY start_utc") if r["name"]]
    payload = {"themes": theme_stats(cands)[:14], "chapters": chapters[:40],
               "places": Counter(c.place or c.city for c in cands if c.place or c.city).most_common(15),
               "videos": sum(1 for c in cands if c.kind == "video"), "photos": sum(1 for c in cands if c.kind == "photo")}
    ask = f"Propose {n} reel concepts."
    if themes:
        ask = (f"Propose {n} reel concepts. The owner asked for these themes (keep them, in order, and flesh them "
               f"out): {json.dumps(themes, ensure_ascii=False)}.")
    system = CONCEPT_SYSTEM.format(context=ctx.text(), language_name=ctx.language_name)
    text = f"{ask}\nFootage statistics:\n<stats>{json.dumps(payload, ensure_ascii=False)}</stats>"
    key = stable_hash([CONCEPT_PROMPT_VERSION, mc.model, system, text])
    cached = cat.cache_get(key)
    if cached is None:
        try:
            res = client.chat(mc, [{"role": "system", "content": system}, {"role": "user", "content": text}],
                              ConceptList, max_tokens=6000)
            cached = res.parsed.model_dump()
            cat.cache_put(key, mc.model, cached)
        except LLMError as e:
            log.warning("concept proposal failed (%s); using heuristic concepts", e)
            return fallback_concepts(ctx, cands, n, themes)
    concepts = [ReelConcept.model_validate(c) for c in cached["concepts"]][:n]
    if len(concepts) < n:
        concepts += fallback_concepts(ctx, cands, n - len(concepts), [])
    return concepts
