"""Edit planning: director EDL -> programmatic validation -> bounded repair -> heuristic fallback."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .config import Config
from .context import CollectionContext
from .imaging import contact_sheet, proxy_path
from .llm import LLMClient, LLMError, user_message
from .prompts import PLAN_PROMPT_VERSION, PLAN_SYSTEM
from .schemas import EDLPlan, EDLSlot, ReelConcept
from .shortlist import Candidate
from .util import log

SPEEDS = (1.0, 0.5, 0.25)
ACCENTS = ("whip", "zoom", "flash")
CALM_SECTIONS = ("intro", "outro")


@dataclass
class Validation:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def slot_dur(slot: dict, fps: int) -> float:
    return slot["frames"] / fps


def validate_plan(plan: EDLPlan, grid: dict, cands: dict[str, Candidate], cfg: Config,
                  label_places: bool = True) -> tuple[EDLPlan, Validation]:
    """Check hard constraints; silently fix trivial issues (recorded as warnings)."""
    v = Validation()
    fps = grid["fps"]
    gslots = grid["slots"]
    plan = plan.model_copy(deep=True)
    if sorted(s.slot for s in plan.slots) == list(range(len(gslots))):
        plan.slots.sort(key=lambda s: s.slot)
    if len(plan.slots) != len(gslots):
        v.errors.append(f"plan has {len(plan.slots)} slots but the grid has {len(gslots)}: fill every slot exactly once")
        return plan, v
    for i, s in enumerate(plan.slots):
        if s.slot != i:
            v.errors.append(f"slot numbers must be 0..{len(gslots) - 1} in order (found {s.slot} at position {i})")
            return plan, v
    seen, groups = {}, {}
    accents = 0
    sections = [g["section"] for g in gslots]
    energies = [g.get("energy", 0.5) for g in gslots]
    for s, g in zip(plan.slots, gslots, strict=True):
        c = cands.get(s.clip)
        dur = slot_dur(g, fps)
        if c is None:
            v.errors.append(f"slot {s.slot}: unknown clip id {s.clip!r}")
            continue
        if s.clip in seen:
            v.errors.append(f"slot {s.slot}: clip {s.clip} already used in slot {seen[s.clip]}")
        seen[s.clip] = s.slot
        if c.group in groups and groups[c.group] != s.clip:
            v.errors.append(f"slot {s.slot}: {s.clip} is a near-duplicate of {groups[c.group]} (same group)")
        groups[c.group] = s.clip
        if c.kind == "photo":
            if s.speed != 1.0 or s.in_s != 0:
                s.speed, s.in_s = 1.0, 0.0
            if s.motion == "none" and dur > 1.0:
                s.motion = "zoom_in"
                v.warnings.append(f"slot {s.slot}: photo needs motion for a {dur:.1f}s hold; using zoom_in")
            if dur > cfg.reel.max_photo_hold_s + 1e-6:
                v.warnings.append(f"slot {s.slot}: {dur:.1f}s photo hold is long")
        else:
            if s.speed not in SPEEDS:
                nearest = min(SPEEDS, key=lambda x: abs(x - s.speed))
                v.warnings.append(f"slot {s.slot}: speed {s.speed} snapped to {nearest}")
                s.speed = nearest
            if s.speed < 1.0 and c.fps * s.speed < cfg.reel.fps * 0.95:
                v.errors.append(f"slot {s.slot}: {s.clip} was captured at {c.fps:.0f} fps; speed {s.speed} would "
                                f"stutter (needs fps*speed >= {cfg.reel.fps})")
            need = dur * s.speed
            w0, w1 = c.window
            if need > (w1 - w0) + 0.02:
                v.errors.append(f"slot {s.slot}: {s.clip} usable window is {w1 - w0:.2f}s but the slot needs "
                                f"{need:.2f}s of source at speed {s.speed}; pick a longer clip or a photo")
            elif s.in_s < w0 - 1e-3 or s.in_s + need > w1 + 1e-3:
                fixed = min(max(s.in_s, w0), w1 - need)
                v.warnings.append(f"slot {s.slot}: in_s {s.in_s:.2f} moved to {fixed:.2f} to fit the window")
                s.in_s = round(fixed, 3)
            if s.motion != "none":
                s.motion = "none"
        if s.slot == 0 and s.transition_in != "cut":
            s.transition_in = "cut"
        if s.transition_in in ACCENTS:
            accents += 1
            boundary = s.slot > 0 and (sections[s.slot] != sections[s.slot - 1] or g.get("is_drop"))
            if not boundary:
                v.warnings.append(f"slot {s.slot}: accent transition only on section changes; using cut")
                s.transition_in = "cut"
                accents -= 1
        if s.transition_in == "crossfade" and not (sections[s.slot] in CALM_SECTIONS or energies[s.slot] < 0.45):
            v.warnings.append(f"slot {s.slot}: crossfade in a high-energy section; using cut")
            s.transition_in = "cut"
        if not label_places and s.label:
            s.label = ""
        s.label = s.label.strip()[:40]
    if accents > cfg.reel.max_accent_transitions:
        v.errors.append(f"{accents} accent transitions; at most {cfg.reel.max_accent_transitions} allowed")
    drop = grid.get("drop_slot")
    if drop is not None and plan.hero_slot != drop:
        v.warnings.append(f"hero_slot set to the drop slot {drop}")
        plan.hero_slot = drop
    if not plan.hook_text.strip():
        v.errors.append("hook_text is empty")
    if not v.errors:
        hooks = sorted((c.hook for c in cands.values()), reverse=True)
        first = cands[plan.slots[0].clip]
        if hooks and first.hook < hooks[min(len(hooks) - 1, max(2, len(hooks) // 4))]:
            v.warnings.append(f"slot 0 ({first.id}) is not among the strongest hooks")
        for a, b in zip(plan.slots, plan.slots[1:], strict=False):
            ca, cb = cands[a.clip], cands[b.clip]
            if ca.scene == cb.scene and ca.event_id and ca.event_id == cb.event_id:
                v.warnings.append(f"slots {a.slot}-{b.slot}: adjacent clips from the same scene")
    return plan, v


# --------------------------------------------------------------------------------------------
# Heuristic planner (deterministic fallback)
# --------------------------------------------------------------------------------------------
def heuristic_plan(grid: dict, cands: list[Candidate], concept: ReelConcept, cfg: Config) -> EDLPlan:
    fps = grid["fps"]
    gslots = grid["slots"]
    pool = list(cands)
    used_groups: set[str] = set()
    assign: dict[int, Candidate] = {}

    def fits(c: Candidate, dur: float, speed: float = 1.0) -> bool:
        return c.kind == "photo" or c.duration >= dur * speed - 0.02

    def take(c: Candidate, slot: int):
        assign[slot] = c
        used_groups.add(c.group)

    def avail():
        return [c for c in pool if c.group not in used_groups]

    # hook: strongest scroll-stopper (prefer motion)
    d0 = slot_dur(gslots[0], fps)
    hook_c = max((c for c in avail() if fits(c, d0)),
                 key=lambda c: (0.6 * c.hook + 0.4 * c.aesthetic + (1.0 if c.kind == "video" else 0), c.id), default=None)
    if hook_c:
        take(hook_c, 0)
    drop = grid.get("drop_slot")
    hero_speed = 1.0
    if drop is not None and drop != 0:
        dd = slot_dur(gslots[drop], fps)

        def hero_key(c: Candidate):
            slow_ok = c.kind == "video" and c.fps >= 2 * cfg.reel.fps * 0.95 and fits(c, dd, 0.5)
            return (c.aesthetic + (0.8 if slow_ok else 0) + (0.4 if c.kind == "video" else 0), c.id)

        hero = max((c for c in avail() if fits(c, dd)), key=hero_key, default=None)
        if hero:
            take(hero, drop)
            if hero.kind == "video" and hero.fps >= 2 * cfg.reel.fps * 0.95 and fits(hero, dd, 0.5):
                hero_speed = 0.5
    for g in gslots:
        i = g["i"]
        if i in assign:
            continue
        dur = slot_dur(g, fps)
        prev = assign.get(i - 1)
        high = g.get("energy", 0.5) >= 0.55 or g["section"] == "drop"

        def fit_score(c: Candidate, high=high, prev=prev):
            s = c.score
            if high:
                s += 0.15 if c.kind == "video" else -0.05
                s += min(0.1, c.motion * 0.5)
            else:
                s += 0.06 if c.kind == "photo" else 0.0
            if prev is not None and (prev.scene == c.scene or (prev.event_id and prev.event_id == c.event_id)):
                s -= 0.12
            return (s, c.id)

        options = [c for c in avail() if fits(c, dur)]
        if not options:
            raise ValueError(f"not enough usable clips for slot {i} ({dur:.2f}s)")
        take(max(options, key=fit_score), i)

    slots = []
    flips = ["zoom_in", "zoom_out"]
    accents_left = 1
    for g in gslots:
        i, c = g["i"], assign[g["i"]]
        dur = slot_dur(g, fps)
        speed = hero_speed if i == drop else 1.0
        if c.kind == "video":
            need = dur * speed
            in_s = min(max(c.best - need / 2, c.window[0]), c.window[1] - need)
            motion = "none"
        else:
            in_s = 0.0
            off = c.subject_x - 0.5
            if c.width > c.height * 1.2 and abs(off) > 0.18:
                motion = "pan_right" if off > 0 else "pan_left"
            else:
                motion = flips[i % 2]
        trans = "cut"
        if i == drop and i > 0 and accents_left > 0:
            trans, accents_left = "flash", accents_left - 1
        elif g["section"] == "outro" and i > 0 and gslots[i - 1]["section"] != "outro":
            trans = "crossfade"
        label = ""
        if concept.label_places and c.city and (i == 0 or assign[i - 1].city != c.city):
            label = c.city
        slots.append(EDLSlot(slot=i, clip=c.id, in_s=round(max(0.0, in_s), 3), speed=speed, motion=motion,
                             transition_in=trans, label=label))
    return EDLPlan(title=concept.title, hook_text=concept.hook_text or concept.title, hero_slot=drop or 0,
                   slots=slots, rationale="heuristic planner")


# --------------------------------------------------------------------------------------------
# Director planning
# --------------------------------------------------------------------------------------------
def candidate_sheet(cfg: Config, cands: list[Candidate]) -> Image.Image | None:
    frames, labels = [], []
    for c in cands:
        p = None
        if c.kind == "photo":
            p = proxy_path(cfg.cache_dir, c.hash)
        else:
            sp = cfg.cache_dir / "sheets" / c.hash[:2] / f"{c.hash}_{c.shot or 0}.jpg"
            p = sp if sp.exists() else None
        if p and Path(p).exists():
            im = Image.open(p).convert("RGB")
            if c.kind == "video":  # middle cell of the shot sheet is good enough as a thumbnail
                w, h = im.size
                im = im.crop((w // 3, 0, 2 * w // 3, h // 2 if h > w // 3 else h))
            frames.append(im)
            labels.append(f"{c.id} {'▶' if c.kind == 'video' else ''}")
    if not frames:
        return None
    return contact_sheet(frames, labels, cols=6, cell_w=256)


def grid_brief(grid: dict) -> dict:
    fps = grid["fps"]
    return {"fps": fps, "duration_s": round(grid["total_frames"] / fps, 3), "drop_slot": grid.get("drop_slot"),
            "slots": [{"i": g["i"], "dur": round(g["frames"] / fps, 3), "section": g["section"],
                       "energy": round(g.get("energy", 0.5), 2), "downbeat": g.get("on_downbeat", False)}
                      for g in grid["slots"]]}


def plan_edit(cfg: Config, ctx: CollectionContext, concept: ReelConcept, grid: dict, cands: list[Candidate],
              client: LLMClient | None, feedback: str | None = None) -> tuple[EDLPlan, Validation, str]:
    """Returns (plan, validation, source) where source is 'director' or 'heuristic'."""
    if not cfg.reel.place_labels and concept.label_places:
        concept = concept.model_copy(update={"label_places": False})
    cmap = {c.id: c for c in cands}
    if client is not None:
        mc = cfg.llm.director
        label_rule = ('an optional short place label (e.g. a city) on the first clip of a new location; otherwise ""'
                      if concept.label_places else 'always "" (no place labels for this reel)')
        system = PLAN_SYSTEM.format(context=ctx.text(), language_name=ctx.language_name,
                                    max_accents=cfg.reel.max_accent_transitions, label_rule=label_rule)
        text = (f"Concept: {concept.title} - {concept.theme}. Mood: {', '.join(concept.mood)}; energy: {concept.energy}."
                f"\nSuggested hook idea: {concept.hook_text}\n"
                f"Cut grid:\n<grid>{json.dumps(grid_brief(grid))}</grid>\n"
                f"Candidates:\n<candidates>{json.dumps([c.brief() for c in cands], ensure_ascii=False)}</candidates>")
        if feedback:
            text += f"\nFeedback on the previous cut (fix these):\n{feedback}"
        images = []
        if cfg.llm.director_vision:
            sheet = candidate_sheet(cfg, cands)
            if sheet is not None:
                images.append(sheet)
                text += "\nThe image shows the candidates labelled with their ids (▶ = video)."
        msgs = [{"role": "system", "content": system}, user_message(text, images, mc.max_image_px)]
        for attempt in range(cfg.reel.max_repairs + 1):
            try:
                res = client.chat(mc, msgs, EDLPlan)
            except LLMError as e:
                log.warning("director planning failed: %s", e)
                break
            plan, val = validate_plan(res.parsed, grid, cmap, cfg, concept.label_places)
            if val.ok:
                return plan, val, "director"
            log.info("plan attempt %d rejected: %s", attempt + 1, "; ".join(val.errors[:4]))
            msgs = msgs[:2] + [
                {"role": "assistant", "content": res.content[:8000]},
                {"role": "user", "content": "The plan violates hard constraints:\n- " + "\n- ".join(val.errors[:15])
                 + "\nReturn a corrected full plan as JSON."},
            ]
    plan = heuristic_plan(grid, cands, concept, cfg)
    plan, val = validate_plan(plan, grid, cmap, cfg, concept.label_places)
    if not val.ok:
        raise ValueError("heuristic plan invalid: " + "; ".join(val.errors))
    return plan, val, "heuristic"


PLAN_VERSION = PLAN_PROMPT_VERSION
