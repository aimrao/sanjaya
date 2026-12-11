"""sanjaya command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from . import __version__
from .config import Config, collection_dir, load_config, sanjaya_home
from .util import console, log, setup_logging

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="sanjaya: see all your footage, tell its story. Local-first organizer and reel maker.")
reel_app = typer.Typer(no_args_is_help=True, help="Plan, render, critique and export beat-synced reels.")
places_app = typer.Typer(no_args_is_help=True, help="Offline place data (GeoNames / OSM).")
app.add_typer(reel_app, name="reel")
app.add_typer(places_app, name="places")


class State:
    config: Path | None = None
    collection: str | None = None
    workdir: Path | None = None
    verbose: bool = False
    _cfg: Config | None = None

    def cfg(self) -> Config:
        if self._cfg is None:
            over = {"workdir": str(self.workdir)} if self.workdir else None
            self._cfg = load_config(self.config, over, collection=self.collection)
            self._cfg.ensure_dirs()
            setup_logging(self._cfg.logs_dir, self.verbose)
        return self._cfg

    def cat(self):
        from .catalog import Catalog

        return Catalog(self.cfg().catalog_path)


state = State()


@app.callback()
def main(
    collection: Annotated[str | None, typer.Option("--collection", "-c", envvar="SANJAYA_COLLECTION",
                                                   help="collection name (see `sanjaya init`)")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="explicit sanjaya.toml")] = None,
    workdir: Annotated[Path | None, typer.Option("--workdir", help="override the collection workdir")] = None,
    verbose: Annotated[bool, typer.Option("-v", "--verbose")] = False,
):
    state.collection, state.config, state.workdir, state.verbose = collection, config, workdir, verbose


# ------------------------------------------------------------------------------------------
# Collections
# ------------------------------------------------------------------------------------------
COLLECTION_TEMPLATE = """# sanjaya collection: {name}
# Everything here overrides ~/.config/sanjaya/config.toml (shared LLM, fonts, LUT settings).
sources = [{sources}]

[collection]
title = "{title}"
kind = "{kind}"            # trip | event | other
destination = ""           # optional; otherwise inferred offline from GPS
people = [{people}]
tone = "{tone}"
language = "{language}"    # captions, hashtags and on-screen text
notes = ""
hashtags = []

[organize]
# library = "~/Pictures/sanjaya/{name}"   # default
link_mode = "hardlink"     # hardlink | reflink | symlink | copy
"""


def _q(items: list[str]) -> str:
    return ", ".join('"' + str(i).replace("\\", "/").replace('"', '\\"') + '"' for i in items)


@app.command()
def init(
    name: str,
    kind: Annotated[str, typer.Option(help="trip | event | other")] = "trip",
    title: Annotated[str, typer.Option()] = "",
    source: Annotated[list[Path] | None, typer.Option("--source", "-s", help="media folder (repeatable)")] = None,
    language: Annotated[str, typer.Option()] = "en",
    people: Annotated[list[str] | None, typer.Option("--person")] = None,
    tone: Annotated[str, typer.Option()] = "",
):
    """Create a new collection (one workdir + config per trip or event)."""
    d = collection_dir(name)
    p = d / "sanjaya.toml"
    if p.exists():
        console.print(f"[yellow]{p} already exists")
        raise typer.Exit(1)
    d.mkdir(parents=True, exist_ok=True)
    p.write_text(COLLECTION_TEMPLATE.format(
        name=name, kind=kind, title=title.replace('"', "'"), language=language, tone=tone,
        sources=_q([str(s.expanduser().resolve()) for s in (source or [])]), people=_q(people or [])))
    console.print(f"created collection [bold]{name}[/] at {d}\nnext: sanjaya -c {name} doctor && sanjaya -c {name} ingest")


@app.command()
def collections():
    """List collections."""
    root = sanjaya_home() / "collections"
    t = Table("name", "kind", "title", "path")
    for p in sorted(root.glob("*/sanjaya.toml")) if root.exists() else []:
        try:
            c = load_config(p, use_global=False)
            t.add_row(p.parent.name, c.collection.kind, c.collection.title, str(p.parent))
        except Exception as e:  # noqa: BLE001
            t.add_row(p.parent.name, "?", f"invalid: {e}", str(p.parent))
    console.print(t)


# ------------------------------------------------------------------------------------------
# Pipeline commands
# ------------------------------------------------------------------------------------------
@app.command()
def doctor(
    llm: Annotated[bool, typer.Option("--llm/--no-llm")] = True,
    smoke: Annotated[bool, typer.Option("--smoke/--no-smoke", help="vision smoke test per model")] = True,
):
    """Check tools, codecs, GPU paths, fonts, models and the llama-server."""
    from .doctor import doctor as run_doctor

    checks = run_doctor(state.cfg(), llm=llm, smoke=smoke)
    t = Table("check", "status", "detail")
    colors = {"ok": "green", "warn": "yellow", "fail": "red", "skip": "dim"}
    for c in checks:
        t.add_row(c.name, f"[{colors[c.status]}]{c.status}", c.detail)
    console.print(t)
    if any(c.status == "fail" for c in checks):
        raise typer.Exit(1)


@app.command()
def ingest(sources: Annotated[list[Path] | None, typer.Argument()] = None):
    """Scan sources, hash, read metadata (incremental)."""
    from .ingest import ingest as run_ingest

    rep = run_ingest(state.cfg(), state.cat(), sources)
    console.print(f"scanned {rep.scanned}, hashed {rep.hashed}, new {rep.new_assets}, duplicates {rep.duplicates}, "
                  f"missing {rep.missing}, errors {len(rep.errors)}")
    for e in rep.errors[:20]:
        console.print(f"[red]{e}")


@app.command()
def analyze(
    tag: Annotated[bool, typer.Option("--tag/--no-tag", help="vision tagging with the tagger model")] = True,
    retag: Annotated[bool, typer.Option(help="ignore cached tags")] = False,
    only: Annotated[str | None, typer.Option(help="photos | videos")] = None,
    limit: Annotated[int | None, typer.Option()] = None,
):
    """Pre-filters, shots, motion, duplicates and vision tags."""
    from .analyze import analyze as run_analyze

    rep = run_analyze(state.cfg(), state.cat(), tag=tag, retag=retag, only=only, limit=limit)
    console.print(f"photos {rep.photos}, videos {rep.videos}, shots {rep.shots}, tagged {rep.tagged} "
                  f"({rep.tag_errors} failed), errors {len(rep.errors)}")


@app.command()
def organize(
    link_mode: Annotated[str | None, typer.Option(help="hardlink | reflink | symlink | copy")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    llm: Annotated[bool, typer.Option("--llm/--no-llm", help="director names chapters")] = True,
):
    """Build the organized library (links + XMP sidecars). Originals are never modified."""
    from .organize import LinkError
    from .organize import organize as run_organize

    cfg = state.cfg()
    try:
        rep, events = run_organize(cfg, state.cat(), mode=link_mode, dry_run=dry_run, use_llm=llm)
    except LinkError as e:
        console.print(f"[red]{e}")
        raise typer.Exit(2) from e
    verb = "would create" if dry_run else "created"
    console.print(f"{len(events)} chapters; {verb} {rep.created}, kept {rep.kept}, removed {rep.removed}, "
                  f"sidecars {rep.sidecars_written}, conflicts {len(rep.conflicts)} -> {cfg.library}")
    for c in rep.conflicts[:20]:
        console.print(f"[yellow]{c}")
    if dry_run:
        for a in rep.actions[:40]:
            console.print(f"  {a}")


@app.command()
def status():
    """Catalog statistics."""
    s = state.cat().stats()
    for k, v in s.items():
        console.print(f"{k}: {v}")


# ------------------------------------------------------------------------------------------
# Places
# ------------------------------------------------------------------------------------------
@places_app.command("detect")
def places_detect():
    """Countries found in the GPS data (offline)."""
    from .places import detect_countries

    for cc, n in detect_countries(state.cfg(), state.cat()).items():
        console.print(f"{cc}: {n} geotagged items")


@places_app.command("download")
def places_download(country: Annotated[list[str] | None, typer.Option("--country")] = None,
                    force: Annotated[bool, typer.Option()] = False):
    """Download GeoNames dumps for detected (or given) countries. Only country codes are sent."""
    from .places import build, detect_countries, download

    cfg = state.cfg()
    ccs = [c.upper() for c in country] if country else list(detect_countries(cfg, state.cat()))
    download(cfg, ccs, force=force)
    build(cfg, ccs)
    console.print(f"places ready for {', '.join(ccs)} in {cfg.places_dir}")


@places_app.command("build")
def places_build():
    from .places import build

    console.print(f"{build(state.cfg())} features (re)indexed")


@places_app.command("osm")
def places_osm(pbf: Path):
    """Add landmarks from a Geofabrik .osm.pbf extract (needs osmium-tool)."""
    from .places import import_osm

    console.print(f"{import_osm(state.cfg(), pbf)} OSM features imported")


# ------------------------------------------------------------------------------------------
# Reels
# ------------------------------------------------------------------------------------------
def _reel_dirs(target: str | None) -> list[Path]:
    cfg = state.cfg()
    if target in (None, "latest"):
        runs = sorted(p for p in cfg.reels_dir.iterdir() if p.is_dir()) if cfg.reels_dir.exists() else []
        if not runs:
            raise typer.BadParameter("no reels yet; run `sanjaya reel plan` first")
        base = runs[-1]
    else:
        base = Path(target)
    if (base / "plan.json").exists():
        return [base]
    dirs = sorted(p for p in base.iterdir() if (p / "plan.json").exists())
    if not dirs:
        raise typer.BadParameter(f"no reels found in {base}")
    return dirs


def _apply_reel_opts(fps: int | None, duration: float | None):
    cfg = state.cfg()
    if fps:
        cfg.reel.fps = fps
    if duration:
        cfg.reel.duration_s = duration


Count = Annotated[int | None, typer.Option("--count", "-n", help="number of reels")]
Theme = Annotated[list[str] | None, typer.Option("--theme", "-t", help="reel theme (repeatable)")]
Music = Annotated[list[Path] | None, typer.Option("--music", "-m", help="music file(s) you own/licensed")]


@reel_app.command("plan")
def reel_plan(count: Count = None, theme: Theme = None, music: Music = None,
              duration: Annotated[float | None, typer.Option()] = None,
              fps: Annotated[int | None, typer.Option(help="30 (default) or 60")] = None,
              llm: Annotated[bool, typer.Option("--llm/--no-llm")] = True):
    """Concepts, music windows, beat grids, shortlists and edit plans (no reuse across reels)."""
    from .reel import plan_reels

    _apply_reel_opts(fps, duration)
    dirs = plan_reels(state.cfg(), state.cat(), count=count, themes=theme or [], music=music or [], use_llm=llm)
    for d in dirs:
        console.print(f"planned {d}")


@reel_app.command("render")
def reel_render(target: Annotated[str | None, typer.Argument(help="reel or run dir (default: latest run)")] = None,
                encoder: Annotated[str | None, typer.Option(help="libx264 | vaapi (fast preview)")] = None,
                unload: Annotated[bool | None, typer.Option("--unload/--no-unload")] = None,
                keep_work: Annotated[bool, typer.Option()] = False):
    """Render reel.mp4, reel_nomusic.mp4 and cover.jpg, then run QC."""
    from .reel import render_reel

    for d in _reel_dirs(target):
        qc = render_reel(state.cfg(), state.cat(), d, encoder=encoder, unload=unload, keep_work=keep_work)
        console.print(f"{d.name}: {'QC passed' if qc['passed'] else qc['issues']} -> {d}")


@reel_app.command("critique")
def reel_critique(target: Annotated[str | None, typer.Argument()] = None):
    """Vision critique of rendered reels by the director model."""
    from .reel import critique_reel

    for d in _reel_dirs(target):
        c = critique_reel(state.cfg(), state.cat(), d)
        console.print(f"{d.name}: overall {c.overall}/10, verdict {c.verdict}")


@reel_app.command("make")
def reel_make(count: Count = None, theme: Theme = None, music: Music = None,
              duration: Annotated[float | None, typer.Option()] = None,
              fps: Annotated[int | None, typer.Option()] = None,
              revise: Annotated[int, typer.Option(help="max critique->re-plan iterations")] = 1,
              encoder: Annotated[str | None, typer.Option()] = None,
              resolve: Annotated[bool, typer.Option("--resolve/--no-resolve")] = True,
              llm: Annotated[bool, typer.Option("--llm/--no-llm")] = True):
    """plan + render + critique (+ revise) + caption + Resolve export."""
    from .reel import make_reels

    _apply_reel_opts(fps, duration)
    dirs = make_reels(state.cfg(), state.cat(), count=count, themes=theme or [], music=music or [], revise=revise,
                      encoder=encoder, use_llm=llm, resolve=resolve)
    for d in dirs:
        console.print(f"[green]ready[/] {d}")


@reel_app.command("resolve")
def reel_resolve(target: Annotated[str | None, typer.Argument()] = None,
                 transcode: Annotated[str | None, typer.Option(help="none | dnxhr | prores (Linux Resolve)")] = None,
                 path_map: Annotated[list[str] | None, typer.Option(help="FROM=TO prefix rewrite for another OS")] = None):
    """Export a DaVinci Resolve timeline (OTIO + FCPXML) referencing the original media."""
    from .reel import export_resolve_reel

    cfg = state.cfg()
    if transcode:
        cfg.resolve.transcode = transcode
    for pm in path_map or []:
        a, _, b = pm.partition("=")
        cfg.resolve.path_map[a] = b
    for d in _reel_dirs(target):
        files = export_resolve_reel(cfg, d)
        console.print(f"{d.name}: " + ", ".join(p.name for p in files))


@app.command()
def caption(target: Annotated[str | None, typer.Argument()] = None,
            llm: Annotated[bool, typer.Option("--llm/--no-llm")] = True):
    """(Re)generate caption, hashtags and instagram.txt for reels."""
    from .reel import caption_reel

    for d in _reel_dirs(target):
        p = caption_reel(state.cfg(), state.cat(), d, use_llm=llm)
        console.print(p.read_text())


@app.command()
def version():
    console.print(__version__)


if __name__ == "__main__":
    try:
        app()
    except Exception as e:  # noqa: BLE001
        log.exception(e)
        raise
