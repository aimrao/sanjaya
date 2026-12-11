from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path

import pytest

from conftest import make_config
from fixtures import snapshot
from sanjaya import organize as org
from sanjaya.analyze import analyze
from sanjaya.catalog import Catalog
from sanjaya.events import segment
from sanjaya.ingest import ingest
from sanjaya.summary import AssetSummary


def _prepared(tmp_path, root, mock_llm, geonames_url=None, **over):
    cfg = make_config(tmp_path, [root], mock_llm.url, geonames_url, **over)
    cat = Catalog(cfg.catalog_path)
    ingest(cfg, cat)
    analyze(cfg, cat)
    return cfg, cat


def _links(lib: Path) -> list[Path]:
    return [p for p in lib.rglob("*") if p.is_file() and p.suffix.lower() != ".xmp" and ".sanjaya" not in p.parts
            and p.name != "README-sanjaya.txt"]


def test_organize_trip_hardlinks_xmp_idempotent(tmp_path, media_root, mock_llm, geonames_server):
    before = snapshot(media_root)
    cfg, cat = _prepared(tmp_path, media_root, mock_llm, geonames_server.url)
    lib = cfg.library

    rep, events = org.organize(cfg, cat, dry_run=True)
    assert rep.created > 0 and not _links(lib) if lib.exists() else rep.created > 0
    assert snapshot(media_root) == before

    rep, events = org.organize(cfg, cat)
    assert rep.created > 0 and not rep.conflicts
    tops = {p.name for p in lib.iterdir()}
    assert {"By Day", "By Place", "By Theme"} <= tops
    days = sorted(p.name for p in (lib / "By Day").iterdir())
    assert days[0].startswith("Day 01 · 2025-04-05 · ") and any(d.startswith("Day 01 · 2025-04-12") for d in days)  # >72 h gap: second trip
    assert (lib / "By Place" / "Paris" / "Eiffel Tower").is_dir()
    assert (lib / "By Place" / "Kyoto" / "Fushimi Inari Taisha").is_dir()
    # every link is a hard link to an original (same inode), never a screenshot
    origs = {(p.stat().st_ino, p.stat().st_dev): p for p in media_root.rglob("*") if p.is_file()}
    for link in _links(lib):
        assert (link.stat().st_ino, link.stat().st_dev) in origs
        assert "Screenshot" not in link.name and "RPReplay" not in link.name
    # Live Photo companion sits next to its still
    heic = next(lib.glob("By Day/*/*/*IMG_0004.HEIC"))
    assert heic.with_suffix(".MOV").exists()
    # XMP sidecar next to the link, readable by exiftool, with places + keywords + rating
    xmp = Path(str(next(lib.glob("By Place/Kyoto/Fushimi Inari Taisha/*IMG_0001.HEIC"))) + ".xmp")
    meta = json.loads(subprocess.run(["exiftool", "-json", "-G1", str(xmp)], capture_output=True, check=True).stdout)[0]
    assert meta["XMP-photoshop:City"] == "Kyoto" and meta["XMP-photoshop:Country"] == "Japan"
    assert meta["XMP-iptcCore:Location"] == "Fushimi Inari Taisha" and 1 <= int(meta["XMP-xmp:Rating"]) <= 5
    subj = meta["XMP-dc:Subject"]
    assert "伏見稲荷大社" in subj and "Kyoto" in subj
    assert any(h.startswith("Places|Japan|Kyoto") for h in meta["XMP-lr:HierarchicalSubject"])
    # re-run is idempotent
    rep2, _ = org.organize(cfg, cat)
    assert rep2.created == 0 and rep2.removed == 0 and rep2.sidecars_written == 0 and rep2.kept == rep.created
    # user files inside the library are never overwritten or removed
    user_file = lib / "By Theme" / "my-notes.txt"
    user_file.write_text("mine")
    # narrowing the views removes only sanjaya's own stale entries
    cfg.organize.views = ["by-day"]
    rep3, _ = org.organize(cfg, cat)
    assert rep3.removed > 0 and not (lib / "By Place").exists() and user_file.read_text() == "mine"
    assert snapshot(media_root) == before
    readme = (lib / "README-sanjaya.txt").read_text()
    assert "EDITS THE ORIGINAL" in readme


@pytest.mark.parametrize("mode", ["symlink", "copy", "reflink"])
def test_other_link_modes(tmp_path, media_root, mock_llm, mode):
    if mode == "reflink" and platform.system() not in ("Darwin", "Linux"):
        pytest.skip("reflink unsupported")
    before = snapshot(media_root)
    cfg, cat = _prepared(tmp_path, media_root, mock_llm)
    cfg.organize.views = ["by-day"]
    try:
        rep, _ = org.organize(cfg, cat, mode=mode, use_llm=False)
    except org.LinkError as e:
        if mode == "reflink":
            pytest.skip(f"filesystem without reflink: {e}")
        raise
    links = _links(cfg.library)
    assert links and rep.created == len(links)
    for link in links:
        if mode == "symlink":
            assert link.is_symlink() and Path(os.readlink(link)).exists()
        else:
            assert not link.is_symlink() and link.stat().st_nlink == 1
    rep2, _ = org.organize(cfg, cat, mode=mode, use_llm=False)
    assert rep2.created == 0
    assert snapshot(media_root) == before


def test_cross_filesystem_detection(tmp_path, monkeypatch):
    src = tmp_path / "a.jpg"
    src.write_bytes(b"x")

    class FakeStat:
        st_dev = -1

    class FakeParent:
        def stat(self):
            return FakeStat()

    monkeypatch.setattr(org, "_existing_parent", lambda p: FakeParent())
    monkeypatch.setattr(org, "fs_type", lambda p: "ntfs3")
    with pytest.raises(org.LinkError, match="symlink"):
        org.check_link_mode("hardlink", [src], tmp_path / "lib")
    org.check_link_mode("symlink", [src], tmp_path / "lib")
    monkeypatch.setattr(org, "fs_type", lambda p: "exfat")
    with pytest.raises(org.LinkError, match="copy"):
        org.check_link_mode("symlink", [src], tmp_path / "lib")


def test_event_without_gps_uses_timeline(tmp_path, event_root, mock_llm):
    before = snapshot(event_root)
    cfg, cat = _prepared(tmp_path, event_root, mock_llm, collection={"name": "wedding", "kind": "event",
                                                                      "title": "A & B wedding"})
    rep, events = org.organize(cfg, cat)
    assert len(events) == 3 and all(e.day_index == 0 for e in events)
    tops = {p.name for p in cfg.library.iterdir()}
    assert "Timeline" in tops and "By Place" not in tops and "By Day" not in tops
    chapters = sorted(p.name for p in (cfg.library / "Timeline").iterdir())
    assert [c[:10] for c in chapters] == ["01 · 16.00", "02 · 18.30", "03 · 21.00"]
    # director naming saw the collection context, not a hard-coded destination
    naming = [c for c in mock_llm.calls if c["response_format"]["json_schema"]["name"] == "DayNames"]
    assert naming and "A & B wedding" in naming[0]["messages"][0]["content"]
    assert snapshot(event_root) == before


def _summary(i: int, minutes: int, scene: str) -> AssetSummary:
    t = f"2025-06-14T{16 + minutes // 60:02d}:{minutes % 60:02d}:00"
    tag = {"scene_type": scene, "subjects": [scene], "mood": ["happy"], "aesthetic": {"overall": 6},
           "hook_potential": 5, "time_of_day": "afternoon", "defects": ["none"], "caption": scene}
    return AssetSummary(asset={"hash": f"h{i}", "path": f"/x/{i}.jpg", "time_utc": t + "+00:00", "time_local": t,
                               "lat": None, "lon": None, "media": "photo"}, metrics={}, place=None, tags={-1: tag})


def test_content_change_splits_single_venue(tmp_path, monkeypatch):
    cfg = make_config(tmp_path, [tmp_path], collection={"kind": "event"})
    scenes = ["ceremony"] * 3 + ["party_dancing"] * 3
    items = [_summary(i, i * 13, s) for i, s in enumerate(scenes)]
    import sanjaya.events as ev

    monkeypatch.setattr(ev, "load_summaries", lambda cat: items)
    events = segment(cfg, None)
    assert [len(e.members) for e in events] == [3, 3]
    same = [_summary(i, i * 13, "ceremony") for i in range(6)]
    monkeypatch.setattr(ev, "load_summaries", lambda cat: same)
    assert len(segment(cfg, None)) == 1
