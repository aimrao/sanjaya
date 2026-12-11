from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from conftest import make_config
from fixtures import click_track, snapshot
from sanjaya import reel as reelmod
from sanjaya.analyze import analyze
from sanjaya.catalog import Catalog
from sanjaya.context import CollectionContext
from sanjaya.ingest import ingest
from sanjaya.llm import LLMClient
from sanjaya.motion import crop_filter, crop_path, kenburns_rects
from sanjaya.organize import organize
from sanjaya.planner import heuristic_plan, plan_edit, validate_plan
from sanjaya.schemas import EDLPlan, EDLSlot, ReelConcept
from sanjaya.shortlist import Candidate
from sanjaya.timeline import Timeline
from sanjaya.util import ffprobe_json


# ------------------------------------------------------------------------------------------ units
def _grid(durs_frames: list[int], fps=30, drop=2):
    slots, f = [], 0
    secs = ["intro", "build", "drop", "drop", "drop", "outro"]
    for i, n in enumerate(durs_frames):
        slots.append({"i": i, "start_frame": f, "end_frame": f + n, "frames": n, "start_s": f / fps,
                      "end_s": (f + n) / fps, "section": secs[min(i, 5)], "energy": 0.8 if 2 <= i <= 4 else 0.3,
                      "on_downbeat": True, "is_drop": i == drop})
        f += n
    return {"fps": fps, "total_frames": f, "drop_slot": drop, "slots": slots, "max_error_s": 0.0, "cut_times_s": []}


def _cands():
    out = []
    for i in range(8):
        video = i % 2 == 0
        out.append(Candidate(id=f"c{i + 1:02d}", hash=f"h{i}", group=f"g{i}", kind="video" if video else "photo",
                             path=f"/x/{i}", window=(0.5, 3.5) if video else (0, 0), best=1.5, fps=120 if i == 0 else 30,
                             caption=f"clip {i}", scene=["street", "food", "nature", "nightlife"][i % 4],
                             aesthetic=9 if i == 0 else 5 + i % 4, hook=4 + i % 5, width=1920, height=1080, score=0.5 + i / 20))
    return out


CONCEPT = ReelConcept(title="T", theme="t", keywords=[], scene_types=[], mood=[], energy="high", hook_text="Hook",
                      music_vibe="", song_ideas=[], label_places=False)


def test_validation_catches_hard_errors_and_fixes_trivia(tmp_path):
    cfg = make_config(tmp_path, [tmp_path])
    grid = _grid([45, 30, 15, 15, 30, 45])
    cands = {c.id: c for c in _cands()}
    bad = EDLPlan(title="x", hook_text="Hook", hero_slot=0, rationale="", slots=[
        EDLSlot(slot=0, clip="c01", in_s=0.6, speed=1.0, motion="none", transition_in="flash", label="x"),
        EDLSlot(slot=1, clip="c01", in_s=0, speed=1.0, motion="none", transition_in="cut", label=""),
        EDLSlot(slot=2, clip="c03", in_s=3.4, speed=1.0, motion="none", transition_in="whip", label=""),
        EDLSlot(slot=3, clip="c99", in_s=0, speed=1.0, motion="none", transition_in="cut", label=""),
        EDLSlot(slot=4, clip="c05", in_s=0.5, speed=0.5, motion="none", transition_in="cut", label=""),
        EDLSlot(slot=5, clip="c02", in_s=4, speed=2.0, motion="none", transition_in="crossfade", label=""),
    ])
    fixed, v = validate_plan(bad, grid, cands, cfg, label_places=False)
    errs = " | ".join(v.errors)
    assert "already used" in errs and "unknown clip id 'c99'" in errs and "would stutter" in errs
    assert fixed.slots[0].transition_in == "cut" and fixed.slots[0].label == ""
    assert fixed.slots[2].in_s == pytest.approx(3.0)  # clamped into the window
    assert fixed.slots[5].speed == 1.0 and fixed.slots[5].in_s == 0 and fixed.slots[5].motion == "zoom_in"
    assert fixed.hero_slot == 2
    plan = heuristic_plan(grid, _cands(), CONCEPT, cfg)
    plan, v = validate_plan(plan, grid, cands, cfg)
    assert v.ok, v.errors
    assert plan.slots[2].clip == "c01" and plan.slots[2].speed == 0.5  # 120 fps hero gets slow motion
    assert len({p.clip for p in plan.slots}) == 6


def test_director_repair_loop_then_success(tmp_path, mock_llm):
    cfg = make_config(tmp_path, [tmp_path], mock_llm.url)
    mock_llm.fail_first_plan = True
    ctx = CollectionContext(kind="event", title="Party", language="en", tone="fun")
    _plan, val, source = plan_edit(cfg, ctx, CONCEPT, _grid([45, 30, 15, 15, 30, 45]), _cands(), LLMClient(cfg.llm))
    assert source == "director" and val.ok and mock_llm.plan_attempts == 2
    repair = [c for c in mock_llm.calls if c["response_format"]["json_schema"]["name"] == "EDLPlan"][1]
    assert "fill every slot" in repair["messages"][-1]["content"]
    assert "Party" in repair["messages"][0]["content"]


def test_place_labels_can_be_switched_off(tmp_path):
    cfg = make_config(tmp_path, [tmp_path])
    ctx = CollectionContext(kind="trip", title="T", language="en", tone="warm")
    concept = CONCEPT.model_copy(update={"label_places": True})
    grid = _grid([45, 30, 15, 15, 30, 45])

    def cands():
        out = _cands()
        for i, c in enumerate(out):
            c.city = f"City {i}"
        return out

    plan, _, source = plan_edit(cfg, ctx, concept, grid, cands(), None)
    assert source == "heuristic" and any(s.label for s in plan.slots)
    cfg.reel.place_labels = False
    plan, _, _ = plan_edit(cfg, ctx, concept, grid, cands(), None)
    assert not any(s.label for s in plan.slots)


def test_kenburns_is_smooth_and_subpixel():
    rects = kenburns_rects(4000, 3000, 1080, 1920, "zoom_in", 0.7, 90)
    w = rects[:, 2]
    assert np.all(np.diff(w) < 0) and w[-1] == pytest.approx(w[0] / 1.12)
    acc = np.abs(np.diff(rects[:, 0], 2))
    assert acc.max() < 1.0  # no jerks
    assert np.any(np.abs(rects[:, 0] - np.round(rects[:, 0])) > 0.05)  # genuinely sub-pixel
    assert np.all(rects[:, 0] >= 0) and np.all(rects[:, 0] + w <= 4000 + 1e-6)
    pan = kenburns_rects(4000, 3000, 1080, 1920, "pan_right", 0.5, 60)
    assert pan[-1, 0] > pan[0, 0]


def test_crop_path_expression_runs_in_ffmpeg(tmp_path):
    path = crop_path([[0.0, 0.2], [1.0, 0.3], [2.0, 0.8], [3.0, 0.8]], None, 0.0, 2.0, 1.0)
    assert len(path) > 1 and path[0][1] < path[-1][1]
    vf = crop_filter(640, 360, 270, 480, path)
    out = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30", "-t", "2",
                    "-vf", vf + ",scale=270:480", "-c:v", "libx264", "-preset", "ultrafast", str(out)], check=True)
    v = ffprobe_json(out)["streams"][0]
    assert (v["width"], v["height"]) == (270, 480)


# ------------------------------------------------------------------------------------------ end to end
def _frame_diffs(path: Path, w=27, h=48) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(float)
    return np.concatenate([[0.0], np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))])


@pytest.mark.slow
def test_make_reels_end_to_end(tmp_path, media_root, mock_llm, geonames_server):
    before = snapshot(media_root)
    music = tmp_path / "track.wav"
    truth = click_track(music, bpm=120, bars=24, drop_bar=12)
    cfg = make_config(tmp_path, [media_root], mock_llm.url, geonames_server.url)
    cat = Catalog(cfg.catalog_path)
    ingest(cfg, cat)
    analyze(cfg, cat)
    organize(cfg, cat)
    dirs = reelmod.make_reels(cfg, cat, count=2, music=[music], revise=1)
    assert len(dirs) == 2
    groups = []
    for d in dirs:
        data = json.loads((d / "plan.json").read_text())
        cands = {c["id"]: c for c in data["candidates"]}
        groups.append({cands[s["clip"]]["group"] for s in data["edl"]["slots"]})
        tl = Timeline.load(d / "timeline.json")
        fps = tl.fps
        # deliverables
        for name in ("reel.mp4", "reel_nomusic.mp4", "cover.jpg", "instagram.txt", "edl.json", "beats.json",
                     "qc.json", "critique.json", "caption.json"):
            assert (d / name).exists(), name
        assert list((d / "resolve").glob("*.otio")), "resolve export"
        qc = json.loads((d / "qc.json").read_text())
        assert qc["passed"], qc["issues"]
        assert qc["max_cut_error_s"] <= 0.5 / fps + 1e-9
        assert abs(qc["loudness"]["integrated_lufs"] - cfg.reel.loudness_lufs) <= 1.5
        # Instagram master spec
        pj = ffprobe_json(d / "reel.mp4")
        v = next(s for s in pj["streams"] if s["codec_type"] == "video")
        a = next(s for s in pj["streams"] if s["codec_type"] == "audio")
        assert (v["width"], v["height"], v["pix_fmt"], v["profile"]) == (270, 480, "yuv420p", "High")
        assert v["color_primaries"] == v["color_transfer"] == v["color_space"] == "bt709"
        assert v["r_frame_rate"] == "30/1" and int(v["nb_frames"]) == tl.total_frames
        assert a["codec_name"] == "aac" and a["sample_rate"] == "48000"
        nm = ffprobe_json(d / "reel_nomusic.mp4")
        assert [s["codec_type"] for s in nm["streams"]] == ["video"]
        # music starts on a downbeat of the track; Instagram start is whole seconds (quantum 1 s)
        win = data["window"]
        assert min(abs(win["first_downbeat_s"] - t) for t in truth["downbeats"]) < 0.03
        assert float(win["audio_start_s"]).is_integer()
        txt = (d / "instagram.txt").read_text()
        assert f"Set Instagram audio start to 00:{int(win['audio_start_s']):02d}" in txt and "#" in txt
        # hard cuts land exactly on their grid frame
        diffs = _frame_diffs(d / "reel_nomusic.mp4")
        cuts = [c.start_frame for c in tl.clips[1:] if c.transition_in == "cut"]
        thresh = 3 * np.median(diffs[1:]) + 1
        hits = [f for f in cuts if diffs[f] > thresh and diffs[f] >= diffs[max(0, f - 2): f + 3].max() - 1e-9]
        assert len(hits) >= 0.75 * len(cuts), (cuts, hits)
        # text inside safe zones, HLG handled, cover full size
        assert not qc["text"]["violations"]
        from PIL import Image

        assert Image.open(d / "cover.jpg").size == (270, 480)
    assert not (groups[0] & groups[1]), "a clip was reused across reels"
    assert mock_llm.critique_calls >= 3  # first reel revised once
    assert snapshot(media_root) == before


@pytest.mark.slow
def test_event_reel_without_music_or_llm(tmp_path, event_root):
    before = snapshot(event_root)
    cfg = make_config(tmp_path, [event_root], collection={"kind": "event", "title": "Garden party"})
    cat = Catalog(cfg.catalog_path)
    ingest(cfg, cat)
    analyze(cfg, cat, tag=False)
    organize(cfg, cat, use_llm=False)
    dirs = reelmod.make_reels(cfg, cat, count=1, use_llm=False, duration=5.0)
    d = dirs[0]
    assert (d / "reel_nomusic.mp4").exists() and not (d / "reel.mp4").exists()
    data = json.loads((d / "plan.json").read_text())
    assert data["planner"] == "heuristic" and data["music"] is None
    assert "120 BPM" in (d / "instagram.txt").read_text()
    assert json.loads((d / "qc.json").read_text())["passed"]
    assert snapshot(event_root) == before


@pytest.mark.gpu
def test_vaapi_preview_encode(tmp_path):
    if not Path("/dev/dri/renderD128").exists() or not shutil.which("vainfo"):
        pytest.skip("needs the Fedora AMD GPU (VAAPI)")
    out = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-vaapi_device", "/dev/dri/renderD128", "-f", "lavfi", "-i",
                    "testsrc2=s=1080x1920:r=30", "-t", "1", "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi",
                    str(out)], check=True)
    assert ffprobe_json(out)["streams"][0]["codec_name"] == "h264"
