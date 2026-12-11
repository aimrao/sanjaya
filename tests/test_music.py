from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from fixtures import click_track
from sanjaya import clap, music
from sanjaya.config import Config
from sanjaya.music import MusicWindow, choose_window, cut_grid

SECTION_NAMES = {"intro", "build", "drop", "outro"}


def _cfg(tmp_path, **music_over) -> Config:
    return Config.model_validate({"workdir": str(tmp_path / "w"),
                                  "music": {"beat_backend": "dsp", **music_over}})


@pytest.fixture(scope="module")
def clicks(tmp_path_factory):
    """Click tracks at a few tempi, analyzed once with the DSP backend."""
    root = tmp_path_factory.mktemp("music")
    cfg = _cfg(root, analysis_cache=False)
    out = {}
    for bpm in (100.0, 120.0, 128.0):
        path = root / f"click{int(bpm)}.wav"
        truth = click_track(path, bpm=bpm)
        out[bpm] = (truth, music.analyze_music(path, cfg))
    return out


def _nearest_err(found, truth) -> np.ndarray:
    found = np.asarray(found)
    return np.array([np.min(np.abs(found - t)) for t in truth])


# ------------------------------------------------------------------------------------ analysis


@pytest.mark.parametrize("bpm", [100.0, 120.0, 128.0])
def test_dsp_tempo_beats_and_downbeats(clicks, bpm):
    truth, an = clicks[bpm]
    assert an.backend == "dsp"
    assert abs(an.bpm - bpm) < 1.0
    err = _nearest_err(an.beats, truth["beats"])
    assert np.median(err) < 0.015
    assert (err < 0.05).mean() >= 0.95
    assert an.beats == sorted(an.beats)
    assert set(an.downbeats) <= set(an.beats)
    # downbeat phase: tracked downbeats are the true bar starts
    db_err = _nearest_err(an.downbeats, truth["downbeats"])
    assert (db_err < 0.05).mean() >= 0.95
    assert len(an.downbeats) >= 0.9 * len(truth["downbeats"])
    assert len(an.beat_energy) == len(an.beats)
    assert 0.0 <= min(an.beat_energy) and max(an.beat_energy) <= 1.0


@pytest.mark.parametrize("bpm", [100.0, 120.0, 128.0])
def test_drop_detected(clicks, bpm):
    truth, an = clicks[bpm]
    assert an.drops, "no drop candidates"
    assert abs(an.drops[0] - truth["drop_time"]) <= 4 * 60.0 / bpm
    assert an.drops[0] in an.downbeats
    i = an.beats.index(an.drops[0])
    assert np.mean(an.beat_energy[i: i + 8]) > np.mean(an.beat_energy[i - 8: i]) + 0.1


def test_analysis_json_roundtrip(clicks):
    _, an = clicks[120.0]
    back = music.MusicAnalysis.from_json(an.to_json())
    assert back.beats == an.beats and back.downbeats == an.downbeats and back.drops == an.drops
    assert back.bpm == pytest.approx(an.bpm, abs=1e-3)


def test_analysis_cache(tmp_path, monkeypatch):
    path = tmp_path / "c.wav"
    click_track(path, bpm=120.0, bars=8, drop_bar=4)
    cfg = _cfg(tmp_path)
    first = music.analyze_music(path, cfg)
    cached = cfg.cache_dir / "music" / f"{first.file_hash}_dsp_{music.VERSION}.json"
    assert cached.exists()

    def boom(*a, **k):
        raise AssertionError("decoded again instead of using the cache")

    monkeypatch.setattr(music, "decode_audio", boom)
    second = music.analyze_music(path, cfg)
    assert second.beats == first.beats and second.drops == first.drops and second.backend == "dsp"


def test_auto_falls_back_to_dsp(tmp_path, monkeypatch):
    path = tmp_path / "c.wav"
    click_track(path, bpm=120.0, bars=8, drop_bar=4)

    def no_model(checkpoint):
        raise OSError("offline")

    monkeypatch.setattr(music, "_load_beat_this", no_model)
    monkeypatch.setattr(music, "_BT_FAILED", {})
    y = music.decode_audio(path)
    beats, downbeats, backend = music.track_beats(y, music.SR, _cfg(tmp_path, beat_backend="auto"))
    assert backend == "dsp"
    assert len(beats) >= 28 and set(downbeats) <= set(beats)


@pytest.mark.network
@pytest.mark.slow
def test_beat_this_backend(tmp_path):
    cfg = _cfg(tmp_path, beat_backend="beat_this", analysis_cache=False)
    try:
        music._load_beat_this(cfg.music.beat_checkpoint)
    except Exception as e:
        pytest.skip(f"Beat This! checkpoint unavailable: {e}")
    path = tmp_path / "c.wav"
    truth = click_track(path, bpm=120.0)
    an = music.analyze_music(path, cfg)
    assert an.backend == "beat_this"
    assert abs(an.bpm - 120.0) < 2.0
    assert (_nearest_err(an.beats, truth["beats"]) < 0.05).mean() >= 0.9


# -------------------------------------------------------------------------------------- window


def _check_sections(win: MusicWindow):
    secs = win.sections
    assert secs[0][1] == 0.0 and secs[-1][2] == pytest.approx(win.duration_s)
    for (_, _, end), (_, start, _) in itertools.pairwise(secs):
        assert end == start
    for name, a, b in secs:
        assert name in SECTION_NAMES and b > a
    assert secs[0][0] == "intro"


@pytest.mark.parametrize("target", [15.0, 20.0])
def test_choose_window(clicks, target):
    truth, an = clicks[120.0]
    win = choose_window(an, target, quantum_s=1.0)
    assert win.first_downbeat_s in an.downbeats
    assert win.audio_start_s == int(win.audio_start_s)
    assert 0.0 <= win.first_downbeat_s - win.audio_start_s < 1.0
    assert win.duration_s == target
    assert win.audio_start_s + target <= an.duration_s
    # the drop lands inside the window, ideally around 40 %
    assert win.drop_s is not None
    assert 0.25 * target <= win.drop_s <= 0.65 * target
    assert abs(win.audio_start_s + win.drop_s - truth["drop_time"]) < 0.05
    _check_sections(win)
    assert any(name == "drop" and a == win.drop_s for name, a, _ in win.sections)
    times = [t for t, _ in win.beats]
    assert times == sorted(times) and 0.0 <= times[0] and times[-1] < target
    assert win.drop_s in times
    down = {round(t, 4) for t, d in win.beats if d}
    assert round(win.first_downbeat_s - win.audio_start_s, 4) in down
    assert len(win.beat_energy) == len(win.beats)


def test_choose_window_unquantized(clicks):
    _, an = clicks[128.0]
    win = choose_window(an, 12.0, quantum_s=0.0)
    assert win.audio_start_s == win.first_downbeat_s
    assert win.beats[0] == (0.0, True)
    _check_sections(win)


def test_choose_window_respects_exclude(clicks):
    _, an = clicks[120.0]
    first = choose_window(an, 10.0)
    used = (first.audio_start_s, first.audio_start_s + 10.0)
    second = choose_window(an, 10.0, exclude=[used])
    a, b = second.audio_start_s, second.audio_start_s + 10.0
    assert b <= used[0] or a >= used[1]
    _check_sections(second)


def test_choose_window_without_drop_labels_by_energy(clicks):
    _, an = clicks[120.0]
    flat = music.MusicAnalysis(**{**an.__dict__, "drops": [], "beat_energy": [0.8] * len(an.beats)})
    win = choose_window(flat, 15.0)
    assert win.drop_s is None
    _check_sections(win)


# ------------------------------------------------------------------------------------ cut grid


def _check_grid(grid, win: MusicWindow, fps: int, offset_s: float = 0.0):
    assert grid.total_frames == round(win.duration_s * fps)
    assert grid.max_error_s <= 0.5 / fps + 1e-9
    assert grid.slots[0].start_frame == 0 and grid.slots[-1].end_frame == grid.total_frames
    for s, nxt in itertools.pairwise(grid.slots):
        assert s.end_frame == nxt.start_frame
    assert all(s.frames == s.end_frame - s.start_frame >= 1 for s in grid.slots)
    assert sum(s.frames for s in grid.slots) == grid.total_frames
    beat_times = {round(t + offset_s, 6) for t, _ in win.beats}
    for s in grid.slots[1:]:
        assert s.start_frame == math.floor(s.start_s * fps + 0.5)
        assert abs(s.start_frame / fps - s.start_s) <= 0.5 / fps + 1e-9
        assert round(s.start_s, 6) in beat_times
        assert s.section in SECTION_NAMES
    assert grid.cut_times_s == [s.start_s for s in grid.slots[1:]]


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_cut_grid_on_window(clicks, fps):
    _, an = clicks[120.0]
    win = choose_window(an, 15.0)
    grid = cut_grid(win, fps, min_slot_s=0.4, hook_min_s=1.5)
    _check_grid(grid, win, fps)
    assert grid.drop_slot is not None
    drop = grid.slots[grid.drop_slot]
    assert drop.is_drop and sum(s.is_drop for s in grid.slots) == 1
    assert drop.start_frame == round(win.drop_s * fps)
    assert drop.section == "drop" and drop.on_downbeat
    assert grid.slots[0].end_s >= 1.5
    assert all(s.frames / fps >= 0.4 - 1.0 / fps for s in grid.slots)
    # faster cuts in the drop than in the intro/build
    by_sec = {}
    for s in grid.slots[1:-1]:
        by_sec.setdefault(s.section, []).append(s.frames)
    assert np.mean(by_sec["drop"]) < np.mean(by_sec["build"])
    assert np.mean([s.energy for s in grid.slots if s.section == "drop"]) > grid.slots[0].energy
    js = grid.to_json()
    assert js["total_frames"] == grid.total_frames and len(js["slots"]) == len(grid.slots)


def _synthetic_window(bpm: float, duration: float, lead_in: float = 0.3) -> MusicWindow:
    period = 60.0 / bpm
    beats = [(round(lead_in + k * period, 6), k % 4 == 0)
             for k in range(int((duration - lead_in) / period) + 1) if lead_in + k * period < duration]
    downs = [t for t, d in beats if d]
    drop = downs[8]
    sections = [("intro", 0.0, downs[4]), ("build", downs[4], drop), ("drop", drop, downs[-4]),
                ("outro", downs[-4], duration)]
    return MusicWindow(audio_start_s=0.0, first_downbeat_s=lead_in, duration_s=duration, drop_s=drop,
                       sections=sections, beats=beats, bpm=bpm)


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_cut_grid_no_drift_long_window(fps):
    win = _synthetic_window(128.0, 300.0)
    grid = cut_grid(win, fps)
    _check_grid(grid, win, fps)
    assert grid.total_frames == 300 * fps
    # every cut lies on its own beat: rounding never accumulates over 5 minutes
    drop_cuts = [s for s in grid.slots if s.section == "drop" and not s.is_drop]
    assert len(drop_cuts) > 500
    late = grid.slots[-5:]
    assert all(abs(s.start_frame / fps - s.start_s) <= 0.5 / fps + 1e-9 for s in late)
    assert grid.slots[grid.drop_slot].start_frame == round(win.drop_s * fps)


def test_cut_grid_offset_shifts_boundaries():
    win = _synthetic_window(120.0, 20.0)
    base = cut_grid(win, 30)
    for off_ms in (-40.0, 25.0):
        g = cut_grid(win, 30, cut_offset_ms=off_ms)
        off = off_ms / 1000.0
        assert np.allclose(np.array(g.cut_times_s) - off, base.cut_times_s)
        for s in g.slots[1:]:
            assert s.start_frame == math.floor(s.start_s * 30 + 0.5)
        _check_grid(g, win, 30, offset_s=off)
        assert g.slots[g.drop_slot].start_frame == round((win.drop_s + off) * 30)


def test_cut_grid_min_slot_and_hook():
    # 180 BPM: one beat (0.333 s) is shorter than min_slot_s, so the drop cuts every two beats
    win = _synthetic_window(180.0, 30.0, lead_in=0.0)
    grid = cut_grid(win, 30, min_slot_s=0.4, hook_min_s=1.5)
    _check_grid(grid, win, 30)
    assert grid.slots[0].end_s >= 1.5
    assert all(s.frames / 30 >= 0.4 - 1 / 30 for s in grid.slots)
    drop_lengths = {s.frames for s in grid.slots[1:-1] if s.section == "drop"}
    assert drop_lengths <= {20}  # 2 beats = 0.667 s
    slow = cut_grid(win, 30, min_slot_s=1.0, beats_per_slot={"drop": 1, "build": 1})
    assert all(s.frames / 30 >= 1.0 - 1 / 30 for s in slow.slots)
    _check_grid(slow, win, 30)


def test_cut_grid_beats_per_slot_override():
    win = _synthetic_window(120.0, 30.0)
    grid = cut_grid(win, 30, beats_per_slot={"drop": 4})
    drop_lengths = {s.frames for s in grid.slots[1:-1] if s.section == "drop"}
    assert drop_lengths == {60}


# ---------------------------------------------------------------------------------------- CLAP


def test_assign_tracks_distinct_then_repeat():
    scores = np.array([[0.9, 0.8, 0.1],
                       [0.85, 0.2, 0.1],
                       [0.3, 0.3, 0.2]])
    assert clap.assign_tracks(scores) == [1, 0, 2]
    many = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.95, 0.0], [0.6, 0.5]])
    assert clap.assign_tracks(many) == [0, 0, 1, 0, 1]  # each track once per round, best texts on track 1
    assert clap.assign_tracks(np.zeros((0, 3))) == []
    assert clap.assign_tracks(np.array([[0.1, 0.9, 0.5]])) == [1]


@pytest.mark.skipif(clap.clap_available(), reason="transformers installed")
def test_rank_tracks_needs_extra(tmp_path):
    with pytest.raises(RuntimeError, match="uv sync --extra clap"):
        clap.rank_tracks(["upbeat"], [tmp_path / "x.wav"], _cfg(tmp_path))


@pytest.mark.network
@pytest.mark.slow
def test_rank_tracks(tmp_path):
    pytest.importorskip("transformers")
    cfg = _cfg(tmp_path)
    try:
        clap._load(clap.model_name(cfg))
    except Exception as e:
        pytest.skip(f"CLAP model unavailable: {e}")
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    click_track(a, bpm=120.0, bars=8, drop_bar=4)
    click_track(b, bpm=90.0, bars=8, drop_bar=2)
    texts = ["a metronome clicking", "a person giving a speech"]
    scores = clap.rank_tracks(texts, [a, b], cfg)
    assert scores.shape == (2, 2) and np.all(np.abs(scores) <= 1.0 + 1e-5)
    assert scores[0].min() > scores[1].max()  # a trained model tells clicks from speech
    assert len(list((cfg.cache_dir / "clap").glob("*.npy"))) == 2
    again = clap.rank_tracks(texts, [a, b], cfg)
    assert np.allclose(scores, again, atol=1e-5)
