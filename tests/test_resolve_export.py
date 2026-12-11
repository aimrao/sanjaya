from __future__ import annotations

import json
import os
import subprocess
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import opentimelineio as otio
import pytest
from PIL import Image

from sanjaya.config import Config
from sanjaya.resolve_export import export_resolve, file_url, map_path, prepare_resolve
from sanjaya.timeline import (
    Timeline,
    TimelineBeat,
    TimelineClip,
    TimelineColor,
    TimelineMusic,
    TimelineSection,
)

FPS = 30
RT = otio.opentime.RationalTime


def _ff(*args) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True, capture_output=True)


def _probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
                         check=True, capture_output=True).stdout
    return json.loads(out)


def _secs(t: str) -> Fraction:
    return Fraction(t.removesuffix("s"))


@pytest.fixture(scope="module")
def media(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("resolve_media")
    clips = root / "clips"
    clips.mkdir()
    m = {"root": root, "tc": clips / "tc.mov", "hfr": clips / "hfr120.mov", "jpg": clips / "photo.jpg",
         "heic": clips / "IMG_0001.HEIC", "wav": root / "music.wav"}
    hlg = ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
           "-x264-params", "colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc"]
    _ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-t", "2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", *hlg, "-c:a", "aac",
        "-timecode", "10:00:00:00", m["tc"])
    _ff("-f", "lavfi", "-i", "testsrc2=size=320x180:rate=120", "-t", "1", "-c:v", "libx264", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p", m["hfr"])
    _ff("-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000", "-t", "6", "-c:a", "pcm_s16le", m["wav"])
    Image.new("RGB", (240, 160), (200, 80, 40)).save(m["jpg"], quality=90)
    import pillow_heif

    pillow_heif.register_heif_opener()
    Image.new("RGB", (160, 240), (40, 120, 200)).save(m["heic"], format="HEIF")
    tags = [s.get("tags", {}).get("timecode") for s in _probe(m["tc"])["streams"]]
    assert "10:00:00:00" in tags
    return m


def _timeline(m: dict[str, Path]) -> Timeline:
    clips = [
        TimelineClip(slot=0, start_frame=0, frames=30, kind="video", source=str(m["tc"]), asset_hash="a" * 32,
                     source_in_s=0.5, source_out_s=1.5, source_fps=30, source_duration_s=2.0, source_width=320,
                     source_height=180, timecode="10:00:00:00", color=TimelineColor(kind="hlg"), label="Gate",
                     hook_text="Kyoto in 4s"),
        TimelineClip(slot=1, start_frame=30, frames=30, kind="video", source=str(m["hfr"]), asset_hash="b" * 32,
                     source_in_s=0.2, source_out_s=0.7, speed=0.5, source_fps=120, source_duration_s=1.0,
                     transition_in="crossfade", transition_frames=10, label="Slow-mo"),
        TimelineClip(slot=2, start_frame=60, frames=30, kind="photo", source=str(m["jpg"]), asset_hash="c" * 32,
                     transition_in="whip", transition_frames=4, motion="zoom_in", caption="Temple"),
        TimelineClip(slot=3, start_frame=90, frames=30, kind="photo", source=str(m["heic"]), asset_hash="d" * 32,
                     transition_in="crossfade", transition_frames=6),
    ]
    beats = [TimelineBeat(t=i * 0.5, frame=i * 15, downbeat=i % 2 == 0) for i in range(8)]
    sections = [TimelineSection(name="intro", start_s=0.0, end_s=2.0), TimelineSection(name="drop", start_s=2.0, end_s=4.0)]
    music = TimelineMusic(path=str(m["wav"]), title="Test tone", start_s=1.25, duration_s=6.0, bpm=120.0)
    return Timeline(title="Test reel", fps=FPS, width=270, height=480, total_frames=120, music=music, beats=beats,
                    sections=sections, clips=clips, hook_text="Kyoto in 4s")


def _cfg(tmp: Path, **resolve) -> Config:
    return Config.model_validate({"workdir": str(tmp / "w"), "resolve": resolve})


@pytest.fixture(scope="module")
def exported(media, tmp_path_factory) -> tuple[Path, list[Path]]:
    out = tmp_path_factory.mktemp("resolve_out")
    cfg = _cfg(out, path_map={str(media["root"]): "D:/"})
    return out, export_resolve(_timeline(media), out, cfg)


class _FakeResolveTimeline:
    def __init__(self, existing: dict):
        self.existing, self.calls = existing, []

    def GetSetting(self, key):
        return "30"

    def GetMarkers(self):
        return self.existing

    def AddMarker(self, *args):
        self.calls.append(args)
        return True

    def GetName(self):
        return "Test reel"


def _clips(track) -> list[otio.schema.Clip]:
    return [c for c in track if isinstance(c, otio.schema.Clip)]


def test_otio_export(media, exported):
    out, files = exported
    names = {p.name for p in files}
    assert {"Test reel.otio", "Test reel.fcpxml", "Test reel.windows.otio", "Test reel.windows.fcpxml",
            "resolve_add_markers.py", "RESOLVE.txt"} <= names
    assert all(p.exists() for p in files)

    t = otio.adapters.read_from_file(str(out / "Test reel.otio"))
    assert t.name == "Test reel"
    assert t.global_start_time == RT(3600 * FPS, FPS)
    video = t.video_tracks()[0]
    clips = _clips(video)
    assert len(clips) == 4
    for c in clips:
        url = c.media_reference.target_url
        assert not url.startswith("file:") and os.path.isabs(url)
    assert [c.range_in_parent().start_time.rescaled_to(FPS).value for c in clips] == [0, 30, 60, 90]
    assert video.duration().rescaled_to(FPS).value == pytest.approx(120)

    tc_clip, hfr_clip, jpg_clip, heic_clip = clips
    assert tc_clip.media_reference.target_url == str(media["tc"])
    origin = otio.opentime.from_timecode("10:00:00:00", 30)
    assert tc_clip.source_range.start_time == origin + RT(15, 30)
    assert tc_clip.media_reference.available_range.start_time == origin
    assert tc_clip.source_range.duration.to_seconds() == pytest.approx(1.0)

    warp = [e for e in hfr_clip.effects if isinstance(e, otio.schema.LinearTimeWarp)]
    assert len(warp) == 1 and warp[0].time_scalar == pytest.approx(0.5)
    assert hfr_clip.source_range.start_time == RT(24, 120)
    assert hfr_clip.media_reference.available_range.start_time.value == 0

    assert jpg_clip.media_reference.target_url == str(media["jpg"])
    png = Path(heic_clip.media_reference.target_url)
    assert png.suffix == ".png" and png.is_file() and png.parent == out / "media"
    assert Image.open(png).size == (160, 240)

    dissolves = [x for x in video if isinstance(x, otio.schema.Transition)]
    assert [(d.in_offset.value, d.out_offset.value) for d in dissolves] == [(5, 5), (3, 3)]
    assert all(d.transition_type == otio.schema.TransitionTypes.SMPTE_Dissolve for d in dissolves)

    markers = t.tracks.markers
    assert len(markers) >= 4  # 4 downbeats (frames 0, 30, 60, 90), section/drop/hook merged into them
    by_frame = {m.marked_range.start_time.value: m for m in markers}
    assert by_frame[60].color == otio.schema.MarkerColor.RED and "DROP" in by_frame[60].name
    assert by_frame[30].color == otio.schema.MarkerColor.BLUE
    assert by_frame[0].color == otio.schema.MarkerColor.GREEN

    audio = t.audio_tracks()[0]
    (music,) = _clips(audio)
    assert music.media_reference.target_url == str(media["wav"])
    assert music.source_range.start_time.to_seconds() == pytest.approx(1.25)
    assert music.source_range.duration.rescaled_to(FPS).value == pytest.approx(120)

    win = otio.adapters.read_from_file(str(out / "Test reel.windows.otio"))
    wclips = _clips(win.video_tracks()[0])
    assert wclips[0].media_reference.target_url == "D:\\clips\\tc.mov"
    assert _clips(win.audio_tracks()[0])[0].media_reference.target_url == "D:\\music.wav"

    script = (out / "resolve_add_markers.py").read_text(encoding="utf-8")
    assert "AddMarker(" in script and "GetCurrentTimeline" in script
    fake_tl = _FakeResolveTimeline(existing={30: {}})
    project = SimpleNamespace(GetCurrentTimeline=lambda: fake_tl)
    fake = SimpleNamespace(GetProjectManager=lambda: SimpleNamespace(GetCurrentProject=lambda: project))
    exec(compile(script, "resolve_add_markers.py", "exec"), {"resolve": fake})
    assert [c[0] for c in fake_tl.calls] == [0, 60, 90]  # frame 30 already had a marker
    assert fake_tl.calls[1][1] == "Red" and fake_tl.calls[1][2].startswith("DROP") and fake_tl.calls[1][4] == 1
    readme = (out / "RESOLVE.txt").read_text(encoding="utf-8")
    assert "File > Import > Timeline" in readme and "1.250 s" in readme


def test_fcpxml_export(media, exported):
    out, _ = exported
    root = ET.parse(out / "Test reel.fcpxml").getroot()
    assert root.tag == "fcpxml" and root.get("version") == "1.10"
    assets = {a.get("id"): a for a in root.iter("asset")}
    assert len(assets) == 5  # tc, hfr, jpg, converted png, music
    for a in assets.values():
        assert a.find("media-rep").get("src").startswith("file:///")
    seq = root.find("library/event/project/sequence")
    assert seq.get("tcStart") == "3600s" and _secs(seq.get("duration")) == 4
    spine = seq.find("spine")
    items = [el for el in spine if el.tag in ("asset-clip", "video", "gap")]
    assert [el.tag for el in items] == ["asset-clip", "asset-clip", "video", "video"]
    assert {el.get("ref") for el in items} <= set(assets)
    offsets = [_secs(el.get("offset")) for el in items]
    durations = [_secs(el.get("duration")) for el in items]
    assert offsets[0] == 3600
    assert all(offsets[i + 1] == offsets[i] + durations[i] for i in range(len(items) - 1))
    assert sum(durations) * FPS == 120

    tc_clip, hfr_clip = items[0], items[1]
    assert _secs(tc_clip.get("start")) == 36000 + Fraction(1, 2)
    tc_asset = assets[tc_clip.get("ref")]
    assert _secs(tc_asset.get("start")) == 36000 and tc_asset.find("media-rep").get("src") == file_url(str(media["tc"]))
    pts = hfr_clip.findall("timeMap/timept")
    assert len(pts) == 2
    t0, t1 = (_secs(p.get("time")) for p in pts)
    v0, v1 = (_secs(p.get("value")) for p in pts)
    assert (v1 - v0) / (t1 - t0) == Fraction(1, 2) and t0 == _secs(hfr_clip.get("start"))

    transitions = spine.findall("transition")
    assert [_secs(t.get("duration")) * FPS for t in transitions] == [10, 6]
    assert _secs(transitions[0].get("offset")) == 3600 + Fraction(25, 30)

    music = tc_clip.find("asset-clip")
    assert music.get("lane") == "-1" and _secs(music.get("start")) == Fraction(5, 4)
    assert _secs(music.get("offset")) == _secs(tc_clip.get("start"))
    assert len(music.findall("marker")) >= 4

    win = (out / "Test reel.windows.fcpxml").read_text(encoding="utf-8")
    assert 'src="file:///D:/clips/tc.mov"' in win


def test_transcode_dnxhr(media, tmp_path):
    out = tmp_path / "out"
    files = export_resolve(_timeline(media), out, _cfg(tmp_path, transcode="dnxhr", handle_s=0.2, formats=["otio"]))
    movs = sorted((out / "media").glob("*.mov"))
    assert len(movs) == 2 and set(movs) <= set(files)
    for mov in movs:
        streams = _probe(mov)["streams"]
        assert streams[0]["codec_name"] == "dnxhd" and streams[0]["pix_fmt"] == "yuv422p10le"
        assert not any("timecode" in s.get("tags", {}) for s in streams)

    t = otio.adapters.read_from_file(str(out / "Test reel.otio"))
    tc_clip, hfr_clip = _clips(t.video_tracks()[0])[:2]
    tc_mov = Path(tc_clip.media_reference.target_url)
    assert tc_mov.parent == out / "media" and tc_mov.suffix == ".mov"
    # in 0.5 s - 0.2 s handle -> the transcode starts at source frame 9: new in-point = frame 6, origin 0
    assert tc_clip.source_range.start_time == RT(6, 30)
    assert tc_clip.media_reference.available_range.start_time.value == 0
    s = _probe(tc_mov)["streams"]
    assert [x["codec_name"] for x in s] == ["dnxhd", "pcm_s24le"]
    assert s[0]["r_frame_rate"] == "30/1" and s[0].get("color_transfer") == "arib-std-b67"
    assert s[0].get("color_primaries") == "bt2020"
    assert int(s[0]["nb_frames"]) >= 6 + 30

    hfr_mov = Path(hfr_clip.media_reference.target_url)
    assert hfr_mov.parent == out / "media" and _probe(hfr_mov)["streams"][0]["r_frame_rate"] == "120/1"
    assert hfr_clip.source_range.start_time == RT(24, 120)  # handle clamped at the file start

    (music,) = _clips(t.audio_tracks()[0])
    wav = Path(music.media_reference.target_url)
    assert wav.parent == out / "media" and wav.suffix == ".wav"
    assert _probe(wav)["streams"][0]["codec_name"] == "pcm_s24le"
    assert music.source_range.start_time.to_seconds() == pytest.approx(1.25)
    assert not (out / "Test reel.fcpxml").exists()


def test_crossfade_without_handles_is_shortened(media, tmp_path):
    tl = _timeline(media)
    a = tl.clips[0].model_copy(update={"source_in_s": 0.0, "source_out_s": 1.0})
    b = a.model_copy(update={"slot": 1, "start_frame": 30, "transition_in": "crossfade", "transition_frames": 10,
                             "hook_text": "", "label": ""})
    tl = tl.model_copy(update={"clips": [a, b], "total_frames": 60, "beats": [], "sections": [], "hook_text": ""})
    proj = prepare_resolve(tl, tmp_path, _cfg(tmp_path))
    assert proj.items[1].dissolve == (0, 5)  # b has no media before its in-point, a has a 1 s tail
    (mk,) = [m for m in proj.markers if m.kind == "transition"]
    assert mk.frame == 30 and mk.color == "Cyan" and "5 frames" in mk.note


def test_map_path():
    pm = {"/run/media/me/Data/": "D:/", "/run/media/me/Data/Phone": "E:\\Phone", "/srv/nas": "/Volumes/nas"}
    assert map_path("/run/media/me/Data/Trip/a b.mov", pm) == "D:\\Trip\\a b.mov"
    assert map_path("/run/media/me/Data/Phone/x.mov", pm) == "E:\\Phone\\x.mov"
    assert map_path("/srv/nas/x.mov", pm) == "/Volumes/nas/x.mov"
    assert map_path("/run/media/me/Database/x.mov", pm) is None
    assert file_url("D:\\Trip\\a b.mov") == "file:///D:/Trip/a%20b.mov"
    assert file_url("/home/me/a b.mov") == "file:///home/me/a%20b.mov"
