from __future__ import annotations

import json
from datetime import UTC, datetime

from conftest import make_config
from fixtures import snapshot

from sanjaya.catalog import Catalog
from sanjaya.ingest import _pair_live_photos, ingest
from sanjaya.media import RawTime, parse_dt


def _by_name(cat: Catalog) -> dict[str, dict]:
    return {a["path"].rsplit("/", 1)[-1]: a for a in cat.assets()}


def test_ingest_metadata_timezones_gps_and_pairs(tmp_path, media_root):
    before = snapshot(media_root)
    cfg = make_config(tmp_path, [media_root])
    cat = Catalog(cfg.catalog_path)
    rep = ingest(cfg, cat)
    assert rep.scanned == 20 and not rep.errors
    a = _by_name(cat)

    # explicit EXIF offset
    heic = a["IMG_0001.HEIC"]
    assert heic["time_utc"] == "2025-04-04T21:12:30+00:00"
    assert heic["tz_offset_min"] == 540 and heic["tz_source"] == "exif_offset"
    assert heic["time_local"] == "2025-04-05T06:12:30"
    # naive time + own GPS -> timezone from timezonefinder
    osaka = a["IMG_0010.JPG"]
    assert osaka["tz_source"] == "gps" and osaka["tz_name"] == "Asia/Tokyo"
    assert osaka["time_utc"] == "2025-04-06T11:00:00+00:00"
    # naive time, no GPS -> neighbour zone; GPS interpolated between 06:12 and 06:24 anchors
    nogps = a["IMG_0002.JPG"]
    assert nogps["tz_source"] == "neighbor" and nogps["time_utc"] == "2025-04-04T21:18:00+00:00"
    assert nogps["gps_source"] == "interpolated"
    assert 34.9671 < nogps["lat"] < 34.9680 and nogps["gps_gap_s"] == 330
    # QuickTime Keys:CreationDate with offset
    mov = a["IMG_0003.MOV"]
    assert mov["time_utc"] == "2025-04-04T21:24:00+00:00" and mov["tz_source"] == "quicktime_offset"
    assert mov["media"] == "video" and mov["duration"] > 2.9 and mov["fps"] == 30
    # QuickTime CreateDate (UTC) without offset or GPS -> neighbour zone (Tokyo clips)
    bmd = a["A001_C002.mov"]
    assert bmd["time_utc"] == "2025-04-07T11:00:00+00:00" and bmd["time_local"] == "2025-04-07T20:00:00"
    assert bmd["gps_source"] == "interpolated"  # 20:00 sits between Shibuya anchors
    # HDR + slo-mo detection
    assert a["IMG_0005.MOV"]["hdr"] == "hlg" and a["IMG_0005.MOV"]["bit_depth"] == 10
    assert a["IMG_0006.MOV"]["is_slomo"] == 1 and a["IMG_0006.MOV"]["capture_fps"] == 120
    # Live Photo pairing (same stem + time)
    live = a["IMG_0004.HEIC"]
    assert live["companion_hash"] == a["IMG_0004.MOV"]["hash"]
    assert a["IMG_0004.MOV"]["kind"] == "live_motion" and a["IMG_0004.MOV"]["exclude_reason"] == "live_motion"
    # Screenshots / screen recordings are excluded
    assert a["Screenshot 2025-04-05.PNG"]["kind"] == "screenshot"
    assert a["RPReplay_Final1712.mp4"]["kind"] == "screen_recording"
    usable = {x["path"].rsplit("/", 1)[-1] for x in cat.usable_assets()}
    assert "Screenshot 2025-04-05.PNG" not in usable and "IMG_0004.MOV" not in usable
    # a second country with its own offset
    paris = a["IMG_0101.JPG"]
    assert paris["tz_offset_min"] == 120 and paris["time_utc"] == "2025-04-12T07:00:00+00:00"
    assert snapshot(media_root) == before


def test_ingest_event_without_gps(tmp_path, event_root):
    cfg = make_config(tmp_path, [event_root])
    cat = Catalog(cfg.catalog_path)
    rep = ingest(cfg, cat)
    assert rep.scanned == 10 and not rep.errors
    assets = cat.assets()
    assert all(a["lat"] is None for a in assets)
    assert {a["tz_offset_min"] for a in assets} == {120}


def test_ingest_is_incremental(tmp_path, media_root):
    cfg = make_config(tmp_path, [media_root])
    cat = Catalog(cfg.catalog_path)
    first = ingest(cfg, cat)
    second = ingest(cfg, cat)
    assert first.hashed == 20 and first.new_assets == 20
    assert second.hashed == 0 and second.new_assets == 0
    assert len(cat.assets()) == 20


def test_content_identifier_pairing():
    t = datetime(2025, 4, 5, tzinfo=UTC)
    items = [
        {"hash": "p", "path": "/a/IMG_1.HEIC", "base_kind": "photo", "content_id": "X", "utc": t, "duration": None},
        {"hash": "v", "path": "/b/other.MOV", "base_kind": "video", "content_id": "X", "utc": t, "duration": 2.5},
        {"hash": "w", "path": "/a/IMG_2.MOV", "base_kind": "video", "content_id": None, "utc": t, "duration": 30},
    ]
    assert _pair_live_photos(items, 4) == {"p": "v"}


def test_parse_dt_variants():
    dt, aware = parse_dt("2025:04:05 06:12:30.120+09:00")
    assert aware and dt.utcoffset().total_seconds() == 9 * 3600 and dt.microsecond == 120000
    dt, aware = parse_dt("2025:04:05 06:12:30", subsec="45")
    assert not aware and dt.microsecond == 450000
    assert parse_dt("0000:00:00 00:00:00") == (None, False)
    rt = RawTime(naive=datetime(2025, 1, 1, 10), source="exif_naive")
    assert RawTime.from_json(json.loads(json.dumps(rt.to_json()))).naive == rt.naive
