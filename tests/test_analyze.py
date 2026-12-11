from __future__ import annotations

import json

import httpx
import pytest

from conftest import make_config
from fixtures import snapshot
from sanjaya import places
from sanjaya.analyze import analyze
from sanjaya.catalog import Catalog
from sanjaya.config import LLMCfg, ModelCfg
from sanjaya.ingest import ingest
from sanjaya.llm import LLMClient, LLMError, extract_json, grammar_schema
from sanjaya.prompts import TAG_PROMPT_VERSION
from sanjaya.schemas import EDLPlan, MediaTags


def test_analyze_and_tag(tmp_path, media_root, mock_llm, geonames_server):
    before = snapshot(media_root)
    cfg = make_config(tmp_path, [media_root], mock_llm.url, geonames_server.url)
    cat = Catalog(cfg.catalog_path)
    ingest(cfg, cat)
    rep = analyze(cfg, cat)
    assert not rep.errors, rep.errors
    assert rep.photos >= 9 and rep.videos >= 6
    by = {a["path"].rsplit("/", 1)[-1]: a for a in cat.assets()}

    # shot detection splits the two-shot clip near 2.0 s
    shots = cat.shots(by["IMG_0011.MOV"]["hash"])
    assert len(shots) == 2 and abs(shots[1]["start"] - 2.0) < 0.25
    for s in shots:
        extra = json.loads(s["json"])
        assert s["start"] <= s["win_start"] < s["win_end"] <= s["end"]
        assert extra["sheet"] and extra["track"]
    # pre-filter metrics
    m = cat.metrics(by["IMG_0001.HEIC"]["hash"])
    assert m["sharpness"] > 10 and 0 < m["brightness"] < 1 and m["phash"]
    # burst / near-duplicate grouping (identical seed images two seconds apart)
    a, b = cat.metrics(by["IMG_0008.JPG"]["hash"]), cat.metrics(by["IMG_0009.JPG"]["hash"])
    assert a["dup_group"] and a["dup_group"] == b["dup_group"] and {a["dup_rank"], b["dup_rank"]} == {0, 1}
    # tags: photos once, videos per shot, cached by model + prompt version
    tagger = cfg.llm.tagger.model
    t = cat.get_tag(by["IMG_0001.HEIC"]["hash"], -1, tagger, TAG_PROMPT_VERSION)
    assert t["camera_motion"] == "photo" and t["best_moment_s"] == 0
    vt = cat.get_tag(by["IMG_0011.MOV"]["hash"], 1, tagger, TAG_PROMPT_VERSION)
    assert shots[1]["start"] <= vt["best_moment_s"] <= shots[1]["end"]
    assert cat.get_tag(by["Screenshot 2025-04-05.PNG"]["hash"], -1, tagger, TAG_PROMPT_VERSION) is None
    # place hint from the offline index reached the tagger prompt (no network involved)
    prompts = [json.dumps(c["messages"]) for c in mock_llm.calls]
    assert any("Fushimi Inari Taisha" in p for p in prompts)
    # thinking disabled and schema constrained for the tagger
    call = mock_llm.calls[0]
    assert call["chat_template_kwargs"] == {"enable_thinking": False}
    assert call["response_format"]["type"] == "json_schema"
    n_calls = len(mock_llm.calls)
    analyze(cfg, cat)  # cached: no new calls
    assert len(mock_llm.calls) == n_calls
    assert snapshot(media_root) == before


def test_places_detect_download_and_lookup(tmp_path, media_root, geonames_server):
    cfg = make_config(tmp_path, [media_root], geonames_url=geonames_server.url)
    cat = Catalog(cfg.catalog_path)
    ingest(cfg, cat)
    # countries detected offline from GPS (time-zone polygons), no coordinates sent anywhere
    assert places.detect_countries(cfg, cat) == {"JP": 13, "FR": 3}
    assert places.ensure_places(cfg, cat) == ["JP", "FR"]
    assert not any("," in r or "." in r.split("/")[-1].replace(".zip", "").replace(".txt", "")
                   for r in geonames_server.requested)
    assert {r.rsplit("/", 1)[-1] for r in geonames_server.requested} >= {"JP.zip", "FR.zip", "countryInfo.txt"}
    idx = places.PlaceIndex.open(cfg)
    p = idx.lookup(34.9672, 135.7726)
    assert p.landmark == "Fushimi Inari Taisha" and p.landmark_local == "伏見稲荷大社"
    assert p.landmark_kind == "shrine" and p.city == "Kyoto" and p.prefecture == "Kyoto"
    assert p.country == "Japan" and p.country_code == "JP"
    f = idx.lookup(48.8584, 2.2945)
    assert f.landmark == "Eiffel Tower" and f.landmark_local == "Tour Eiffel" and f.landmark_kind == "tower"
    assert f.city == "Paris" and f.country == "France" and f.prefecture == "Île-de-France"
    m = idx.lookup(48.8867, 2.3431)
    assert m.landmark == "Sacré-Cœur" and m.landmark_kind == "church"
    # second run: nothing re-downloaded or rebuilt
    n = len(geonames_server.requested)
    places.ensure_places(cfg, cat)
    assert len(geonames_server.requested) == n
    assert places.assign_places(cfg, cat) == 18  # 16 EXIF + 2 interpolated
    s = idx.lookup(35.6595, 139.7005)
    assert s.city == "Tokyo" and s.neighborhood == "Shibuya" and s.landmark is None
    o = idx.lookup(34.6687, 135.5013)
    assert o.city == "Osaka" and o.prefecture == "Osaka" and o.neighborhood == "Dōtonbori"


def test_cities500_layer_added_to_existing_index(tmp_path, media_root, geonames_server):
    cfg = make_config(tmp_path, [media_root], geonames_url=geonames_server.url)
    cat = Catalog(cfg.catalog_path)
    ingest(cfg, cat)
    places.ensure_places(cfg, cat)
    assert not (places.gn_dir(cfg) / "cities500.zip").exists()
    cfg.places.cities500 = True  # enabled later: fetched even though no country dump is missing
    places.ensure_places(cfg, cat)
    assert "cities500" in places.built_sources(cfg)
    g = places.PlaceIndex.open(cfg).lookup(49.0758, 1.5339)
    assert g.city == "Giverny" and g.country == "France"


def test_osm_geojsonseq_parser():
    lines = [
        "\x1e" + json.dumps({"type": "Feature", "id": "w1", "geometry": {"type": "Polygon", "coordinates": [[[135.0, 35.0], [135.002, 35.0], [135.002, 35.002], [135.0, 35.002]]]},
                             "properties": {"name": "清水寺", "name:en": "Kiyomizu-dera", "amenity": "place_of_worship", "religion": "buddhist"}}),
        json.dumps({"type": "Feature", "id": "n2", "geometry": {"type": "Point", "coordinates": [139.7, 35.6]},
                    "properties": {"name": "Shibuya Sky", "tourism": "viewpoint"}}),
        json.dumps({"type": "Feature", "geometry": {"type": "Point", "coordinates": [1, 2]}, "properties": {"shop": "x"}}),
    ]
    rows = list(places.parse_geojsonseq(lines))
    assert [r["fcode"] for r in rows] == ["TMPL", "VIEW"]
    assert rows[0]["en"] == "Kiyomizu-dera" and abs(rows[0]["lat"] - 35.0008) < 1e-3


def test_grammar_schema_is_inlined_and_strict():
    s = grammar_schema(EDLPlan)
    dumped = json.dumps(s)
    assert "$ref" not in dumped and "$defs" not in dumped and '"title"' not in dumped
    assert set(s["required"]) == set(s["properties"])
    slot = s["properties"]["slots"]["items"]
    assert slot["additionalProperties"] is False and "minimum" not in slot["properties"]["in_s"]
    tags = grammar_schema(MediaTags)
    assert tags["properties"]["subject_x"]["maximum"] == 100


def test_extract_json_tolerates_fences_and_think():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('<think>hmm {"x":2}</think> {"a": 2}') == {"a": 2}


def test_llm_retries_invalid_json_then_succeeds():
    replies = iter(['{"shape": "hexagon", "color": "red"}', '{"shape": "circle", "color": "red"}'])
    seen = []

    def handler(request: httpx.Request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": next(replies)}}]})

    from sanjaya.schemas import SmokeTest

    client = LLMClient(LLMCfg(max_retries=2), transport=httpx.MockTransport(handler))
    res = client.chat(ModelCfg(model="m"), [{"role": "user", "content": "hi"}], SmokeTest)
    assert res.parsed.shape == "circle" and res.attempts == 2
    assert "invalid" in seen[1]["messages"][-1]["content"]


def test_llm_gives_up_on_server_errors(monkeypatch):
    import sanjaya.llm as llm_mod

    async def nosleep(_):
        return None

    monkeypatch.setattr(llm_mod.asyncio, "sleep", nosleep)
    client = LLMClient(LLMCfg(max_retries=1), transport=httpx.MockTransport(lambda r: httpx.Response(503, text="loading")))
    with pytest.raises(LLMError):
        client.chat(ModelCfg(model="m"), [{"role": "user", "content": "hi"}])


def test_router_unload_all(mock_llm):
    mock_llm.models["Qwen3.5-9B-UD-Q4_K_XL"] = "loaded"
    client = LLMClient(LLMCfg(base_url=mock_llm.url))
    assert client.health()
    assert client.unload_all() == ["Qwen3.5-9B-UD-Q4_K_XL"]
    assert mock_llm.unloads == ["Qwen3.5-9B-UD-Q4_K_XL"]
