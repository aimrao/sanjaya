from __future__ import annotations

from typer.testing import CliRunner

from sanjaya import cli
from sanjaya.config import load_config
from sanjaya.doctor import doctor


def _reset():
    cli.state._cfg = None
    cli.state.collection = cli.state.config = cli.state.workdir = None


def test_init_collections_and_config_merge(tmp_path, monkeypatch, event_root):
    monkeypatch.setenv("SANJAYA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    (tmp_path / "xdg" / "sanjaya").mkdir(parents=True)
    (tmp_path / "xdg" / "sanjaya" / "config.toml").write_text(
        '[llm.tagger]\nmodel = "my-tagger"\n[reel]\ncrf = 19\n')
    runner = CliRunner()
    _reset()
    r = runner.invoke(cli.app, ["init", "party", "--kind", "event", "--title", "Birthday", "-s", str(event_root),
                                "--person", "Mira", "--language", "de"])
    assert r.exit_code == 0, r.output
    cfg = load_config(collection="party")
    assert cfg.collection.kind == "event" and cfg.collection.people == ["Mira"] and cfg.collection.language == "de"
    assert cfg.llm.tagger.model == "my-tagger" and cfg.reel.crf == 19  # global config merged
    assert cfg.workdir == tmp_path / "home" / "collections" / "party"
    assert cfg.sources == [event_root.resolve()]
    _reset()
    r = runner.invoke(cli.app, ["collections"])
    assert "party" in r.output and "Birthday" in r.output
    _reset()
    r = runner.invoke(cli.app, ["-c", "party", "ingest"])
    assert r.exit_code == 0 and "scanned 10" in r.output, r.output
    _reset()
    r = runner.invoke(cli.app, ["-c", "party", "status"])
    assert "assets_by_kind" in r.output
    _reset()
    assert runner.invoke(cli.app, ["init", "party"]).exit_code == 1  # never overwrite a collection


def test_doctor_with_mock_router(tmp_path, mock_llm):
    from conftest import make_config

    cfg = make_config(tmp_path, [tmp_path], mock_llm.url)
    checks = {c.name: c for c in doctor(cfg)}
    assert checks["llama-server"].status == "ok"
    assert checks["model tagger"].status == "ok" and checks["model director"].status == "ok"
    assert checks["vision smoke tagger"].status == "ok" and checks["vision smoke director"].status == "ok"
    assert checks["exiftool"].status == "ok" and checks["ffmpeg"].status == "ok"
    assert checks["ffmpeg filters"].status == "ok"
    smoke = [c for c in mock_llm.calls if c["response_format"]["json_schema"]["name"] == "SmokeTest"]
    assert len(smoke) == 2 and {c["model"] for c in smoke} == {cfg.llm.tagger.model, cfg.llm.director.model}
    cfg.llm.director.model = "missing-model"
    assert {c.name: c for c in doctor(cfg)}["model director"].status == "fail"
