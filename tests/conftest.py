from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from fixtures import geonames_zips, make_media  # noqa: E402
from mockllm import MockLLM  # noqa: E402

from sakuga.config import Config  # noqa: E402

REQUIRED_TOOLS = ("ffmpeg", "ffprobe", "exiftool")


def pytest_collection_modifyitems(config, items):
    missing = [t for t in REQUIRED_TOOLS if not shutil.which(t)]
    if missing:
        skip = pytest.mark.skip(reason=f"missing tools: {missing}")
        for it in items:
            it.add_marker(skip)


@pytest.fixture(scope="session")
def media_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("media")
    make_media(root)
    return root


@pytest.fixture()
def mock_llm():
    m = MockLLM()
    url = m.start()
    m.url = url
    yield m
    m.stop()


def make_config(tmp: Path, sources: list[Path], llm_url: str | None = None, **over) -> Config:
    data = {
        "workdir": str(tmp / "work"),
        "sources": [str(s) for s in sources],
        "organize": {"library": str(tmp / "library")},
        "analyze": {"workers": 2, "proxy_short_side": 240, "contact_frames": 4},
        "ingest": {"workers": 4},
        "reel": {"width": 270, "height": 480, "fps": 30, "duration_s": 6.0, "crf": 26, "preset": "ultrafast",
                 "render_workers": 2},
        "music": {"beat_backend": "dsp"},
        "llm": {"base_url": llm_url or "http://127.0.0.1:9/v1", "max_retries": 2, "timeout_s": 30},
    }
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(data.get(k), dict):
            data[k].update(v)
        else:
            data[k] = v
    cfg = Config.model_validate(data)
    cfg.ensure_dirs()
    geonames_zips(cfg.places_dir)
    return cfg
