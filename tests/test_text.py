from __future__ import annotations

import logging
import os
import shutil
import uuid
from pathlib import Path

import pytest
from fontTools.ttLib import TTFont
from PIL import features

from sanjaya import text as T
from sanjaya.config import Config

LATIN_CANDIDATES = [
    "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]
CJK_CANDIDATES = [
    "/usr/share/fonts/google-noto-sans-cjk-fonts/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
]
LONG_HOOK = ("The most underrated weekend of the whole trip: hidden temples, steaming tofu, "
             "and a thousand red gates glowing at sunrise that you will never forget")


def _covers(path: str, chars: str) -> bool:
    try:
        with TTFont(path, fontNumber=0, lazy=True) as tt:
            cmap = tt.getBestCmap() or {}
    except Exception:
        return False
    return all(ord(c) in cmap for c in chars if not c.isspace())


def _first_font(candidates: list[str], families: list[str], chars: str) -> str | None:
    for p in candidates:
        if os.path.isfile(p) and _covers(p, chars):
            return p
    for fam in families:
        face = T.resolve_font(fam)
        if face is not None and face.index == 0 and _covers(face.path, chars):
            return face.path
    return None


@pytest.fixture(scope="module")
def latin_font() -> str:
    p = _first_font(LATIN_CANDIDATES, ["Noto Sans", "DejaVu Sans"], "Tokyo")
    if p is None:
        pytest.skip("no Latin font found on this machine")
    return p


@pytest.fixture(scope="module")
def cjk_font() -> str:
    p = _first_font(CJK_CANDIDATES, ["Noto Sans CJK JP"], "東京へ行こう")
    if p is None:
        pytest.skip("no CJK font with kana found on this machine")
    return p


def _cfg(tmp_path: Path, **fonts) -> Config:
    data: dict = {"workdir": str(tmp_path)}
    if fonts:
        data["fonts"] = fonts
    return Config.model_validate(data)


def _font_cfg(tmp_path: Path, latin: str) -> Config:
    return _cfg(tmp_path, by_script={"latin": latin}, default=latin, fallback=[latin])


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("Hello, world 2025!", None, ["latin"]),
        ("ひらがな と カタカナ", None, ["cjk_ja"]),
        ("東京", "zh", ["cjk_sc"]),
        ("東京", "zh-Hans", ["cjk_sc"]),
        ("東京", "zh-TW", ["cjk_tc"]),
        ("東京", "zh_Hant_HK", ["cjk_tc"]),
        ("東京", "ja", ["cjk_ja"]),
        ("東京", "en", ["cjk_ja"]),
        ("東京", "ko", ["cjk_ko"]),
        ("東京へ行く", "zh", ["cjk_ja"]),
        ("서울 여행", None, ["cjk_ko"]),
        ("韓國 서울", "zh", ["cjk_ko"]),
        ("กรุงเทพมหานคร", None, ["thai"]),
        ("नमस्ते भारत", None, ["devanagari"]),
        ("مرحبا بكم", None, ["arabic"]),
        ("שלום ירושלים", None, ["hebrew"]),
        ("Привет, Москва", None, ["cyrillic"]),
        ("Αθήνα", None, ["greek"]),
        ("Trip to 東京 and Москва", "ja", ["latin", "cjk_ja", "cyrillic"]),
        ("Москва — Athens Αθήνα 🎉", None, ["cyrillic", "latin", "greek"]),
        ("🎉 2025 !? … ", None, []),
    ],
)
def test_detect_scripts(text, language, expected):
    assert T.detect_scripts(text, language) == expected


def test_resolve_font_explicit_path(latin_font):
    face = T.resolve_font(latin_font)
    assert face is not None and face.path == latin_font
    assert T.resolve_font(f"{latin_font}#0") == T.FontFace(latin_font, 0)
    assert T.resolve_font("/nonexistent/dir/Font-Bold.ttf") is None


def test_resolve_font_rejects_unknown_family():
    assert T.resolve_font(f"Sanjaya Missing Family {uuid.uuid4().hex}") is None
    # fc-match always returns *something*; only the requested family (plus style words) is accepted.
    assert T._family_matches("Noto Sans", ["Noto Sans", "Noto Sans Bold"])
    assert not T._family_matches("Noto Sans", ["DejaVu Sans"])
    assert not T._family_matches("Noto Sans", ["Noto Sans CJK JP"])


def test_resolve_font_filename_search_without_fontconfig(tmp_path, monkeypatch, latin_font):
    if not latin_font.lower().endswith(".ttf"):
        pytest.skip("needs a single-face .ttf to copy")
    fonts = tmp_path / "fonts"
    fonts.mkdir()
    for name in ("SanjayaTest-Regular.ttf", "SanjayaTest-BoldItalic.ttf", "SanjayaTest-Bold.ttf"):
        shutil.copy(latin_font, fonts / name)
    monkeypatch.setattr(T, "_fc_match", lambda *a: None)
    monkeypatch.setattr(T, "_FONT_DIRS", (str(fonts),))
    T._font_files.cache_clear()
    T.resolve_font.cache_clear()
    try:
        assert T.resolve_font("Sanjaya Test", "Bold") == T.FontFace(str(fonts / "SanjayaTest-Bold.ttf"), 0)
        assert T.resolve_font("Sanjaya Test", "Regular") == T.FontFace(str(fonts / "SanjayaTest-Regular.ttf"), 0)
        assert T.resolve_font("Sanjaya", "Bold") is None
    finally:
        T._font_files.cache_clear()
        T.resolve_font.cache_clear()


def test_resolve_font_via_fc_match_rejects_substitution(tmp_path, monkeypatch, latin_font):
    fake = tmp_path / "bin" / "fc-match"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\nprintf \'%s\\n%s\\n%s\' "$FAKE_FC_FILE" 0 "$FAKE_FC_FAMILY"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("FAKE_FC_FILE", latin_font)
    T.resolve_font.cache_clear()
    try:
        monkeypatch.setenv("FAKE_FC_FAMILY", "Sanjaya Sans,Sanjaya Sans Bold")
        assert T.resolve_font("Sanjaya Sans") == T.FontFace(latin_font, 0)
        T.resolve_font.cache_clear()
        monkeypatch.setenv("FAKE_FC_FAMILY", "DejaVu Sans")  # fontconfig's silent substitution
        monkeypatch.setattr(T, "_FONT_DIRS", ())
        T._font_files.cache_clear()
        assert T.resolve_font("Sanjaya Sans") is None
    finally:
        T.resolve_font.cache_clear()
        T._font_files.cache_clear()


def test_font_chain_picks_cjk_face_for_japanese(tmp_path, latin_font, cjk_font):
    cfg = _cfg(tmp_path, by_script={"latin": latin_font, "cjk_ja": cjk_font}, default=latin_font, fallback=[])
    text = "Tokyo 東京へ行こう"
    chain = T.FontChain(cfg, text, 48)
    runs = chain.runs(text)
    assert "".join(t for t, _f in runs) == text
    by_text = {t.strip(): f.path for t, f in runs}
    assert by_text["Tokyo"] == latin_font
    assert by_text["東京へ行こう"] == cjk_font


def test_font_chain_falls_back_by_glyph_coverage(tmp_path, latin_font, cjk_font):
    # The configured Japanese font is missing; kana/kanji still reach a face whose cmap covers them.
    cfg = _cfg(tmp_path, by_script={"cjk_ja": f"/missing/{uuid.uuid4().hex}.ttc"}, default=latin_font,
               fallback=[cjk_font])
    chain = T.FontChain(cfg, "京都 Kyoto", 40)
    runs = chain.runs("京都 Kyoto")
    assert runs[0][0].strip() == "京都" and runs[0][1].path == cjk_font
    assert runs[-1][0] == "Kyoto" and runs[-1][1].path == latin_font


def test_line_breaking_rules():
    assert T._segments("hello big world") == ["hello ", "big ", "world"]
    segs = T._segments("東京へ行こう。「京都」！")
    assert all(s[0] not in "。」！" for s in segs)
    assert all(s[-1] != "「" for s in segs)
    assert "".join(segs) == "東京へ行こう。「京都」！"
    # Balancing: no lone orphan word on the last line when the lines can be evened out.
    words = T._segments("aaa bbb ccc ddd eee")
    greedy = T._wrap(words, len, 16)
    assert greedy == ["aaa bbb ccc ddd", "eee"]
    assert T._balanced(words, len, 16, greedy) == ["aaa bbb ccc", "ddd eee"]


def _assert_drawn(img, boxes):
    alpha = img.getchannel("A")
    for b in boxes:
        assert b.x1 > b.x0 and b.y1 > b.y0
        assert alpha.crop((b.x0, b.y0, b.x1, b.y1)).getextrema()[1] > 0


@pytest.mark.parametrize(("width", "height"), [(1080, 1920), (270, 480)])
def test_render_overlay_long_hook_stays_in_safe_zone(tmp_path, latin_font, width, height):
    cfg = _font_cfg(tmp_path, latin_font)
    items = [T.TextItem(LONG_HOOK, "hook"), T.TextItem("Fushimi Inari Taisha, Kyoto", "label", "lower")]
    img, boxes = T.render_overlay(width, height, items, cfg)
    assert img.mode == "RGBA" and img.size == (width, height)
    assert [b.role for b in boxes] == ["hook", "label"]
    assert T.check_safe_zone(boxes, width, height, cfg.reel.safe_zone) == []
    _assert_drawn(img, boxes)
    hook, label = boxes
    sz = cfg.reel.safe_zone
    assert hook.y0 < height * (sz.top + 0.05)  # anchored to the top of the safe area
    assert label.y0 > hook.y1
    assert label.y1 > height * (1 - sz.bottom - 0.05)  # anchored to the bottom of the safe area
    assert label.x0 < width * (sz.side + 0.03)  # left-aligned at the side margin


def test_render_overlay_title_in_central_grid(tmp_path, latin_font):
    cfg = _font_cfg(tmp_path, latin_font)
    w, h = 1080, 1920
    img, boxes = T.render_overlay(w, h, [T.TextItem("Spring in Kyoto", "title")], cfg)
    (title,) = boxes
    assert T.check_safe_zone(boxes, w, h, cfg.reel.safe_zone) == []
    assert h * 0.125 <= title.y0 and title.y1 <= h * 0.875
    assert abs((title.x0 + title.x1) / 2 - w / 2) <= 0.02 * w
    _assert_drawn(img, boxes)


def test_check_safe_zone_reports_violations(tmp_path):
    cfg = _cfg(tmp_path)
    bad = [T.TextBox("hook", "x", 0, 0, 1080, 1900), T.TextBox("title", "y", 100, 300, 900, 1800)]
    problems = T.check_safe_zone(bad, 1080, 1920, cfg.reel.safe_zone)
    assert len(problems) >= 4 and any("3:4" in p for p in problems)


def test_render_with_missing_fonts_falls_back(tmp_path, caplog):
    tag = uuid.uuid4().hex
    cfg = _cfg(tmp_path, by_script={"latin": f"Missing Latin {tag}"}, default=f"Missing Default {tag}",
               fallback=[f"/missing/{tag}.ttf"])
    with caplog.at_level(logging.WARNING, logger="sanjaya"):
        img, boxes = T.render_overlay(270, 480, [T.TextItem("Hello from nowhere 🚀", "hook")], cfg)
    assert len(boxes) == 1
    assert T.check_safe_zone(boxes, 270, 480, cfg.reel.safe_zone) == []
    _assert_drawn(img, boxes)
    assert any(tag in r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING)


def test_warn_if_shaping_missing():
    assert T.warn_if_shaping_missing("Hello Kyoto") is False
    if features.check("raqm"):
        assert T.warn_if_shaping_missing("مرحبا") is False
    else:
        assert T.warn_if_shaping_missing("مرحبا") is True
