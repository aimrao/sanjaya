"""Text overlays for reels: script detection, font resolution with per-glyph fallback, and rendering.

Overlays are drawn with Pillow into transparent RGBA images the size of the video and composited by
ffmpeg (Homebrew/Fedora ffmpeg builds may lack ``drawtext``). Nothing here is tied to one language:
the script of every run of text is detected and mapped to a font (``[fonts]`` in the config), glyphs a
face lacks fall back along a chain of faces, and lines are wrapped per script (spaces for Latin-like
scripts, between characters for CJK/Thai/Khmer/Lao/Myanmar).

Fonts on Fedora (``sudo dnf install ...``):

* ``google-noto-sans-fonts`` -- Noto Sans (Latin, Greek, Cyrillic)
* ``google-noto-sans-cjk-fonts`` -- one ``.ttc`` per weight covering Japanese, Korean, Simplified and
  Traditional Chinese and Hong Kong; family names "Noto Sans CJK JP", "... KR", "... SC", "... TC", "... HK"
* ``google-noto-sans-thai-fonts``, ``google-noto-sans-devanagari-fonts``,
  ``google-noto-sans-arabic-fonts``, ``google-noto-sans-hebrew-fonts`` and, in general,
  ``google-noto-sans-<script>-fonts`` (e.g. ``google-noto-sans-bengali-fonts``,
  ``google-noto-sans-tamil-fonts``, ``google-noto-sans-khmer-fonts``)
* ``libraqm`` -- complex-script shaping and bidi (Arabic, Hebrew, Indic scripts, Thai, Khmer, ...).
  Pillow loads it at runtime; check with ``python -c "from PIL import features; print(features.check('raqm'))"``.

Family names are resolved with fontconfig (``fc-match``); where that is unavailable (e.g. macOS without
Homebrew fontconfig) the usual font directories are searched by file name. Font file paths (optionally
``path.ttc#<index>``) are accepted anywhere a family name is.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import shutil
import subprocess
import threading
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, features

from .util import log

__all__ = [
    "FontChain",
    "FontFace",
    "TextBox",
    "TextItem",
    "check_safe_zone",
    "detect_scripts",
    "render_overlay",
    "resolve_font",
    "warn_if_shaping_missing",
]

# --------------------------------------------------------------------------------------------------
# Script detection
# --------------------------------------------------------------------------------------------------

# Block-level ranges; only letters (Unicode category L*) are classified, so digits, punctuation,
# symbols/emoji and spaces inside these blocks are ignored. "han"/"kana"/"hangul"/"bopomofo" are
# resolved to the regional cjk_* keys afterwards.
_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0000, 0x02AF, "latin"),
    (0x0370, 0x03FF, "greek"),
    (0x0400, 0x052F, "cyrillic"),
    (0x0530, 0x058F, "armenian"),
    (0x0590, 0x05FF, "hebrew"),
    (0x0600, 0x06FF, "arabic"),
    (0x0700, 0x074F, "syriac"),
    (0x0750, 0x077F, "arabic"),
    (0x0780, 0x07BF, "thaana"),
    (0x07C0, 0x07FF, "nko"),
    (0x0860, 0x086F, "syriac"),
    (0x0870, 0x08FF, "arabic"),
    (0x0900, 0x097F, "devanagari"),
    (0x0980, 0x09FF, "bengali"),
    (0x0A00, 0x0A7F, "gurmukhi"),
    (0x0A80, 0x0AFF, "gujarati"),
    (0x0B00, 0x0B7F, "oriya"),
    (0x0B80, 0x0BFF, "tamil"),
    (0x0C00, 0x0C7F, "telugu"),
    (0x0C80, 0x0CFF, "kannada"),
    (0x0D00, 0x0D7F, "malayalam"),
    (0x0D80, 0x0DFF, "sinhala"),
    (0x0E00, 0x0E7F, "thai"),
    (0x0E80, 0x0EFF, "lao"),
    (0x0F00, 0x0FFF, "tibetan"),
    (0x1000, 0x109F, "myanmar"),
    (0x10A0, 0x10FF, "georgian"),
    (0x1100, 0x11FF, "hangul"),
    (0x1200, 0x139F, "ethiopic"),
    (0x13A0, 0x13FF, "cherokee"),
    (0x1400, 0x167F, "canadian_aboriginal"),
    (0x1780, 0x17FF, "khmer"),
    (0x1800, 0x18AF, "mongolian"),
    (0x18B0, 0x18FF, "canadian_aboriginal"),
    (0x19E0, 0x19FF, "khmer"),
    (0x1B00, 0x1B7F, "balinese"),
    (0x1B80, 0x1BBF, "sundanese"),
    (0x1C50, 0x1C7F, "ol_chiki"),
    (0x1C80, 0x1C8F, "cyrillic"),
    (0x1C90, 0x1CBF, "georgian"),
    (0x1D00, 0x1DBF, "latin"),
    (0x1E00, 0x1EFF, "latin"),
    (0x1F00, 0x1FFF, "greek"),
    (0x2070, 0x209F, "latin"),
    (0x2C60, 0x2C7F, "latin"),
    (0x2D00, 0x2D2F, "georgian"),
    (0x2D30, 0x2D7F, "tifinagh"),
    (0x2D80, 0x2DDF, "ethiopic"),
    (0x2DE0, 0x2DFF, "cyrillic"),
    (0x3005, 0x3007, "han"),
    (0x3021, 0x3029, "han"),
    (0x3038, 0x303B, "han"),
    (0x3040, 0x30FF, "kana"),
    (0x3100, 0x312F, "bopomofo"),
    (0x3130, 0x318F, "hangul"),
    (0x31A0, 0x31BF, "bopomofo"),
    (0x31F0, 0x31FF, "kana"),
    (0x3400, 0x4DBF, "han"),
    (0x4E00, 0x9FFF, "han"),
    (0xA000, 0xA4CF, "yi"),
    (0xA500, 0xA63F, "vai"),
    (0xA640, 0xA69F, "cyrillic"),
    (0xA720, 0xA7FF, "latin"),
    (0xA8E0, 0xA8FF, "devanagari"),
    (0xA960, 0xA97F, "hangul"),
    (0xA980, 0xA9DF, "javanese"),
    (0xA9E0, 0xA9FF, "myanmar"),
    (0xAA60, 0xAA7F, "myanmar"),
    (0xAB00, 0xAB2F, "ethiopic"),
    (0xAB30, 0xAB6F, "latin"),
    (0xAB70, 0xABBF, "cherokee"),
    (0xAC00, 0xD7FF, "hangul"),
    (0xF900, 0xFAFF, "han"),
    (0xFB00, 0xFB06, "latin"),
    (0xFB13, 0xFB17, "armenian"),
    (0xFB1D, 0xFB4F, "hebrew"),
    (0xFB50, 0xFDFF, "arabic"),
    (0xFE70, 0xFEFF, "arabic"),
    (0xFF66, 0xFF9F, "kana"),
    (0xFFA0, 0xFFDC, "hangul"),
    (0x1B000, 0x1B16F, "kana"),
    (0x20000, 0x3134F, "han"),
)
_RANGE_STARTS = [r[0] for r in _SCRIPT_RANGES]

# Conventional font for scripts missing from ``fonts.by_script`` (Fedora: google-noto-sans-<script>-fonts).
_NOTO_FAMILY: dict[str, str] = {
    "latin": "Noto Sans", "greek": "Noto Sans", "cyrillic": "Noto Sans",
    "cjk_ja": "Noto Sans CJK JP", "cjk_ko": "Noto Sans CJK KR", "cjk_sc": "Noto Sans CJK SC",
    "cjk_tc": "Noto Sans CJK TC", "thai": "Noto Sans Thai", "devanagari": "Noto Sans Devanagari",
    "bengali": "Noto Sans Bengali", "tamil": "Noto Sans Tamil", "arabic": "Noto Sans Arabic",
    "hebrew": "Noto Sans Hebrew", "georgian": "Noto Sans Georgian", "armenian": "Noto Sans Armenian",
    "khmer": "Noto Sans Khmer", "lao": "Noto Sans Lao", "myanmar": "Noto Sans Myanmar",
    "sinhala": "Noto Sans Sinhala", "ethiopic": "Noto Sans Ethiopic", "gurmukhi": "Noto Sans Gurmukhi",
    "gujarati": "Noto Sans Gujarati", "oriya": "Noto Sans Oriya", "telugu": "Noto Sans Telugu",
    "kannada": "Noto Sans Kannada", "malayalam": "Noto Sans Malayalam", "tibetan": "Noto Serif Tibetan",
    "syriac": "Noto Sans Syriac", "thaana": "Noto Sans Thaana", "nko": "Noto Sans NKo",
    "mongolian": "Noto Sans Mongolian", "cherokee": "Noto Sans Cherokee",
    "canadian_aboriginal": "Noto Sans Canadian Aboriginal", "javanese": "Noto Sans Javanese",
    "balinese": "Noto Sans Balinese", "sundanese": "Noto Sans Sundanese", "ol_chiki": "Noto Sans Ol Chiki",
    "tifinagh": "Noto Sans Tifinagh", "yi": "Noto Sans Yi", "vai": "Noto Sans Vai",
}

_RTL_SCRIPTS = frozenset({"arabic", "hebrew", "syriac", "thaana", "nko"})
_COMPLEX_SCRIPTS = frozenset({
    "arabic", "hebrew", "devanagari", "bengali", "tamil", "thai", "khmer", "lao", "myanmar", "sinhala",
    "gurmukhi", "gujarati", "oriya", "telugu", "kannada", "malayalam", "tibetan", "syriac", "thaana",
    "nko", "mongolian", "javanese", "balinese", "sundanese",
})
# Scripts written without spaces between words: lines may break between characters.
_CHAR_BREAK_SCRIPTS = frozenset({"han", "kana", "bopomofo", "thai", "lao", "khmer", "myanmar"})
_ZH_LANGS = frozenset({"zh", "cmn", "yue", "wuu", "hak", "nan", "gan", "hsn", "cjy", "cdo", "lzh"})


def _raw_script(ch: str) -> str | None:
    cp = ord(ch)
    i = bisect_right(_RANGE_STARTS, cp) - 1
    if i >= 0 and cp <= _SCRIPT_RANGES[i][1]:
        return _SCRIPT_RANGES[i][2]
    return None


def _letter_script(ch: str) -> str | None:
    return _raw_script(ch) if unicodedata.category(ch).startswith("L") else None


def _han_key(language: str | None) -> str:
    tags = [t for t in re.split(r"[-_]", (language or "").strip().lower()) if t]
    primary = tags[0] if tags else ""
    if primary == "ja":
        return "cjk_ja"
    if primary == "ko":
        return "cjk_ko"
    if primary in _ZH_LANGS:
        rest = set(tags[1:])
        if "hant" in rest:
            return "cjk_tc"
        if "hans" in rest:
            return "cjk_sc"
        if rest & {"tw", "hk", "mo"} or primary == "yue":
            return "cjk_tc"
        return "cjk_sc"
    return "cjk_ja"


def _script_keys(raw: list[str], language: str | None) -> dict[str, str]:
    """Map raw script names (in order of appearance) to ``fonts.by_script`` keys."""
    has_kana, has_hangul = "kana" in raw, "hangul" in raw
    if has_kana and has_hangul:
        lang = _han_key(language)
        han = lang if lang in ("cjk_ja", "cjk_ko") else (
            "cjk_ja" if raw.index("kana") < raw.index("hangul") else "cjk_ko")
    elif has_kana:
        han = "cjk_ja"
    elif has_hangul:
        han = "cjk_ko"
    elif "bopomofo" in raw:
        han = "cjk_tc"
    else:
        han = _han_key(language)
    fixed = {"kana": "cjk_ja", "hangul": "cjk_ko", "bopomofo": "cjk_tc", "han": han}
    return {r: fixed.get(r, r) for r in raw}


def _raw_scripts(text: str) -> list[str]:
    raw: list[str] = []
    for ch in text:
        s = _letter_script(ch)
        if s is not None and s not in raw:
            raw.append(s)
    return raw


def detect_scripts(text: str, language: str | None = None) -> list[str]:
    """Script keys (as used in ``fonts.by_script``) in order of first appearance.

    Digits, punctuation, symbols/emoji and spaces are ignored. Kana implies Japanese and Hangul
    Korean; Han-only text picks the regional CJK key from ``language`` (BCP 47: ``ja``, ``ko``,
    ``zh-Hant``/``zh-TW``/``zh-HK``/``zh-MO`` -> Traditional, other ``zh`` -> Simplified, else Japanese).
    """
    raw = _raw_scripts(text)
    keys = _script_keys(raw, language)
    out: list[str] = []
    for r in raw:
        if keys[r] not in out:
            out.append(keys[r])
    return out


# --------------------------------------------------------------------------------------------------
# Warnings and capability checks
# --------------------------------------------------------------------------------------------------

_warned: set[tuple] = set()
_warn_lock = threading.Lock()


def _warn_once(key: tuple, msg: str, *args) -> None:
    with _warn_lock:
        if key in _warned:
            return
        _warned.add(key)
    log.warning(msg, *args)


@functools.cache
def _have_raqm() -> bool:
    try:
        return bool(features.check_feature("raqm"))
    except Exception:  # pragma: no cover - defensive
        return False


def warn_if_shaping_missing(text: str) -> bool:
    """True (and a one-time warning per script) when ``text`` needs complex shaping without libraqm."""
    needs = [s for s in detect_scripts(text) if s in _COMPLEX_SCRIPTS]
    if not needs or _have_raqm():
        return False
    for script in needs:
        _warn_once(
            ("raqm", script),
            "%s text needs complex shaping/bidi but Pillow was built without libraqm; glyphs may be "
            "unjoined or misordered (Fedora: sudo dnf install libraqm)", script,
        )
    return True


def _package_hint(spec: str) -> str | None:
    f = " ".join(spec.split(":")[0].split())
    if re.match(r"(?i)noto sans (mono )?cjk\b", f):
        return "google-noto-sans-cjk-fonts"
    if re.match(r"(?i)noto serif cjk\b", f):
        return "google-noto-serif-cjk-fonts"
    m = re.match(r"(?i)noto (sans|serif)((?: \w+)*)$", f)
    if m:
        return "-".join(["google-noto", m[1].lower(), *m[2].lower().split(), "fonts"])
    if f.lower().startswith("dejavu sans"):
        return "dejavu-sans-fonts"
    return None


# --------------------------------------------------------------------------------------------------
# Font resolution
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FontFace:
    """A font file and the face index inside it (collections; high 16 bits = variable named instance)."""

    path: str
    index: int = 0


_FONT_EXTS = (".ttf", ".otf", ".ttc", ".otc")
_PATH_SPEC = re.compile(r"^(?P<path>.+\.(?:ttf|otf|ttc|otc))(?:#(?P<index>\d+))?$", re.IGNORECASE)
_STYLE_WORDS = re.compile(
    r"^(?:thin|hairline|extralight|ultralight|light|semilight|demilight|book|regular|normal|roman|medium|"
    r"semibold|demibold|bold|extrabold|ultrabold|heavy|black|w\d)+$"
)
_GENERIC_FAMILIES = frozenset({"sans", "sans-serif", "serif", "monospace", "system-ui", "emoji"})
_FONT_DIRS = (
    "/usr/share/fonts", "/usr/local/share/fonts", "~/.local/share/fonts", "~/.fonts",
    "/System/Library/Fonts", "/System/Library/Fonts/Supplemental", "/Library/Fonts", "~/Library/Fonts",
)


def _norm(s: str) -> str:
    return "".join(ch for ch in s.casefold() if ch.isalnum())


@functools.lru_cache(maxsize=512)
def resolve_font(spec: str, weight: str = "Bold") -> FontFace | None:
    """Resolve a family name or font path to a face; None when it is not installed.

    Paths (``.ttf/.otf/.ttc/.otc``, optional ``#<index>``) are used directly; for collections without
    an index the face whose style matches ``weight`` is chosen. Families go through
    ``fc-match`` and silent substitutions are rejected; without fontconfig the usual font
    directories are searched by file name. Results are cached.
    """
    spec = (spec or "").strip()
    if not spec:
        return None
    m = _PATH_SPEC.match(spec)
    if m or "/" in spec or os.sep in spec or spec.startswith("~"):
        path = os.path.expanduser(os.path.expandvars(m["path"] if m else spec))
        if not os.path.isfile(path):
            return None
        if m and m["index"] is not None:
            return FontFace(path, int(m["index"]))
        return FontFace(path, _collection_index_for_weight(path, weight))
    return _fc_match(spec, weight) or _search_font_files(spec, weight)


def _family_matches(requested: str, names: list[str]) -> bool:
    req = _norm(requested)
    if not req:
        return False
    for name in names:
        n = _norm(name)
        if n == req or (n.startswith(req) and _STYLE_WORDS.match(n[len(req):])):
            return True
    return False


def _fc_match(family: str, weight: str) -> FontFace | None:
    exe = shutil.which("fc-match")
    if not exe:
        return None
    pattern = family if ":" in family else f"{family}:style={weight}"
    try:
        res = subprocess.run([exe, "-f", "%{file}\n%{index}\n%{family}", pattern],
                             capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("fc-match %s failed: %s", pattern, e)
        return None
    parts = res.stdout.split("\n")
    if res.returncode != 0 or len(parts) < 3 or not os.path.isfile(parts[0].strip()):
        return None
    path, index, families = parts[0].strip(), parts[1].strip(), parts[2]
    requested = family.split(":")[0].strip()
    if requested.lower() not in _GENERIC_FAMILIES and not _family_matches(requested, families.split(",")):
        log.debug("fc-match substituted %r for %r; treating it as missing", families, requested)
        return None
    return FontFace(path, int(index) if index.isdigit() else 0)


@functools.lru_cache(maxsize=1)
def _font_files() -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for d in _FONT_DIRS:
        root = os.path.expanduser(d)
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for name in sorted(files):
                p = os.path.join(dirpath, name)
                if name.lower().endswith(_FONT_EXTS) and p not in seen:
                    seen.add(p)
                    out.append(p)
    return tuple(out)


@functools.lru_cache(maxsize=256)
def _collection_faces(path: str) -> tuple[tuple[frozenset[str], str], ...]:
    """(normalized family names, normalized style) per face of a .ttc/.otc; () for single fonts."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"ttcf":
                return ()
        from fontTools.ttLib import TTCollection

        coll = TTCollection(path, lazy=True)
        out = []
        for font in coll.fonts:
            name = font["name"]
            fams = frozenset(_norm(name.getDebugName(i) or "") for i in (1, 16)) - {""}
            style = _norm(name.getDebugName(17) or name.getDebugName(2) or "")
            out.append((fams, style))
        coll.close()
        return tuple(out)
    except Exception as e:
        log.debug("cannot read font collection %s: %s", path, e)
        return ()


def _collection_index_for_weight(path: str, weight: str) -> int:
    w = _norm(weight)
    for i, (_fams, style) in enumerate(_collection_faces(path)):
        if style == w:
            return i
    return 0


def _search_font_files(family: str, weight: str) -> FontFace | None:
    fam, w = _norm(family.split(":")[0]), _norm(weight)
    if not fam:
        return None
    best: FontFace | None = None
    best_score = 0
    for path in _font_files():
        stem = re.sub(r"\[[^\]]*\]", "", Path(path).stem)  # NotoSans[wght].ttf (variable)
        base, _, style = stem.rpartition("-") if "-" in stem else (stem, "", "")
        nb, ns, nfull = _norm(base), _norm(style), _norm(stem)
        if ns == "vf":
            ns = ""
        score, index = 0, -1
        if nfull == fam + w or (nb == fam and ns == w):
            score = 4
        elif nfull == fam or (nb == fam and ns in ("", "regular", "book", "normal", "roman")):
            score = 3
        elif nb == fam and _STYLE_WORDS.match(ns):
            score = 2
        elif path.lower().endswith((".ttc", ".otc")) and len(nb) >= 4 and fam.startswith(nb):
            # e.g. NotoSansCJK-Bold.ttc holds "Noto Sans CJK JP/KR/SC/TC/HK"
            faces = _collection_faces(path)
            hits = [i for i, (fams, _s) in enumerate(faces) if fam in fams]
            if hits:
                index = next((i for i in hits if faces[i][1] == w), hits[0])
                score = 4 if ns == w or faces[index][1] == w else 3
        if score > best_score:
            if index < 0:
                index = _collection_index_for_weight(path, weight)
            best, best_score = FontFace(path, index), score
            if score == 4:
                break
    return best


@functools.lru_cache(maxsize=128)
def _cmap(path: str, index: int) -> frozenset[int]:
    from fontTools.ttLib import TTFont

    try:
        with TTFont(path, fontNumber=index & 0xFFFF, lazy=True) as tt:
            return frozenset((tt.getBestCmap() or {}).keys())
    except Exception as e:
        _warn_once(("cmap", path, index), "cannot read the character map of %s: %s", path, e)
        return frozenset()


def _load_font(face: FontFace, size: int, weight: str) -> ImageFont.FreeTypeFont | None:
    try:
        font = ImageFont.truetype(face.path, size, index=face.index)
    except OSError as e:
        _warn_once(("load", face.path, face.index), "cannot load font %s#%d: %s", face.path, face.index, e)
        return None
    if face.index >> 16 == 0:  # variable font without a named instance: pick the configured weight
        with contextlib.suppress(OSError, ValueError, AttributeError):
            names = font.get_variation_names()
            match = next((n for n in names if _norm(n.decode("utf-8", "ignore")) == _norm(weight)), None)
            if match is not None:
                font.set_variation_by_name(match)
    return font


# --------------------------------------------------------------------------------------------------
# Font chains and runs
# --------------------------------------------------------------------------------------------------


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M") or ch in "\u200c\u200d"


@dataclass
class _Run:
    text: str
    font: ImageFont.FreeTypeFont
    x: int
    direction: str | None = None


class FontChain:
    """Ordered font faces for a text: fonts for its scripts, then ``fonts.default``, then ``fonts.fallback``.

    Faces that do not resolve are skipped with a one-time warning; when none resolves, Pillow's
    built-in font is used.
    """

    def __init__(self, cfg, text: str, size: int):
        fonts_cfg = cfg.fonts
        self.size = max(1, int(size))
        self.weight = fonts_cfg.weight
        self.language = fonts_cfg.cjk_language or cfg.collection.language
        raw = _raw_scripts(text)
        self._raw_keys = _script_keys(raw, self.language)
        self.scripts = detect_scripts(text, self.language)
        specs: list[tuple[str | None, str]] = []
        for key in self.scripts:
            spec = fonts_cfg.by_script.get(key) or _NOTO_FAMILY.get(key)
            if spec:
                specs.append((key, spec))
        specs += [(None, fonts_cfg.default)] + [(None, s) for s in fonts_cfg.fallback]

        self.faces: list[FontFace] = []
        self.fonts: list[ImageFont.FreeTypeFont] = []
        self._cmaps: list[frozenset[int]] = []
        self._script_face: dict[str, int] = {}
        for key, spec in specs:
            face = resolve_font(spec, self.weight)
            if face is None:
                hint = _package_hint(spec)
                _warn_once(("missing", spec, self.weight), "font %r%s not found%s; falling back", spec,
                           f" (for {key} text)" if key else "", f" (Fedora: sudo dnf install {hint})" if hint else "")
                continue
            if face in self.faces:
                i = self.faces.index(face)
            else:
                font = _load_font(face, self.size, self.weight)
                if font is None:
                    continue
                i = len(self.faces)
                self.faces.append(face)
                self.fonts.append(font)
                self._cmaps.append(_cmap(face.path, face.index))
            if key is not None:
                self._script_face.setdefault(key, i)
        self.default_font: ImageFont.FreeTypeFont | None = None
        if not self.fonts:
            _warn_once(("no-fonts",), "none of the configured fonts could be loaded; using Pillow's built-in "
                       "font (install google-noto-sans-fonts or set [fonts] in the config)")
            self.default_font = ImageFont.load_default(size=self.size)
        self._width_cache: dict[str, tuple[list[_Run], int]] = {}

    # Coverage ---------------------------------------------------------------------------------
    def covers(self, ch: str) -> bool:
        if not self.fonts:
            return ord(ch) < 0x0250 or ch.isspace()
        cp = ord(ch)
        return any(cp in cm for cm in self._cmaps)

    def _first_covering(self, cp: int) -> int | None:
        for i, cm in enumerate(self._cmaps):
            if cp in cm:
                return i
        return None

    def _strong_face(self, ch: str) -> int:
        cp = ord(ch)
        raw = _raw_script(ch)
        key = self._raw_keys.get(raw) if raw else None
        if key is None and raw is not None:
            key = _script_keys([raw], self.language)[raw]
        pref = self._script_face.get(key) if key else None
        if pref is not None and cp in self._cmaps[pref]:
            return pref
        i = self._first_covering(cp)
        return 0 if i is None else i

    def runs(self, text: str) -> list[tuple[str, ImageFont.FreeTypeFont]]:
        """Split ``text`` into (substring, font) runs.

        Letters use the face configured for their script when it covers them, else the first face
        whose cmap does (the first face if none does). Spaces, digits, punctuation and other common
        characters stay in the current run when its face covers them; combining marks always do.
        """
        if not text:
            return []
        if not self.fonts:
            return [(text, self.default_font)]
        n = len(text)
        idx: list[int | None] = [None] * n
        for i, ch in enumerate(text):
            if unicodedata.category(ch).startswith("L"):
                idx[i] = self._strong_face(ch)
        nxt: list[int | None] = [None] * n
        cur: int | None = None
        for i in range(n - 1, -1, -1):
            nxt[i] = cur
            if idx[i] is not None:
                cur = idx[i]
        prev: int | None = None
        for i, ch in enumerate(text):
            if idx[i] is None:
                cp = ord(ch)
                if _is_mark(ch) and prev is not None:
                    idx[i] = prev
                else:
                    for cand in (prev, nxt[i]):
                        if cand is not None and cp in self._cmaps[cand]:
                            idx[i] = cand
                            break
                    else:
                        first = self._first_covering(cp)
                        idx[i] = first if first is not None else (prev if prev is not None else 0)
            prev = idx[i]
        out: list[tuple[str, ImageFont.FreeTypeFont]] = []
        start = 0
        for i in range(1, n + 1):
            if i == n or idx[i] != idx[start]:
                out.append((text[start:i], self.fonts[idx[start]]))
                start = i
        return out

    # Shaping ----------------------------------------------------------------------------------
    def _font_for_line(self, line: str) -> ImageFont.FreeTypeFont:
        if not self.fonts:
            return self.default_font
        cps = [ord(c) for c in line if not c.isspace()]
        for i, cm in enumerate(self._cmaps):
            if all(cp in cm for cp in cps):
                return self.fonts[i]
        rtl = [ord(c) for c in line if _letter_script(c) in _RTL_SCRIPTS]
        best = max(range(len(self.fonts)), key=lambda i: sum(cp in self._cmaps[i] for cp in rtl))
        return self.fonts[best]

    def shape(self, line: str) -> tuple[list[_Run], int]:
        """Positioned runs for one visual line and its advance width (cached)."""
        hit = self._width_cache.get(line)
        if hit is not None:
            return hit
        scripts = {_letter_script(c) for c in line}
        if scripts & _RTL_SCRIPTS:
            rtl = _paragraph_rtl(line)
            if _have_raqm():
                font = self._font_for_line(line)
                d = "rtl" if rtl else "ltr"
                res = ([_Run(line, font, 0, d)], round(font.getlength(line, direction=d)))
                self._width_cache[line] = res
                return res
            warn_if_shaping_missing(line)
            visual = _visual_order(line, rtl)
        else:
            visual = line
        runs: list[_Run] = []
        x = 0.0
        for t, font in self.runs(visual):
            runs.append(_Run(t, font, round(x)))
            x += font.getlength(t)
        res = (runs, round(x))
        self._width_cache[line] = res
        return res

    def measure(self, line: str) -> int:
        return self.shape(line)[1]


def _paragraph_rtl(text: str) -> bool:
    for ch in text:
        s = _letter_script(ch)
        if s is not None:
            return s in _RTL_SCRIPTS
    return False


def _clusters(text: str) -> list[str]:
    out: list[str] = []
    for ch in text:
        if out and (_is_mark(ch) or out[-1][-1] in "\u200d\u17d2\u1039"):
            out[-1] += ch
        else:
            out.append(ch)
    return out


_MIRROR = str.maketrans("()[]{}<>«»‹›", ")(][}{><»«›‹")


def _visual_order(line: str, rtl: bool) -> str:
    """Crude bidi reordering for when libraqm is unavailable (no Arabic joining)."""
    clusters = _clusters(line)

    def cls(cl: str) -> str | None:
        s = _letter_script(cl[0])
        if s in _RTL_SCRIPTS:
            return "R"
        if s is not None or unicodedata.category(cl[0]) == "Nd":
            return "L"
        return None

    kinds = [cls(c) for c in clusters]
    para = "R" if rtl else "L"
    resolved: list[str] = []
    for i, k in enumerate(kinds):
        if k is None:
            before = next((kinds[j] for j in range(i - 1, -1, -1) if kinds[j]), para)
            after = next((kinds[j] for j in range(i + 1, len(kinds)) if kinds[j]), para)
            k = before if before == after else para
        resolved.append(k)
    groups: list[tuple[str, list[str]]] = []
    for cl, k in zip(clusters, resolved, strict=True):
        if groups and groups[-1][0] == k:
            groups[-1][1].append(cl)
        else:
            groups.append((k, [cl]))
    if rtl:
        groups.reverse()
    parts = []
    for k, cls_list in groups:
        parts.append("".join(c.translate(_MIRROR) for c in reversed(cls_list)) if k == "R" else "".join(cls_list))
    return "".join(parts)


# --------------------------------------------------------------------------------------------------
# Line breaking
# --------------------------------------------------------------------------------------------------

_NO_LINE_START = frozenset(
    "、。，．・：；？！ー―‐〜～…‥」』）］｝〉》】〕〙〗〟’”»›)]}!?,.:;%‰"
    "ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶㇰㇱㇲㇳㇴㇵㇶㇷㇸㇹㇺㇻㇼㇽㇾㇿ々ゝゞヽヾ"
)
_NO_LINE_END = frozenset("「『（［｛〈《【〔〘〖〝‘“«‹([{")
# Thai/Lao leading vowels, Khmer coeng, Myanmar virama and ZWJ bind to the following character;
# Thai/Lao following vowels, repetition marks and ZWJ bind to the preceding one.
_NO_BREAK_AFTER = frozenset("\u0e40\u0e41\u0e42\u0e43\u0e44\u0ec0\u0ec1\u0ec2\u0ec3\u0ec4\u17d2\u1039\u200d\u00a0\u202f\u2007\u2060")
_NO_BREAK_BEFORE = frozenset("\u0e2f\u0e30\u0e32\u0e33\u0e45\u0e46\u0eaf\u0eb0\u0eb2\u0eb3\u0ec6\u200d\u00a0\u202f\u2007\u2060")
# A consonant followed by one of these belongs to the previous syllable (Thai thanthakhat, Myanmar asat...).
_KILLERS = frozenset("\u0e4c\u0ecc\u103a\u1039")


def _char_breakable(ch: str) -> bool:
    cp = ord(ch)
    if 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF:
        return True
    return _raw_script(ch) in _CHAR_BREAK_SCRIPTS


def _can_break(text: str, i: int) -> bool:
    a, b = text[i - 1], text[i]
    if b.isspace() or a in _NO_BREAK_AFTER or b in _NO_BREAK_BEFORE or _is_mark(b):
        return False
    if a.isspace():
        return True
    if i + 1 < len(text) and text[i + 1] in _KILLERS:
        return False
    if b in _NO_LINE_START or a in _NO_LINE_END:
        return False
    return _char_breakable(a) or _char_breakable(b)


def _segments(text: str) -> list[str]:
    """Unbreakable pieces of a paragraph; a line may break after any of them."""
    segs: list[str] = []
    start = 0
    for i in range(1, len(text)):
        if _can_break(text, i):
            segs.append(text[start:i])
            start = i
    segs.append(text[start:])
    return [s for s in segs if s]


def _split_long(word: str, measure, max_w: float) -> list[str]:
    pieces: list[str] = []
    cur = ""
    for cl in _clusters(word):
        if cur and measure(cur + cl) > max_w:
            pieces.append(cur)
            cur = cl
        else:
            cur += cl
    pieces.append(cur)
    return pieces


def _wrap(segs: list[str], measure, max_w: float, allow_split: bool = False) -> list[str] | None:
    """Greedy wrap; None when a segment is wider than ``max_w`` and splitting is not allowed."""
    lines: list[str] = []
    cur = ""
    for seg in segs:
        if cur and measure((cur + seg).rstrip()) <= max_w:
            cur += seg
            continue
        if cur.strip():
            lines.append(cur.rstrip())
        cur = ""
        body = seg.rstrip()
        if not body or measure(body) <= max_w:
            cur = seg
            continue
        if not allow_split:
            return None
        pieces = _split_long(body, measure, max_w)
        lines.extend(pieces[:-1])
        cur = pieces[-1] + seg[len(body):]
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def _balanced(segs: list[str], measure, max_w: float, lines: list[str]) -> list[str]:
    """Narrowest wrap with the same number of lines (evens out line lengths, avoids orphans)."""
    n = len(lines)
    if n < 2:
        return lines
    lo, hi = max_w * 0.3, float(max_w)
    best = lines
    for _ in range(9):
        mid = (lo + hi) / 2
        trial = _wrap(segs, measure, mid)
        if trial is not None and len(trial) <= n:
            hi, best = mid, trial
        else:
            lo = mid
    return best


def _ellipsize(line: str, measure, max_w: float) -> str:
    s = line.rstrip()
    while s and measure(s + "…") > max_w:
        s = s[:-1].rstrip()
    return s + "…"


# --------------------------------------------------------------------------------------------------
# Layout and rendering
# --------------------------------------------------------------------------------------------------


@dataclass
class TextItem:
    """Text to overlay. ``anchor`` positions hooks and labels inside the safe area; titles are always
    centred (and kept inside the central 3:4 region used by the profile grid)."""

    text: str
    role: Literal["hook", "label", "title"]
    anchor: Literal["upper", "center", "lower"] = "upper"


@dataclass
class TextBox:
    """Ink bounds (including the stroke) of a rendered item; ``x1``/``y1`` are exclusive."""

    role: str
    text: str
    x0: int
    y0: int
    x1: int
    y1: int


@dataclass(frozen=True)
class _RoleStyle:
    start: float  # initial font size as a fraction of the frame height
    floor: float  # smallest size tried before wrapping onto more lines / truncating
    max_lines: int
    align: Literal["center", "start"]


_ROLES: dict[str, _RoleStyle] = {
    "hook": _RoleStyle(start=0.075, floor=0.02, max_lines=3, align="center"),
    "title": _RoleStyle(start=0.085, floor=0.022, max_lines=3, align="center"),
    "label": _RoleStyle(start=0.032, floor=0.018, max_lines=2, align="start"),
}
_LINE_SPACING = 0.95
_FILL = (255, 255, 255, 255)
_STROKE = (12, 12, 12, 255)
_SHADOW_OPACITY = 0.6
_EPS = 1e-6

Rect = tuple[int, int, int, int]


def _stroke_width(size: int) -> int:
    return max(1, round(size / 14))


def _shadow(size: int) -> tuple[int, float]:
    """(offset, blur radius) of the drop shadow."""
    return max(1, round(size * 0.04)), max(1.0, size * 0.05)


def _pad(size: int, height: int) -> int:
    off, radius = _shadow(size)
    return max(off + math.ceil(2 * radius), round(0.006 * height))


def _safe_rect(width: int, height: int, safe_zone) -> Rect:
    return (math.ceil(safe_zone.side * width - _EPS), math.ceil(safe_zone.top * height - _EPS),
            math.floor(width - safe_zone.side * width + _EPS), math.floor(height - safe_zone.bottom * height + _EPS))


def _grid_rows(height: int) -> tuple[float, float]:
    """Vertical extent of the central 3:4 region kept by the profile-grid crop."""
    return height * 0.125, height * 0.875


@dataclass
class _Layout:
    size: int
    stroke: int
    lines: list[tuple[list[_Run], int, int]]  # runs, line x, baseline y (block coordinates)
    ink: Rect


def _build(chain: FontChain, lines: list[str], max_w: int, align: str) -> _Layout:
    sw = _stroke_width(chain.size)
    shaped = [chain.shape(t) for t in lines]
    metrics = [[r.font.getmetrics() for r in runs] or [(chain.size, 0)] for runs, _w in shaped]
    pitch = round(max(max(a for a, _d in m) + max(d for _a, d in m) for m in metrics) * _LINE_SPACING)
    baseline = max(a for a, _d in metrics[0])
    out: list[tuple[list[_Run], int, int]] = []
    x0 = y0 = math.inf
    x1 = y1 = -math.inf
    for runs, width in shaped:
        if align == "center":
            lx = (max_w - width) // 2
        elif align == "right":
            lx = max_w - width
        else:
            lx = 0
        for r in runs:
            if not r.text.strip():
                continue
            kw = {"direction": r.direction} if r.direction else {}
            bx0, by0, bx1, by1 = r.font.getbbox(r.text, anchor="ls", stroke_width=sw, **kw)
            x0, y0 = min(x0, lx + r.x + bx0), min(y0, baseline + by0)
            x1, y1 = max(x1, lx + r.x + bx1), max(y1, baseline + by1)
        out.append((runs, lx, baseline))
        baseline += pitch
    if x0 == math.inf:
        x0 = y0 = x1 = y1 = 0
    return _Layout(chain.size, sw, out, (int(x0), int(y0), int(x1), int(y1)))


def _fits(layout: _Layout, region: Rect) -> bool:
    x0, y0, x1, y1 = layout.ink
    return x1 - x0 <= region[2] - region[0] and y1 - y0 <= region[3] - region[1]


def _shrink(rect: Rect, pad: int) -> Rect:
    return rect[0] + pad, rect[1] + pad, rect[2] - pad, rect[3] - pad


def _paragraphs(text: str) -> list[str]:
    paras = [re.sub(r"[ \t\u3000]+", lambda m: m[0][0], p).strip() for p in text.splitlines()]
    return [p for p in paras if p]


def _wrap_all(paras: list[list[str]], chain: FontChain, max_w: int, allow_split: bool) -> list[str] | None:
    lines: list[str] = []
    for segs in paras:
        got = _wrap(segs, chain.measure, max_w, allow_split)
        if got is None:
            return None
        if not allow_split:
            got = _balanced(segs, chain.measure, max_w, got)
        lines.extend(got)
    return lines


def _sizes(start: int, floor: int) -> list[int]:
    out, s = [], start
    while s > floor:
        out.append(s)
        s -= max(1, round(s * 0.05))
    out.append(floor)
    return out


def _fit(text: str, cfg, style: _RoleStyle, region: Rect, height: int, align: str) -> tuple[_Layout, Rect] | None:
    start = max(8, round(style.start * height))
    floor = min(start, max(8, round(style.floor * height)))
    paras = [_segments(p) for p in _paragraphs(text)]
    if not paras:
        return None
    # Largest size that fits in max_lines; words wider than a line are split only as a second resort.
    for allow_split in (False, True):
        for size in _sizes(start, floor):
            inner = _shrink(region, _pad(size, height))
            chain = FontChain(cfg, text, size)
            max_w = inner[2] - inner[0] - 2 * _stroke_width(size)
            if max_w <= 0 or inner[3] <= inner[1]:
                continue
            lines = _wrap_all(paras, chain, max_w, allow_split)
            if not lines or len(lines) > style.max_lines:
                continue
            layout = _build(chain, lines, max_w, align)
            if _fits(layout, inner):
                return layout, inner
    # Too long even at the floor size: allow more lines, split long words, then truncate.
    inner = _shrink(region, _pad(floor, height))
    if inner[2] <= inner[0] or inner[3] <= inner[1]:
        inner = region
    chain = FontChain(cfg, text, floor)
    max_w = max(1, inner[2] - inner[0] - 2 * _stroke_width(floor))
    lines = _wrap_all(paras, chain, max_w, allow_split=True) or [text.strip()]
    layout = _build(chain, lines, max_w, align)
    while not _fits(layout, inner) and len(lines) > 1:
        lines = lines[:-2] + [_ellipsize(lines[-2], chain.measure, max_w)]
        layout = _build(chain, lines, max_w, align)
    if not _fits(layout, inner):
        log.warning("text overlay %r does not fit in %s even at %d px", text[:40], inner, floor)
    return layout, inner


def _place(layout: _Layout, region: Rect, halign: str, valign: str) -> tuple[int, int]:
    x0, y0, x1, y1 = layout.ink
    if halign == "center":
        dx = (region[0] + region[2] - x0 - x1) // 2
    elif halign == "right":
        dx = region[2] - x1
    else:
        dx = region[0] - x0
    if valign == "center":
        dy = (region[1] + region[3] - y0 - y1) // 2
    elif valign == "lower":
        dy = region[3] - y1
    else:
        dy = region[1] - y0
    # Keep the ink inside the region (prefer the top-left edge when it cannot fit at all).
    dx = max(min(dx, region[2] - x1), region[0] - x0)
    dy = max(min(dy, region[3] - y1), region[1] - y0)
    return dx, dy


def _draw_layout(draw: ImageDraw.ImageDraw, layout: _Layout, dx: int, dy: int, *, fill, stroke: int,
                 stroke_fill=None) -> None:
    for runs, lx, baseline in layout.lines:
        for r in runs:
            kw = {"direction": r.direction} if r.direction else {}
            draw.text((dx + lx + r.x, dy + baseline), r.text, font=r.font, anchor="ls", fill=fill,
                      stroke_width=stroke, stroke_fill=stroke_fill, **kw)


def _drop_unrenderable(text: str, chain: FontChain) -> str:
    """Remove emoji/symbols no face can draw (avoids tofu boxes)."""
    out = []
    for ch in text:
        cp = ord(ch)
        symbolic = (unicodedata.category(ch) in ("So", "Sk", "Co", "Cs") or ch in "\u200d\ufe0e\ufe0f\u20e3"
                    or 0xE0020 <= cp <= 0xE007F)
        if symbolic and not chain.covers(ch):
            continue
        out.append(ch)
    cleaned = "".join(out)
    if cleaned != text:
        log.debug("dropped glyphs without a font from overlay text %r", text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def render_overlay(width: int, height: int, items: list[TextItem], cfg) -> tuple[Image.Image, list[TextBox]]:
    """Render text items to a transparent RGBA image of the video size, plus the ink box of each item.

    Everything stays inside ``cfg.reel.safe_zone``: hooks are large, auto-fitted to at most three lines
    and centred; labels are small and aligned to the start side (left for LTR text, right for RTL);
    titles are large and centred both ways within the central 3:4 region as well. Items sharing an
    anchor are stacked. White fill, dark stroke and a soft drop shadow keep text legible.
    """
    safe = _safe_rect(width, height, cfg.reel.safe_zone)
    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(text_layer)
    boxes: list[TextBox] = []
    upper_y, lower_y = safe[1], safe[3]
    for item in items:
        style = _ROLES.get(item.role, _ROLES["hook"])
        probe = FontChain(cfg, item.text, max(8, round(style.start * height)))
        text = _drop_unrenderable(item.text or "", probe)
        if not text:
            continue
        warn_if_shaping_missing(text)
        if item.role == "title":
            g0, g1 = _grid_rows(height)
            region = (safe[0], max(safe[1], math.ceil(g0 - _EPS)), safe[2], min(safe[3], math.floor(g1 + _EPS)))
            valign = "center"
        elif item.anchor == "center":
            region, valign = safe, "center"
        else:
            region, valign = (safe[0], upper_y, safe[2], lower_y), item.anchor
        if region[3] - region[1] < 4:
            log.warning("no room left in the safe zone for %s %r", item.role, item.text[:40])
            region = safe
        halign = "center" if style.align == "center" else ("right" if _paragraph_rtl(text) else "left")
        fitted = _fit(text, cfg, style, region, height, halign)
        if fitted is None:
            continue
        layout, inner = fitted
        dx, dy = _place(layout, inner, halign, valign)
        x0, y0, x1, y1 = layout.ink
        box = TextBox(item.role, item.text, x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        boxes.append(box)
        gap = _pad(layout.size, height)
        if item.role != "title" and item.anchor == "upper":
            upper_y = max(upper_y, box.y1 + gap)
        elif item.role != "title" and item.anchor == "lower":
            lower_y = min(lower_y, box.y0 - gap)

        # Shadow: the stroked glyphs, offset and blurred, in a patch around the item.
        off, radius = _shadow(layout.size)
        margin = off + math.ceil(3 * radius)
        px0, py0 = max(0, box.x0 - margin), max(0, box.y0 - margin)
        px1, py1 = min(width, box.x1 + margin), min(height, box.y1 + margin)
        if px1 > px0 and py1 > py0:
            patch = Image.new("L", (px1 - px0, py1 - py0), 0)
            _draw_layout(ImageDraw.Draw(patch), layout, dx - px0 + off, dy - py0 + off, fill=255,
                         stroke=layout.stroke, stroke_fill=255)
            patch = patch.filter(ImageFilter.GaussianBlur(radius))
            region_box = (px0, py0, px1, py1)
            shadow_mask.paste(ImageChops.lighter(shadow_mask.crop(region_box), patch), region_box)

        # Strokes for the whole item first, then fills, so neighbouring runs never overpaint each other.
        _draw_layout(draw, layout, dx, dy, fill=_STROKE, stroke=layout.stroke, stroke_fill=_STROKE)
        _draw_layout(draw, layout, dx, dy, fill=_FILL, stroke=0)

    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow.putalpha(shadow_mask.point(lambda v: round(v * _SHADOW_OPACITY)))
    return Image.alpha_composite(shadow, text_layer), boxes


def check_safe_zone(boxes: list[TextBox], width: int, height: int, safe_zone) -> list[str]:
    """Human-readable violations of the Reels safe zone (and of the 3:4 grid crop for titles)."""
    left, top = safe_zone.side * width, safe_zone.top * height
    right, bottom = width - safe_zone.side * width, height - safe_zone.bottom * height
    out: list[str] = []
    for b in boxes:
        name = f"{b.role} {b.text[:32]!r}"
        if b.x0 < left - _EPS:
            out.append(f"{name}: left edge x={b.x0} is inside the side margin (< {left:.1f})")
        if b.x1 > right + _EPS:
            out.append(f"{name}: right edge x={b.x1} is inside the side margin (> {right:.1f})")
        if b.y0 < top - _EPS:
            out.append(f"{name}: top y={b.y0} is under the top UI area (< {top:.1f})")
        if b.y1 > bottom + _EPS:
            out.append(f"{name}: bottom y={b.y1} is under the caption/controls area (> {bottom:.1f})")
        if b.role == "title":
            g0, g1 = _grid_rows(height)
            if b.y0 < g0 - _EPS or b.y1 > g1 + _EPS:
                out.append(f"{name}: y={b.y0}..{b.y1} leaves the central 3:4 grid crop ({g0:.1f}..{g1:.1f})")
    return out
