"""Synthetic test media built with ffmpeg + Pillow + exiftool (nothing real is committed)."""

from __future__ import annotations

import hashlib
import io
import subprocess
import wave
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FUSHIMI = (34.9671, 135.7727)
KYOTO_STATION = (34.9858, 135.7588)
SHIBUYA = (35.6595, 139.7005)
DOTONBORI = (34.6687, 135.5013)
EIFFEL = (48.8584, 2.2945)
SACRE_COEUR = (48.8867, 2.3431)


def sh(*cmd: str | Path) -> None:
    subprocess.run([str(c) for c in cmd], check=True, capture_output=True)


def exif(path: Path, *assignments: str) -> None:
    sh("exiftool", "-q", "-overwrite_original", *assignments, path)


def pattern_image(seed: int, size=(1600, 1200)) -> Image.Image:
    rng = np.random.default_rng(seed)
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    base = rng.uniform(40, 200, 3)
    arr = np.stack([
        base[0] + 50 * np.sin(x / (40 + seed * 3)),
        base[1] + 50 * np.cos(y / (30 + seed * 2)),
        base[2] + 40 * np.sin((x + y) / (55 + seed)),
    ], axis=-1).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    for _ in range(12):
        x0, y0 = rng.integers(0, w - 200), rng.integers(0, h - 200)
        d.rectangle((x0, y0, x0 + rng.integers(40, 200), y0 + rng.integers(40, 200)),
                    fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    d.ellipse((w * 0.6, h * 0.3, w * 0.8, h * 0.6), fill=(250, 250, 250))
    return im


def save_heic(im: Image.Image, path: Path) -> None:
    import pillow_heif

    pillow_heif.register_heif_opener()
    im.save(path, format="HEIF", quality=80)


def photo(path: Path, seed: int, dto: str | None, offset: str | None = None,
          gps: tuple[float, float] | None = None, size=(1600, 1200)) -> Path:
    im = pattern_image(seed, size)
    if path.suffix.lower() in (".heic", ".heif"):
        save_heic(im, path)
    else:
        im.save(path, quality=90)
    args = ["-Make=Apple", "-Model=iPhone 15 Pro"]
    if dto:
        args.append(f"-DateTimeOriginal={dto}")
    if offset:
        args.append(f"-OffsetTimeOriginal={offset}")
    if gps:
        args += [f"-GPSLatitude={abs(gps[0])}", f"-GPSLatitudeRef={'N' if gps[0] >= 0 else 'S'}",
                 f"-GPSLongitude={abs(gps[1])}", f"-GPSLongitudeRef={'E' if gps[1] >= 0 else 'W'}"]
    exif(path, *args)
    return path


def video(path: Path, src: str, seconds: float, *, size="640x360", fps: int = 30, creation: str | None = None,
          gps: tuple[float, float] | None = None, extra_vf: str = "", hlg: bool = False,
          content_id: str | None = None, make: bool = True) -> Path:
    vf = f"{src}=s={size}:r={fps}"
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", vf,
           "-f", "lavfi", "-i", "sine=f=440", "-t", str(seconds)]
    if extra_vf:
        cmd += ["-vf", extra_vf]
    if hlg:
        cmd += ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error:colorprim=bt2020:transfer=arib-std-b67:colormatrix=bt2020nc",
                "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-tag:v", "hvc1"]
    else:
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
    cmd += ["-c:a", "aac", "-shortest", str(path)]
    sh(*cmd)
    args = []
    if make:
        args += ["-Keys:Make=Apple", "-Keys:Model=iPhone 15 Pro"]
    if creation:
        args.append(f"-Keys:CreationDate={creation}")
    if gps:
        args.append(f"-Keys:GPSCoordinates={gps[0]}, {gps[1]}, 20")
    if content_id:
        args.append(f"-Keys:ContentIdentifier={content_id}")
    if args:
        exif(path, *args)
    return path


def two_shot_video(path: Path, creation: str, gps) -> Path:
    tmp1, tmp2 = path.with_suffix(".a.mp4"), path.with_suffix(".b.mp4")
    video(tmp1, "testsrc2", 2.0, make=False)
    video(tmp2, "mandelbrot", 2.0, make=False)
    sh("ffmpeg", "-v", "error", "-y", "-i", tmp1, "-i", tmp2, "-filter_complex",
       "[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]", "-map", "[v]", "-map", "[a]",
       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", path)
    tmp1.unlink()
    tmp2.unlink()
    exif(path, "-Keys:Make=Apple", "-Keys:Model=iPhone 15 Pro", f"-Keys:CreationDate={creation}",
         f"-Keys:GPSCoordinates={gps[0]}, {gps[1]}, 20")
    return path


def make_media(root: Path) -> dict[str, Path]:
    """A small 'trip': Kyoto dawn (day 1), Tokyo night (day 3), Osaka (day 2) + junk."""
    root.mkdir(parents=True, exist_ok=True)
    m: dict[str, Path] = {}
    kyoto = root / "iPhone" / "Kyoto"
    tokyo = root / "iPhone" / "Tokyo"
    bmd = root / "Blackmagic"
    for d in (kyoto, tokyo, bmd):
        d.mkdir(parents=True, exist_ok=True)
    m["heic_gps"] = photo(kyoto / "IMG_0001.HEIC", 1, "2025:04:05 06:12:30", "+09:00", FUSHIMI)
    m["jpg_nogps"] = photo(kyoto / "IMG_0002.JPG", 2, "2025:04:05 06:18:00", None, None)
    m["mov"] = video(kyoto / "IMG_0003.MOV", "testsrc2", 3.0, creation="2025:04:05 06:24:00+09:00",
                     gps=(34.9680, 135.7731))
    m["live_heic"] = photo(kyoto / "IMG_0004.HEIC", 4, "2025:04:05 06:30:00", "+09:00", FUSHIMI)
    m["live_mov"] = video(kyoto / "IMG_0004.MOV", "testsrc", 2.0, creation="2025:04:05 06:30:00+09:00",
                          gps=FUSHIMI, content_id="LIVE-0004")
    m["burst_a"] = photo(kyoto / "IMG_0008.JPG", 8, "2025:04:05 08:00:00", "+09:00", KYOTO_STATION)
    m["burst_b"] = photo(kyoto / "IMG_0009.JPG", 8, "2025:04:05 08:00:02", "+09:00", KYOTO_STATION)
    m["two_shot"] = two_shot_video(kyoto / "IMG_0011.MOV", "2025:04:05 08:05:00+09:00", KYOTO_STATION)
    m["osaka_naive"] = photo(root / "iPhone" / "IMG_0010.JPG", 10, "2025:04:06 20:00:00", None, DOTONBORI)
    m["osaka2"] = photo(root / "iPhone" / "IMG_0012.JPG", 12, "2025:04:06 20:40:00", "+09:00", DOTONBORI,
                        size=(1200, 1600))
    m["hlg"] = video(tokyo / "IMG_0005.MOV", "testsrc2", 2.0, creation="2025:04:07 19:30:00+09:00",
                     gps=SHIBUYA, hlg=True)
    m["slomo"] = video(tokyo / "IMG_0006.MOV", "testsrc2", 1.5, fps=120, creation="2025:04:07 19:40:00+09:00",
                       gps=SHIBUYA)
    m["tokyo_photo"] = photo(tokyo / "IMG_0013.JPG", 13, "2025:04:07 19:50:00", "+09:00", SHIBUYA)
    m["tokyo_photo2"] = photo(tokyo / "IMG_0014.JPG", 14, "2025:04:07 20:10:00", "+09:00", SHIBUYA)
    m["bmd"] = video(bmd / "A001_C002.mov", "smptehdbars", 2.5, size="1280x720", creation=None, gps=None,
                     make=False)
    exif(m["bmd"], "-QuickTime:CreateDate=2025:04:07 11:00:00")  # UTC -> 20:00 JST
    paris = root / "iPhone" / "Paris"
    paris.mkdir(parents=True, exist_ok=True)
    m["paris_photo"] = photo(paris / "IMG_0101.JPG", 21, "2025:04:12 09:00:00", "+02:00", EIFFEL)
    m["paris_video"] = video(paris / "IMG_0102.MOV", "testsrc2", 2.0, creation="2025:04:12 09:10:00+02:00",
                             gps=EIFFEL)
    m["paris_photo2"] = photo(paris / "IMG_0103.JPG", 23, "2025:04:12 18:30:00", "+02:00", SACRE_COEUR,
                              size=(1200, 1600))
    shot = root / "iPhone" / "Screenshot 2025-04-05.PNG"
    pattern_image(99, (1170, 2532)).save(shot)
    m["screenshot"] = shot
    m["screenrec"] = video(root / "iPhone" / "RPReplay_Final1712.mp4", "testsrc2", 1.0, size="886x1920",
                           make=False)
    return m


def make_event_media(root: Path) -> dict[str, Path]:
    """A no-GPS, single-venue event (e.g. a wedding) across one evening, with phases."""
    root.mkdir(parents=True, exist_ok=True)
    m: dict[str, Path] = {}
    times = ["16:00:00", "16:04:00", "16:09:00", "16:15:00",  # ceremony
             "18:30:00", "18:36:00", "18:41:00",  # dinner (long gap)
             "21:00:00", "21:05:00", "21:08:00"]  # dancing
    for i, t in enumerate(times):
        if i in (2, 6, 9):
            m[f"v{i}"] = video(root / f"VID_{i:02d}.MOV", "testsrc2" if i != 6 else "smptebars", 2.0,
                               creation=f"2025:06:14 {t}+02:00")
        else:
            m[f"p{i}"] = photo(root / f"IMG_{i:02d}.JPG", 40 + i, f"2025:06:14 {t}", "+02:00", None)
    return m


def click_track(path: Path, bpm: float = 120.0, bars: int = 24, sr: int = 44100, drop_bar: int = 12,
                lead_in: float = 0.5) -> dict:
    """4/4 click track: accented downbeats, a quiet first half and a loud 'drop' half with noise + bass."""
    beat = 60.0 / bpm
    n_beats = bars * 4
    total = lead_in + n_beats * beat + 2.0
    t = np.arange(int(total * sr)) / sr
    y = np.zeros_like(t)
    rng = np.random.default_rng(0)
    beats = [lead_in + i * beat for i in range(n_beats)]
    for i, b in enumerate(beats):
        idx = int(b * sr)
        n = int(0.06 * sr)
        env = np.exp(-np.arange(n) / (0.012 * sr))
        down = i % 4 == 0
        loud = i >= drop_bar * 4
        f = 1760 if down else 880
        amp = (0.9 if loud else 0.35) * (1.0 if down else 0.6)
        seg = amp * env * np.sin(2 * np.pi * f * np.arange(n) / sr)
        if loud:
            seg += 0.25 * env * rng.standard_normal(n)
            kick = 0.8 * np.exp(-np.arange(n) / (0.03 * sr)) * np.sin(2 * np.pi * 60 * np.arange(n) / sr)
            seg += kick if down or i % 2 == 0 else 0
        y[idx: idx + n] += seg[: len(y) - idx]
    pad = np.sin(2 * np.pi * 220 * t) * 0.04
    y += pad * np.where(t > lead_in + drop_bar * 4 * beat, 2.5, 1.0)
    y = np.clip(y, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        pcm = (y * 32000).astype(np.int16)
        w.writeframes(np.stack([pcm, pcm], axis=1).tobytes())
    return {"beats": beats, "downbeats": beats[::4], "bpm": bpm, "drop_time": beats[drop_bar * 4]}


GEONAMES = {
    # id, name, ascii, lat, lon, fclass, fcode, admin1, pop
    "JP": [
        ("1", "Fushimi Inari-taisha", "Fushimi Inari-taisha", 34.9671, 135.7727, "S", "SHRN", "22", 0),
        ("2", "Kyōto", "Kyoto", 35.0211, 135.7538, "P", "PPLA", "22", 1459640),
        ("3", "Tōkyō", "Tokyo", 35.6895, 139.6917, "P", "PPLC", "40", 8336599),
        ("4", "Shibuya", "Shibuya", 35.6618, 139.7041, "P", "PPLX", "40", 0),
        ("5", "Ōsaka", "Osaka", 34.6937, 135.5023, "P", "PPLA", "32", 2592413),
        ("6", "Dōtonbori", "Dotonbori", 34.6687, 135.5013, "P", "PPLX", "32", 0),
        ("7", "Kyōto-fu", "Kyoto-fu", 35.25, 135.45, "A", "ADM1", "22", 2610353),
        ("8", "Tōkyō-to", "Tokyo-to", 35.68, 139.75, "A", "ADM1", "40", 12691000),
        ("9", "Ōsaka-fu", "Osaka-fu", 34.6, 135.5, "A", "ADM1", "32", 8800000),
        ("10", "Inariyama", "Inariyama", 34.9667, 135.7833, "T", "MT", "22", 0),
        ("11", "Kyōto Eki", "Kyoto Eki", 34.9858, 135.7588, "S", "STNR", "22", 0),
    ],
    "FR": [
        ("20", "Tour Eiffel", "Tour Eiffel", 48.85837, 2.29448, "S", "TOWR", "11", 0),
        ("21", "Paris", "Paris", 48.85341, 2.3488, "P", "PPLC", "11", 2138551),
        ("22", "Île-de-France", "Ile-de-France", 48.5, 2.5, "A", "ADM1", "11", 11000000),
        ("23", "Montmartre", "Montmartre", 48.8867, 2.3431, "P", "PPLX", "11", 0),
        ("24", "Basilique du Sacré-Cœur", "Basilique du Sacre-Coeur", 48.88680, 2.34310, "S", "CH", "11", 0),
    ],
}
ALTNAMES = {
    "JP": [("1", "en", "Fushimi Inari Taisha", "1"), ("1", "ja", "伏見稲荷大社", "1"), ("2", "en", "Kyoto", "1"),
           ("3", "en", "Tokyo", "1"), ("5", "en", "Osaka", "1"), ("7", "en", "Kyoto Prefecture", "1"),
           ("8", "en", "Tokyo", "1"), ("9", "en", "Osaka Prefecture", "1"), ("11", "en", "Kyoto Station", "1")],
    "FR": [("20", "en", "Eiffel Tower", "1"), ("20", "fr", "Tour Eiffel", "1"), ("24", "en", "Sacré-Cœur", "1"),
           ("24", "fr", "Basilique du Sacré-Cœur", "1")],
}
COUNTRY_INFO = """#ISO	ISO3	ISO-Numeric	fips	Country	Capital	Area(in sq km)	Population	Continent	tld	CurrencyCode	CurrencyName	Phone	Postal Code Format	Postal Code Regex	Languages	geonameid	neighbours	EquivalentFipsCode
JP	JPN	392	JA	Japan	Tokyo	377835	126529100	AS	.jp	JPY	Yen	81	###-####	^\\d{7}$	ja	1861060
FR	FRA	250	FR	France	Paris	547030	66987244	EU	.fr	EUR	Euro	33	#####	^(\\d{5})$	fr-FR,frp,br,co,ca,eu,oc	3017382	CH,DE,BE,LU,IT,AD,MC,ES
"""


def geonames_tree(root: Path) -> Path:
    """A miniature download.geonames.org/export/dump tree (served over HTTP in tests)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "alternatenames").mkdir(exist_ok=True)
    (root / "countryInfo.txt").write_text(COUNTRY_INFO, encoding="utf-8")
    for cc, rows in GEONAMES.items():
        lines = ["\t".join([r[0], r[1], r[2], "", str(r[3]), str(r[4]), r[5], r[6], cc, "", r[7], "", "", "",
                             str(r[8]), "", "0", "", "2024-01-01"]) for r in rows]
        with zipfile.ZipFile(root / f"{cc}.zip", "w") as z:
            z.writestr(f"{cc}.txt", "\n".join(lines) + "\n")
            z.writestr("readme.txt", "test")
        alt = ["\t".join([str(100 + i), gid, lang, name, pref, "", "", "", "", ""])
               for i, (gid, lang, name, pref) in enumerate(ALTNAMES[cc])]
        with zipfile.ZipFile(root / "alternatenames" / f"{cc}.zip", "w") as z:
            z.writestr(f"{cc}.txt", "\n".join(alt) + "\n")
    town = ["30", "Giverny", "Giverny", "", "49.0758", "1.5339", "P", "PPL", "FR", "", "28", "", "", "", "500", "",
            "0", "", "2024-01-01"]
    with zipfile.ZipFile(root / "cities500.zip", "w") as z:
        z.writestr("cities500.txt", "\t".join(town) + "\n")
    return root


def snapshot(root: Path) -> dict[str, tuple[str, int, int]]:
    """sha256, size and mtime of every file under root (originals must never change)."""
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            out[str(p.relative_to(root))] = (hashlib.sha256(p.read_bytes()).hexdigest(), st.st_size, st.st_mtime_ns)
    return out


def png_bytes(color=(255, 0, 0)) -> bytes:
    im = Image.new("RGB", (64, 64), color)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()
