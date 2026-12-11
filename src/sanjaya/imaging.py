"""Still-image decoding (HEIC/JPEG/PNG/ProRAW DNG) to sRGB, proxies, metrics and saliency."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

from .util import log, run

Image.MAX_IMAGE_PIXELS = 400_000_000


@lru_cache(maxsize=1)
def _register_heif() -> bool:
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
        return True
    except Exception as e:
        log.warning("pillow-heif unavailable (%s); HEIC decoding disabled", e)
        return False


@lru_cache(maxsize=1)
def _srgb_profile():
    return ImageCms.createProfile("sRGB")


def _dng_image(path: Path) -> Image.Image:
    try:
        import rawpy  # optional

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=False)
        return Image.fromarray(rgb)
    except ImportError:
        pass
    except Exception as e:
        log.debug("rawpy failed for %s: %s", path, e)
    best = b""
    for tag_name in ("JpgFromRaw", "PreviewImage", "OtherImage"):
        res = run(["exiftool", "-b", f"-{tag_name}", str(path)], check=False)
        if res.returncode == 0 and len(res.stdout) > len(best):
            best = res.stdout
    if not best:
        raise ValueError(f"no decodable preview in {path}; install the `raw` extra (rawpy)")
    return Image.open(io.BytesIO(best))


def load_image(path: Path, max_side: int | None = None) -> Image.Image:
    """Decode to an upright sRGB ``RGB`` image (Display P3 etc. converted via ICC)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext in (".heic", ".heif"):
        _register_heif()
    img = _dng_image(path) if ext == ".dng" else Image.open(path)
    if max_side and img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))
    img = ImageOps.exif_transpose(img)
    icc = img.info.get("icc_profile")
    if img.mode not in ("RGB", "RGBA", "L", "I;16", "I"):
        img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (0, 0, 0))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    if icc:
        try:
            src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            desc = (ImageCms.getProfileDescription(src) or "").lower()
            if "srgb" not in desc:
                img = ImageCms.profileToProfile(img, src, _srgb_profile(), outputMode="RGB",
                                                renderingIntent=ImageCms.Intent.PERCEPTUAL)
        except Exception as e:
            log.debug("ICC conversion failed for %s: %s", path, e)
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def proxy_path(cache_dir: Path, h: str, kind: str = "proxy", ext: str = "jpg") -> Path:
    return cache_dir / kind / h[:2] / f"{h}.{ext}"


def ensure_photo_proxy(cache_dir: Path, h: str, src: Path, max_side: int = 1280) -> Path:
    p = proxy_path(cache_dir, h)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        img = load_image(src, max_side=max_side)
        tmp = p.with_suffix(".tmp.jpg")
        img.save(tmp, quality=90)
        tmp.replace(p)
    return p


# --------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------
def gray_array(img: Image.Image, long_side: int = 1024) -> np.ndarray:
    im = img.convert("L")
    if max(im.size) != long_side:
        s = long_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def exposure(gray: np.ndarray) -> tuple[float, float, float]:
    total = gray.size
    return (float(gray.mean()) / 255.0, float((gray <= 4).sum()) / total, float((gray >= 251).sum()) / total)


def phash(img: Image.Image) -> str:
    import imagehash

    return str(imagehash.phash(img))


def phash_distance(a: str | None, b: str | None) -> int:
    if not a or not b:
        return 64
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def photo_metrics(path: Path) -> dict:
    img = Image.open(path).convert("RGB")
    g = gray_array(img)
    b, lo, hi = exposure(g)
    return {"sharpness": sharpness(g), "brightness": b, "clip_low": lo, "clip_high": hi, "phash": phash(img)}


def quality_score(sharp: float | None, bright: float | None, clip_lo: float | None, clip_hi: float | None) -> float:
    """0..1 cheap technical quality from pre-filter metrics."""
    if sharp is None:
        return 0.5
    s = float(np.clip(np.log10(max(sharp, 1.0)) / 3.0, 0, 1))  # 10 -> .33, 1000 -> 1
    e = 1.0 - min(1.0, abs((bright or 0.45) - 0.45) * 1.6)
    c = 1.0 - min(1.0, 4 * ((clip_lo or 0) + (clip_hi or 0)))
    return float(0.55 * s + 0.25 * e + 0.20 * c)


# --------------------------------------------------------------------------------------------
# Saliency / faces for 9:16 reframing fallback
# --------------------------------------------------------------------------------------------
def spectral_residual_saliency(gray: np.ndarray, size: int = 64) -> np.ndarray:
    """Hou & Zhang spectral residual saliency (no opencv-contrib needed)."""
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    f = np.fft.fft2(small)
    log_amp = np.log(np.abs(f) + 1e-8)
    phase = np.angle(f)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    sal = cv2.GaussianBlur(sal.astype(np.float32), (9, 9), 2.5)
    return sal / (sal.max() + 1e-8)


@lru_cache(maxsize=1)
def _face_cascade():
    try:
        return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    except Exception:
        return None


def subject_x(rgb: np.ndarray) -> float:
    """Horizontal subject centre 0..1: faces first, else saliency centre of mass."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    h, w = gray.shape
    scale = 480 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
    fc = _face_cascade()
    if fc is not None and not fc.empty():
        faces = fc.detectMultiScale(small, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
        if len(faces):
            areas = [fw * fh for (_, _, fw, fh) in faces]
            x, _, fw, _ = faces[int(np.argmax(areas))]
            return float((x + fw / 2) / small.shape[1])
    sal = spectral_residual_saliency(small)
    col = sal.sum(axis=0)
    if col.sum() <= 0:
        return 0.5
    xs = np.linspace(0, 1, len(col))
    return float((col * xs).sum() / col.sum())


# --------------------------------------------------------------------------------------------
# Contact sheets
# --------------------------------------------------------------------------------------------
@lru_cache(maxsize=8)
def ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(cand).exists():
            try:
                return ImageFont.truetype(cand, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def contact_sheet(frames: list[Image.Image], labels: list[str], cols: int = 3, cell_w: int = 512,
                  pad: int = 6) -> Image.Image:
    if not frames:
        raise ValueError("no frames")
    aspect = frames[0].height / frames[0].width
    cell_h = int(cell_w * aspect)
    if cell_h > cell_w * 1.2:  # portrait frames: cap height, more columns
        cell_h = int(cell_w * 1.2)
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell_w + pad) + pad, rows * (cell_h + pad) + pad), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    font = ui_font(max(14, cell_w // 18))
    for i, (fr, lab) in enumerate(zip(frames, labels, strict=False)):
        im = ImageOps.contain(fr.convert("RGB"), (cell_w, cell_h), Image.Resampling.LANCZOS)
        x = pad + (i % cols) * (cell_w + pad) + (cell_w - im.width) // 2
        y = pad + (i // cols) * (cell_h + pad) + (cell_h - im.height) // 2
        sheet.paste(im, (x, y))
        tx, ty = pad + (i % cols) * (cell_w + pad) + 6, pad + (i // cols) * (cell_h + pad) + 4
        bbox = draw.textbbox((tx, ty), lab, font=font)
        draw.rectangle((bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2), fill=(0, 0, 0))
        draw.text((tx, ty), lab, fill=(255, 230, 0), font=font)
    return sheet
