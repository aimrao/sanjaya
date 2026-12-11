"""Optional CLAP ranking of music tracks against text prompts (CPU).

Needs the ``clap`` extra (``uv sync --extra clap``), which installs ``transformers``; nothing here imports
it until :func:`rank_tracks` runs.
"""

from __future__ import annotations

import importlib.util
import io
import os
import threading
from pathlib import Path

import numpy as np

from .util import atomic_write_bytes, atomic_write_text, hash_file, log

CLAP_SR = 48000
CROP_S = 10.0
_MISSING = "CLAP ranking needs the optional extra: uv sync --extra clap"
_MODELS: dict[str, tuple] = {}
_LOCK = threading.Lock()
# Hub checkpoints published with untrained projection heads -> a trained equivalent.
# https://huggingface.co/laion/larger_clap_music/discussions/6
_REPLACEMENTS = {"laion/larger_clap_music": "laion/larger_clap_music_and_speech"}


def model_name(cfg) -> str:
    """The CLAP checkpoint actually used for ``cfg.music.clap_model``."""
    name = cfg.music.clap_model
    return _REPLACEMENTS.get(name, name)


def clap_available() -> bool:
    return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None


def _load(name: str):
    with _LOCK:
        if name in _MODELS:
            return _MODELS[name]
        try:
            import torch
            from transformers import ClapModel, ClapProcessor
        except ImportError as e:
            raise RuntimeError(_MISSING) from e
        torch.set_num_threads(os.cpu_count() or 4)
        log.info("loading CLAP model %s (CPU)", name)
        model = ClapModel.from_pretrained(name).to("cpu").eval()
        heads = [getattr(model, a) for a in ("text_projection", "audio_projection") if getattr(model, a, None) is not None]
        biases = [p for h in heads for n, p in h.named_parameters() if n.endswith("bias")]
        if biases and all(not bool(p.detach().abs().sum()) for p in biases):
            raise RuntimeError(f"CLAP checkpoint {name} has untrained projection heads; set music.clap_model "
                               "to a trained one, e.g. laion/larger_clap_music_and_speech")
        proc = ClapProcessor.from_pretrained(name)
        _MODELS[name] = (model, proc)
        return model, proc


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _as_embedding(out) -> np.ndarray:
    """transformers 5.x returns BaseModelOutputWithPooling (projected embeds in pooler_output); 4.x a tensor."""
    t = getattr(out, "pooler_output", None)
    if t is None:
        t = out if hasattr(out, "detach") else out[0]
    return _l2(t.detach().float().cpu().numpy())


def _crops(wave: np.ndarray, sr: int = CLAP_SR, seconds: float = CROP_S) -> list[np.ndarray]:
    """Deterministic 10 s excerpts: the loudest window and (if different) the middle one."""
    n = int(seconds * sr)
    wave = np.asarray(wave, np.float32)
    if len(wave) <= n:
        return [wave]
    c = np.concatenate([[0.0], np.cumsum(wave.astype(np.float64) ** 2)])
    starts = np.arange(0, len(wave) - n + 1, sr // 2)
    loud = int(starts[int(np.argmax(c[starts + n] - c[starts]))])
    mid = (len(wave) - n) // 2
    crops = [wave[loud: loud + n]]
    if abs(mid - loud) >= sr:
        crops.append(wave[mid: mid + n])
    return crops


def _audio_inputs(proc, crops: list[np.ndarray]):
    for kw in ("audio", "audios"):
        try:
            return proc(**{kw: crops}, sampling_rate=CLAP_SR, return_tensors="pt")
        except (TypeError, ValueError):
            continue
    return proc.feature_extractor(crops, sampling_rate=CLAP_SR, return_tensors="pt")


def _cache_dir(cfg) -> Path:
    """Per-file-hash embedding cache; cleared when the configured model changes."""
    d = Path(cfg.cache_dir) / "clap"
    d.mkdir(parents=True, exist_ok=True)
    stamp = d / "MODEL"
    name = model_name(cfg)
    if not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != name:
        for p in d.glob("*.npy"):
            p.unlink(missing_ok=True)
        atomic_write_text(stamp, name + "\n")
    return d


def _track_embedding(path: Path, cfg, model, proc) -> np.ndarray:
    import torch

    from .music import decode_audio

    cache = _cache_dir(cfg) / f"{hash_file(path)}.npy"
    if cache.exists():
        try:
            return _l2(np.load(cache))
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable CLAP cache %s (%s)", cache.name, e)
    crops = _crops(decode_audio(path, sr=CLAP_SR, mono=True))
    inp = _audio_inputs(proc, crops)
    keys = ("input_features", "is_longer", "attention_mask")
    with torch.inference_mode():
        out = model.get_audio_features(**{k: v for k, v in inp.items() if k in keys})
    emb = _l2(_as_embedding(out).mean(axis=0))
    buf = io.BytesIO()
    np.save(buf, emb)
    atomic_write_bytes(cache, buf.getvalue())
    return emb


def rank_tracks(texts: list[str], tracks: list[Path], cfg) -> np.ndarray:
    """Cosine similarity of each text (rows) to each track (columns)."""
    texts = [str(t) for t in texts]
    tracks = [Path(p) for p in tracks]
    if not texts or not tracks:
        return np.zeros((len(texts), len(tracks)), np.float32)
    if not clap_available():
        raise RuntimeError(_MISSING)
    import torch

    name = model_name(cfg)
    if name != cfg.music.clap_model:
        log.warning("CLAP checkpoint %s is untrained; using %s instead", cfg.music.clap_model, name)
    model, proc = _load(name)
    tok = proc.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        text_emb = _as_embedding(model.get_text_features(
            **{k: v for k, v in tok.items() if k in ("input_ids", "attention_mask")}))
    audio_emb = np.stack([_track_embedding(p, cfg, model, proc) for p in tracks])
    return (text_emb @ audio_emb.T).astype(np.float32)


def assign_tracks(scores: np.ndarray) -> list[int]:
    """Best track per text, distinct while possible; tracks repeat only after every track is used."""
    from scipy.optimize import linear_sum_assignment

    s = np.nan_to_num(np.asarray(scores, np.float64), nan=-1.0)
    if s.ndim != 2:
        raise ValueError("scores must be a 2-D (texts x tracks) array")
    n_texts, n_tracks = s.shape
    if n_texts == 0:
        return []
    if n_tracks == 0:
        raise ValueError("no tracks to assign")
    rounds = -(-n_texts // n_tracks)
    # Each extra use of a track costs more than any score difference, so all tracks are used once before
    # any is used twice, and so on.
    penalty = 2.0 * float(s.max() - s.min()) + 1.0
    cost = np.concatenate([-s + r * penalty for r in range(rounds)], axis=1)
    rows, cols = linear_sum_assignment(cost)
    out = [0] * n_texts
    for r, c in zip(rows, cols, strict=True):
        out[int(r)] = int(c) % n_tracks
    return out
