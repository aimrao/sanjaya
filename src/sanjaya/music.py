"""Music analysis for beat-synced reels.

* :func:`analyze_music` — beats/downbeats (Beat This! on the CPU, or a DSP fallback), per-beat energy and
  drop/chorus candidates; cached per file hash.
* :func:`choose_window` — the part of a track that plays under a reel, with an Instagram-quantized start.
* :func:`cut_grid` — frame-exact cut slots on the beat grid of a chosen window.

All times are seconds. ``MusicAnalysis`` times are file times; ``MusicWindow``/``CutGrid`` times are
reel-relative (file time − ``audio_start_s``).
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import signal as sps
from scipy.ndimage import uniform_filter1d

from .util import hash_file, log, read_json, run, write_json

VERSION = "v1"
SR = 22050
SECTION_NAMES = ("intro", "build", "drop", "outro")
DEFAULT_BEATS_PER_SLOT = {"intro": 4, "build": 2, "drop": 1, "outro": 4}
_SECTION_ENERGY = {"intro": 0.4, "build": 0.6, "drop": 1.0, "outro": 0.4}
_ENERGY_RANGE_DB = 24.0
_N_MELS = 64


# --------------------------------------------------------------------------------------------- data


@dataclass
class MusicAnalysis:
    path: str
    file_hash: str
    duration_s: float
    bpm: float
    beats: list[float]
    downbeats: list[float]
    beat_energy: list[float]
    drops: list[float]
    backend: str

    def to_json(self) -> dict:
        return {
            "version": VERSION,
            "path": self.path,
            "file_hash": self.file_hash,
            "duration_s": round(float(self.duration_s), 5),
            "bpm": round(float(self.bpm), 4),
            "beats": [round(float(t), 5) for t in self.beats],
            "downbeats": [round(float(t), 5) for t in self.downbeats],
            "beat_energy": [round(float(e), 4) for e in self.beat_energy],
            "drops": [round(float(t), 5) for t in self.drops],
            "backend": self.backend,
        }

    @classmethod
    def from_json(cls, d: dict) -> MusicAnalysis:
        return cls(
            path=str(d["path"]),
            file_hash=str(d["file_hash"]),
            duration_s=float(d["duration_s"]),
            bpm=float(d["bpm"]),
            beats=[float(t) for t in d["beats"]],
            downbeats=[float(t) for t in d["downbeats"]],
            beat_energy=[float(e) for e in d["beat_energy"]],
            drops=[float(t) for t in d.get("drops", [])],
            backend=str(d.get("backend", "dsp")),
        )


@dataclass
class MusicWindow:
    audio_start_s: float
    first_downbeat_s: float
    duration_s: float
    drop_s: float | None
    sections: list[tuple[str, float, float]]
    beats: list[tuple[float, bool]]
    bpm: float
    # Normalized energy per entry of ``beats`` (optional; used for slot energy).
    beat_energy: list[float] = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        d["sections"] = [list(s) for s in self.sections]
        d["beats"] = [list(b) for b in self.beats]
        return d

    @classmethod
    def from_json(cls, d: dict) -> MusicWindow:
        return cls(
            audio_start_s=float(d["audio_start_s"]),
            first_downbeat_s=float(d["first_downbeat_s"]),
            duration_s=float(d["duration_s"]),
            drop_s=None if d.get("drop_s") is None else float(d["drop_s"]),
            sections=[(str(n), float(a), float(b)) for n, a, b in d["sections"]],
            beats=[(float(t), bool(db)) for t, db in d["beats"]],
            bpm=float(d["bpm"]),
            beat_energy=[float(e) for e in d.get("beat_energy", [])],
        )


@dataclass
class Slot:
    i: int
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int
    frames: int
    section: str
    energy: float
    on_downbeat: bool
    is_drop: bool


@dataclass
class CutGrid:
    fps: int
    total_frames: int
    slots: list[Slot]
    drop_slot: int | None
    max_error_s: float
    cut_times_s: list[float]  # ideal interior cut times (reel-relative, including the cut offset)

    def to_json(self) -> dict:
        return {
            "fps": self.fps,
            "total_frames": self.total_frames,
            "drop_slot": self.drop_slot,
            "max_error_s": self.max_error_s,
            "cut_times_s": list(self.cut_times_s),
            "slots": [asdict(s) for s in self.slots],
        }


# ------------------------------------------------------------------------------------------- decode


def decode_audio(path: Path, sr: int = SR, mono: bool = True) -> np.ndarray:
    """Decode the first audio stream with ffmpeg to float32 (mono: shape (n,), else (n, 2))."""
    ch = 1 if mono else 2
    res = run(["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-i", str(path), "-map", "0:a:0",
               "-vn", "-sn", "-dn", "-ac", str(ch), "-ar", str(int(sr)), "-f", "f32le", "-acodec", "pcm_f32le",
               "pipe:1"])
    y = np.frombuffer(res.stdout or b"", dtype="<f4").astype(np.float32)
    if not mono:
        y = y[: len(y) // 2 * 2].reshape(-1, 2)
    return y


def _mono(signal: np.ndarray) -> np.ndarray:
    y = np.asarray(signal, dtype=np.float32)
    if y.ndim == 2:
        # (n, ch) or (ch, n)
        y = y.mean(axis=1) if y.shape[0] >= y.shape[1] else y.mean(axis=0)
    return np.ascontiguousarray(y, dtype=np.float32)


# ----------------------------------------------------------------------------------------- features


@dataclass
class _Feats:
    sr: int
    hop: int
    fps: float
    onset: np.ndarray  # (n,) spectral flux of the log-mel spectrum
    logmel: np.ndarray  # (n, n_mels) dB
    power: np.ndarray  # (n,) mean square around each frame centre
    low: np.ndarray  # (n,) mean square below 150 Hz
    hp_env: np.ndarray  # per-sample smoothed energy above 1 kHz (onset refinement)


def _mel_fb(sr: int, n_fft: int, n_mels: int = _N_MELS, fmin: float = 30.0) -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)

    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(sr / 2), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i: i + 3]
        up = (freqs - lo) / max(c - lo, 1e-9)
        down = (hi - freqs) / max(hi - c, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
        if not fb[i].any():
            fb[i, int(np.argmin(np.abs(freqs - c)))] = 1.0
    return fb


def _mel_centres(sr: int, n_mels: int = _N_MELS, fmin: float = 30.0) -> np.ndarray:
    m = np.linspace(2595.0 * np.log10(1.0 + fmin / 700.0), 2595.0 * np.log10(1.0 + sr / 2 / 700.0), n_mels + 2)
    return 700.0 * (10.0 ** (m[1:-1] / 2595.0) - 1.0)


def _block_mean(x2: np.ndarray, n: int, hop: int) -> np.ndarray:
    """Mean of ``x2`` over [t*hop - hop/2, t*hop + hop/2) for t in range(n)."""
    c = np.concatenate([[0.0], np.cumsum(x2, dtype=np.float64)])
    starts = np.clip(np.arange(n) * hop - hop // 2, 0, len(x2))
    ends = np.clip(starts + hop, 0, len(x2))
    cnt = np.maximum(ends - starts, 1)
    return ((c[ends] - c[starts]) / cnt).astype(np.float64)


def _features(y: np.ndarray, sr: int) -> _Feats:
    y = _mono(y)
    hop = max(1, round(sr / 100))
    fps = sr / hop
    n_fft = 1 << round(math.log2(sr * 0.046))
    n = 1 + len(y) // hop
    pad = n_fft // 2
    yp = np.pad(y, (pad, pad + hop))
    frames = np.lib.stride_tricks.sliding_window_view(yp, n_fft)[::hop][:n]
    win = sps.get_window("hann", n_fft).astype(np.float32)
    fb = _mel_fb(sr, n_fft)
    mel = np.empty((n, fb.shape[0]), np.float32)
    step = 4096
    for s in range(0, n, step):
        spec = np.abs(sfft.rfft(frames[s: s + step] * win, axis=1)) ** 2
        mel[s: s + step] = spec @ fb.T
    logmel = 10.0 * np.log10(mel + 1e-12)
    ref = float(logmel.max()) if logmel.size else 0.0
    logmel = np.maximum(logmel, ref - 80.0)
    flux = np.maximum(0.0, np.diff(logmel, axis=0)).mean(axis=1) if n > 1 else np.zeros(0)
    onset = np.concatenate([[0.0], flux]).astype(np.float64)

    power = _block_mean(y.astype(np.float64) ** 2, n, hop)
    if len(y) > 64:
        low_sig = sps.sosfiltfilt(sps.butter(4, 150.0, "low", fs=sr, output="sos"), y)
        hp_sig = sps.sosfiltfilt(sps.butter(2, 1000.0, "high", fs=sr, output="sos"), y)
    else:
        low_sig = hp_sig = y
    low = _block_mean(np.asarray(low_sig, np.float64) ** 2, n, hop)
    hp_env = uniform_filter1d((np.asarray(hp_sig, np.float32) ** 2), size=max(3, int(0.002 * sr)))
    return _Feats(sr=sr, hop=hop, fps=fps, onset=onset, logmel=logmel, power=power, low=low,
                  hp_env=hp_env.astype(np.float32))


# ------------------------------------------------------------------------------------ DSP tracking


def _tempo(onset: np.ndarray, fps: float, prior_bpm: float = 120.0, sigma_oct: float = 0.6,
           lo_bpm: float = 60.0, hi_bpm: float = 200.0) -> float:
    """Dominant tempo (BPM): onset autocorrelation weighted by a log-Gaussian prior."""
    o = onset - onset.mean()
    n = len(o)
    max_lag = int(math.ceil(fps * 60.0 / lo_bpm)) + 2
    if n < 2 * max_lag or not np.any(o):
        return prior_bpm
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(o, nfft)) ** 2, nfft)[: max_lag + 2]
    ac = np.maximum(ac / (ac[0] + 1e-12), 0.0)
    lags = np.arange(max(1, int(math.floor(fps * 60.0 / hi_bpm))), int(math.ceil(fps * 60.0 / lo_bpm)) + 1)
    bpm = 60.0 * fps / lags
    score = ac[lags] * np.exp(-0.5 * (np.log2(bpm / prior_bpm) / sigma_oct) ** 2)
    lag = int(lags[int(np.argmax(score))])

    def peak(x: float) -> int:
        lo, hi = max(1, int(math.floor(x)) - 1), min(len(ac) - 2, int(math.ceil(x)) + 1)
        return lo + int(np.argmax(ac[lo: hi + 1]))

    # Octave check: if the pulse twice as fast is (almost) as periodic, it is the beat (e.g. 170 vs 85).
    half = peak(lag / 2)
    if 60.0 * fps / half <= hi_bpm and ac[half] >= 0.85 * ac[lag]:
        lag = half
    frac = 0.0
    if 1 <= lag < len(ac) - 1:
        a, b, c = ac[lag - 1], ac[lag], ac[lag + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            frac = float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return 60.0 * fps / (lag + frac)


def _dp_beats(onset: np.ndarray, period: float, tightness: float = 100.0) -> np.ndarray:
    """Ellis (2007) dynamic-programming beat tracker; returns beat frame indices."""
    n = len(onset)
    std = onset.std()
    if n < 4 or std <= 0:
        return np.zeros(0, int)
    o = onset / std
    sig = max(period / 32.0, 0.5)
    x = np.arange(-int(math.ceil(4 * sig)), int(math.ceil(4 * sig)) + 1)
    local = np.convolve(o, np.exp(-0.5 * (x / sig) ** 2), mode="same")
    lo = max(1, round(period / 2))
    hi = max(lo + 1, round(2 * period))
    offs = np.arange(lo, hi + 1)
    tx = -tightness * np.log(offs / period) ** 2
    cum = np.zeros(n)
    back = np.full(n, -1, dtype=int)
    for s in range(0, n, lo):
        e = min(n, s + lo)
        i = np.arange(s, e)[:, None]
        z = i - offs[None, :]
        vals = np.where(z >= 0, cum[np.clip(z, 0, None)] + tx[None, :], -np.inf)
        j = np.argmax(vals, axis=1)
        rows = np.arange(e - s)
        best = vals[rows, j]
        has = np.isfinite(best)
        cum[s:e] = local[s:e] + np.where(has, best, 0.0)
        back[s:e] = np.where(has, z[rows, j], -1)
    first = np.nonzero(local >= 0.01 * local.max())[0]
    if first.size:
        back[: first[0] + 1] = -1
    # last beat: the last local maximum of the cumulative score above half the median of maxima
    is_max = np.zeros(n, bool)
    is_max[1:-1] = (cum[1:-1] > cum[:-2]) & (cum[1:-1] >= cum[2:])
    if not is_max.any():
        return np.zeros(0, int)
    thr = 0.5 * np.median(cum[is_max])
    last = int(np.nonzero(is_max & (cum >= thr))[0].max())
    beats = [last]
    while back[beats[-1]] >= 0:
        beats.append(int(back[beats[-1]]))
    beats = np.array(beats[::-1], dtype=int)
    # trim weak leading/trailing beats (silence before/after the music)
    boe = np.convolve(local[beats], sps.windows.hann(5, sym=True), mode="same")
    thr = 0.5 * math.sqrt(float((boe ** 2).mean()))
    valid = np.nonzero(boe > thr)[0]
    if valid.size:
        beats = beats[valid.min(): valid.max() + 1]
    return beats


def _refine_beats(times: np.ndarray, hp_env: np.ndarray, sr: int, radius: float = 0.03) -> np.ndarray:
    """Snap each beat to the sharpest high-frequency energy rise within ±radius (if salient)."""
    out = times.astype(np.float64).copy()
    k = max(1, int(0.001 * sr))
    r = int(radius * sr)
    floor_rise = math.log(2.0)
    for i, t in enumerate(times):
        c = int(round(t * sr))
        a = max(0, c - r - k)
        b = min(len(hp_env), c + r + k + 1)
        seg = hp_env[a:b].astype(np.float64)
        if len(seg) < 2 * k + 3:
            continue
        le = np.log(seg + seg.max() * 1e-3 + 1e-12)
        d = le[2 * k:] - le[: -2 * k]
        centers = a + k + np.arange(len(d))
        d = np.where(np.abs(centers - c) <= r, d, -np.inf)
        j = int(np.argmax(d))
        if d[j] >= floor_rise:
            out[i] = centers[j] / sr
    return out


def _downbeat_phase(times: np.ndarray, f: _Feats, meter: int = 4) -> int:
    """Phase of the downbeats (beat index modulo ``meter``; 4/4 by default).

    Scores each phase by low-band (<150 Hz) energy and onset strength at its beats, plus the harmonic
    change into the beat (chords and bass notes tend to change on the downbeat)."""
    return int(np.argmax(_phase_scores(times, f, meter)))


def _phase_scores(times: np.ndarray, f: _Feats, meter: int = 4) -> np.ndarray:
    if len(times) < 2 * meter:
        return np.eye(meter)[0]
    period = float(np.median(np.diff(times)))
    w = max(1, round(min(0.1, 0.5 * period) * f.fps))
    n = len(f.onset)
    idx = np.clip(np.round(times * f.fps).astype(int), 0, n - 1)
    low, loud, on = [], [], []
    for a in idx:
        b = min(n, a + w)
        low.append(10 * math.log10(f.low[a:b].mean() + 1e-12))
        loud.append(10 * math.log10(f.power[a:b].mean() + 1e-12))
        on.append(f.onset[max(0, a - 4): a + 3].max())
    # per-beat mean log-mel below ~2 kHz -> change from the previous beat
    nb = max(8, int(np.searchsorted(_mel_centres(f.sr, f.logmel.shape[1]), 2000.0)))
    cm = np.concatenate([np.zeros((1, nb)), np.cumsum(f.logmel[:, :nb], axis=0, dtype=np.float64)])
    ends = np.append(idx[1:], min(n, idx[-1] + max(1, round(period * f.fps))))
    ends = np.maximum(ends, idx + 1)
    mel = (cm[ends] - cm[idx]) / (ends - idx)[:, None]
    hc = np.concatenate([[0.0], np.sqrt(((mel[1:] - mel[:-1]) ** 2).mean(axis=1))])
    hc[0] = float(np.median(hc[1:]))

    def z(v):
        v = np.asarray(v, np.float64)
        s = v.std()
        return (v - v.mean()) / s if s > 1e-9 else np.zeros_like(v)

    feat = z(low) + z(loud) + z(on) + z(hc)
    return np.array([feat[k::meter].mean() for k in range(meter)])


def _regularize_downbeats(beats: np.ndarray, downbeats: np.ndarray, f: _Feats) -> np.ndarray:
    """Snap downbeats onto beats; if their bar lengths are erratic, impose one meter and phase."""
    if len(beats) < 8:
        return beats[::4]
    if len(downbeats):
        j = np.clip(np.searchsorted(beats, downbeats), 1, len(beats) - 1)
        idx = np.unique(np.where(np.abs(beats[j - 1] - downbeats) <= np.abs(beats[j] - downbeats), j - 1, j))
    else:
        idx = np.zeros(0, int)
    meter = 4
    if len(idx) >= 4:
        vals, counts = np.unique(np.diff(idx), return_counts=True)
        mode = int(vals[np.argmax(counts)])
        if mode in (3, 4) and counts.max() >= 0.8 * (len(idx) - 1):
            return beats[idx]
        meter = mode if mode in (3, 4) else 4
    agree = np.array([np.count_nonzero(idx % meter == k) for k in range(meter)], np.float64)
    feat = _phase_scores(beats, f, meter)
    ok = agree >= 0.9 * agree.max() if agree.max() > 0 else np.ones(meter, bool)
    phase = int(np.argmax(np.where(ok, feat, -np.inf)))
    return beats[phase::meter]


def _trim_silent_edges(beats: np.ndarray, f: _Feats) -> np.ndarray:
    """Drop leading/trailing beats that fall in (near) digital silence."""
    if len(beats) < 8:
        return beats
    n = len(f.power)
    a = np.clip(np.round((beats - 0.05) * f.fps).astype(int), 0, n - 1)
    b = np.clip(np.round((beats + 0.15) * f.fps).astype(int), 1, n)
    cp = np.concatenate([[0.0], np.cumsum(f.power)])
    db = 10 * np.log10((cp[np.maximum(b, a + 1)] - cp[a]) / np.maximum(b - a, 1) + 1e-12)
    loud = np.nonzero(db >= np.percentile(db, 90) - 40.0)[0]
    if not loud.size:
        return beats
    return beats[loud[0]: loud[-1] + 1]


def _dsp_beats(y: np.ndarray, sr: int, f: _Feats | None = None) -> tuple[np.ndarray, np.ndarray]:
    f = f or _features(y, sr)
    if len(f.onset) < 16 or f.onset.max() <= 0:
        return np.zeros(0), np.zeros(0)
    bpm0 = _tempo(f.onset, f.fps)
    period = f.fps * 60.0 / bpm0
    frames = _dp_beats(f.onset, period)
    if len(frames) < 2:
        return np.zeros(0), np.zeros(0)
    times = _refine_beats(frames / f.fps, f.hp_env, sr)
    times = np.sort(times)
    keep = [0]
    for i in range(1, len(times)):
        if times[i] - times[keep[-1]] >= 0.5 * period / f.fps:
            keep.append(i)
    times = times[keep]
    phase = _downbeat_phase(times, f)
    return times, times[phase::4]


# ------------------------------------------------------------------------------------- Beat This!

_BT_MODELS: dict[str, object] = {}
_BT_FAILED: dict[str, str] = {}
_BT_LOCK = threading.Lock()


def _load_beat_this(checkpoint: str):
    with _BT_LOCK:
        if checkpoint in _BT_MODELS:
            return _BT_MODELS[checkpoint]
        import torch
        from beat_this.inference import Audio2Beats

        torch.set_num_threads(os.cpu_count() or 4)
        # The checkpoint is fetched through torch hub on first use (needs network once).
        model = Audio2Beats(checkpoint_path=checkpoint, device="cpu", dbn=False)
        _BT_MODELS[checkpoint] = model
        return model


def _beat_this_ready(cfg) -> bool:
    ck = cfg.music.beat_checkpoint
    if ck in _BT_FAILED:
        return False
    try:
        _load_beat_this(ck)
        return True
    except Exception as e:  # any failure (no network, missing package, bad checkpoint) -> DSP
        _BT_FAILED[ck] = f"{type(e).__name__}: {e}"
        log.warning("Beat This! unavailable (%s); using the DSP beat tracker", _BT_FAILED[ck])
        return False


def _beat_this(y: np.ndarray, sr: int, checkpoint: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    model = _load_beat_this(checkpoint)
    with torch.inference_mode():
        beats, downbeats = model(np.ascontiguousarray(y, dtype=np.float32), sr)
    return np.sort(np.asarray(beats, np.float64)), np.sort(np.asarray(downbeats, np.float64))


def _track(y: np.ndarray, sr: int, cfg, f: _Feats | None) -> tuple[np.ndarray, np.ndarray, str]:
    want = cfg.music.beat_backend
    if want == "beat_this":
        b, d = _beat_this(y, sr, cfg.music.beat_checkpoint)
        return b, d, "beat_this"
    if want == "auto" and _beat_this_ready(cfg):
        try:
            b, d = _beat_this(y, sr, cfg.music.beat_checkpoint)
            if len(b) < 4 and len(y) / sr > 10:
                raise RuntimeError(f"only {len(b)} beats found")
            return b, d, "beat_this"
        except Exception as e:
            log.warning("Beat This! failed (%s: %s); using the DSP beat tracker", type(e).__name__, e)
    b, d = _dsp_beats(y, sr, f)
    return b, d, "dsp"


def track_beats(signal: np.ndarray, sr: int, cfg) -> tuple[np.ndarray, np.ndarray, str]:
    """Beat and downbeat times (seconds) and the backend used ("beat_this" or "dsp")."""
    return _track(_mono(signal), int(sr), cfg, None)


# ------------------------------------------------------------------------------- energy/structure


def _bpm_from_beats(beats: np.ndarray, fallback: float = 120.0) -> float:
    if len(beats) < 2:
        return fallback
    d = np.diff(beats)
    med = float(np.median(d))
    if med <= 0:
        return fallback
    sel = d[np.abs(d - med) <= 0.08 * med]
    return 60.0 / float(sel.mean() if sel.size else med)


def _novelty(x: np.ndarray, w: int = 16) -> np.ndarray:
    """Foote checkerboard novelty over per-beat feature vectors, normalized to 0..1."""
    n = len(x)
    if n < 4:
        return np.zeros(n)
    z = (x - x.mean(0)) / (x.std(0) + 1e-6)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    ssm = z @ z.T
    w = max(1, min(w, n // 2))
    pos = np.arange(-w, w) + 0.5
    v = np.exp(-0.5 * (pos / (w / 2)) ** 2) * np.sign(pos)
    kern = np.outer(v, v)
    sp = np.pad(ssm, w)
    nov = np.array([float((kern * sp[i: i + 2 * w, i: i + 2 * w]).sum()) for i in range(n)])
    nov = np.maximum(nov, 0.0)
    return nov / nov.max() if nov.max() > 0 else nov


def _rise(v: np.ndarray, i: int, k: int) -> float:
    nxt, prv = v[i: i + k], v[max(0, i - k): i]
    if not len(nxt) or not len(prv):
        return 0.0
    return float(nxt.mean() - prv.mean())


def _structure(beats: np.ndarray, downbeats: np.ndarray, f: _Feats, duration: float):
    """Per-beat normalized energy and drop candidates (strongest first)."""
    n = len(beats)
    if n == 0:
        return np.zeros(0), []
    period = float(np.median(np.diff(beats))) if n > 1 else 0.5
    ends = np.append(beats[1:], min(duration, beats[-1] + period))
    nfr = len(f.power)
    a = np.clip(np.round(beats * f.fps).astype(int), 0, nfr - 1)
    e = np.clip(np.round(ends * f.fps).astype(int), 0, nfr)
    e = np.maximum(e, a + 1)
    cp = np.concatenate([[0.0], np.cumsum(f.power)])
    cl = np.concatenate([[0.0], np.cumsum(f.low)])
    cm = np.concatenate([np.zeros((1, f.logmel.shape[1])), np.cumsum(f.logmel, axis=0, dtype=np.float64)])
    cnt = (e - a).astype(np.float64)
    e_db = 10 * np.log10((cp[e] - cp[a]) / cnt + 1e-12)
    low_db = 10 * np.log10((cl[e] - cl[a]) / cnt + 1e-12)
    mel = (cm[e] - cm[a]) / cnt[:, None]
    hi = float(np.percentile(e_db, 98))
    energy = np.clip((e_db - (hi - _ENERGY_RANGE_DB)) / _ENERGY_RANGE_DB, 0.0, 1.0)
    e_c = np.maximum(e_db, hi - 30.0)
    low_c = np.maximum(low_db, float(np.percentile(low_db, 98)) - 30.0)
    band_db = mel.mean(axis=1)  # mean band level: brightness/density changes count, not just bass
    bands = mel.reshape(n, 16, -1).mean(axis=2) if mel.shape[1] % 16 == 0 else mel
    nov = _novelty(bands, 16)

    idx = np.searchsorted(beats, downbeats - 1e-6)
    idx = idx[(idx < n)]
    cands = []
    for i in idx:
        i = int(i)
        if i < 8 or n - i < 8:
            continue
        r = 0.5 * (_rise(e_c, i, 16) + _rise(e_c, i, 8))
        rl = 0.5 * (_rise(low_c, i, 16) + _rise(low_c, i, 8))
        rb = 0.5 * (_rise(band_db, i, 16) + _rise(band_db, i, 8))
        comb = 0.4 * r + 0.3 * rl + 0.3 * rb
        nv = float(nov[max(0, i - 1): i + 2].max())
        cands.append((i, comb, comb / 6.0 + 0.5 * nv))
    drops = []
    for i, comb, score in cands:
        if comb < 1.0:
            continue
        if any(abs(j - i) <= 12 and (s2 > score or (s2 == score and j < i)) for j, _, s2 in cands if j != i):
            continue
        drops.append((score, float(beats[i])))
    drops.sort(key=lambda x: (-x[0], x[1]))
    return energy, [t for _, t in drops[:8]]


# ---------------------------------------------------------------------------------------- analysis


def _cache_path(cfg, file_hash: str, backend: str) -> Path:
    return Path(cfg.cache_dir) / "music" / f"{file_hash}_{backend}_{VERSION}.json"


def _load_cached(cfg, file_hash: str, backend: str, path: Path) -> MusicAnalysis | None:
    p = _cache_path(cfg, file_hash, backend)
    if not p.exists():
        return None
    try:
        d = read_json(p)
        if d.get("version") != VERSION:
            return None
        an = MusicAnalysis.from_json(d)
    except Exception as e:
        log.warning("ignoring unreadable music cache %s (%s)", p, e)
        return None
    an.path = str(path)
    log.debug("music analysis cache hit: %s", p.name)
    return an


def analyze_music(path: Path, cfg) -> MusicAnalysis:
    path = Path(path)
    file_hash = hash_file(path)
    want = cfg.music.beat_backend
    use_cache = bool(cfg.music.analysis_cache)
    if use_cache:
        hit = _load_cached(cfg, file_hash, "dsp" if want == "dsp" else "beat_this", path)
        if hit:
            return hit
        # In auto mode a DSP result is reused only when Beat This! cannot run here.
        if want == "auto" and not _beat_this_ready(cfg):
            hit = _load_cached(cfg, file_hash, "dsp", path)
            if hit:
                return hit
    y = decode_audio(path, SR)
    duration = len(y) / SR
    f = _features(y, SR)
    beats, downbeats, backend = _track(y, SR, cfg, f)
    beats = np.asarray(beats, np.float64)
    downbeats = np.asarray(downbeats, np.float64)
    if len(beats) < 4:
        bpm0 = _tempo(f.onset, f.fps) if len(f.onset) else 120.0
        log.warning("%s: no usable beats found; using a %.1f BPM grid", path.name, bpm0)
        beats = np.arange(0.0, max(duration, 0.0), 60.0 / bpm0)
        downbeats = beats[::4]
    else:
        beats = _trim_silent_edges(beats, f)
        downbeats = _regularize_downbeats(beats, downbeats, f)
    beats = np.round(beats, 5)
    downbeats = np.round(downbeats, 5)
    energy, drops = _structure(beats, downbeats, f, duration)
    an = MusicAnalysis(path=str(path), file_hash=file_hash, duration_s=duration, bpm=_bpm_from_beats(beats),
                       beats=[float(t) for t in beats], downbeats=[float(t) for t in downbeats],
                       beat_energy=[float(e) for e in energy], drops=drops, backend=backend)
    an = MusicAnalysis.from_json(an.to_json())  # identical whether fresh or loaded from the cache
    log.info("%s: %.1f BPM, %d beats, %d drop candidates (%s)", path.name, an.bpm, len(an.beats),
             len(an.drops), backend)
    if use_cache:
        write_json(_cache_path(cfg, file_hash, backend), an.to_json())
    return an


# ------------------------------------------------------------------------------------------ window


def _quantize(t: float, q: float) -> float:
    if q <= 0:
        return float(t)
    a = round(math.floor(t / q) * q, 6)
    if a > t:
        a = round(a - q, 6)
    return max(0.0, a)


def _grid(an: MusicAnalysis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beats = np.asarray(an.beats, np.float64)
    dbs = np.asarray(an.downbeats, np.float64)
    energy = np.asarray(an.beat_energy, np.float64)
    if len(beats) < 2:
        period = 60.0 / (an.bpm or 120.0)
        beats = np.arange(0.0, max(an.duration_s, period), period)
        dbs = beats[::4]
    if len(dbs) == 0:
        dbs = beats[::4]
    if len(energy) != len(beats):
        energy = np.full(len(beats), 0.5)
    return beats, dbs, energy


def _drop_position_score(rel: float) -> float:
    if 0.3 <= rel <= 0.6:
        return 1.0 - abs(rel - 0.4)
    dist = 0.3 - rel if rel < 0.3 else rel - 0.6
    return 0.7 * math.exp(-0.5 * (dist / 0.1) ** 2)


def _window_score(an, beats, dbs, energy, d, a, T, period, bar, exclude) -> tuple[float, float | None]:
    end = a + T
    m = (beats >= a) & (beats < end)
    e_in = energy[m]
    b_in = beats[m]
    mean_e = float(e_in.mean()) if e_in.size else 0.0
    # silence: long quiet runs or long stretches without beats
    quiet_run = run_len = 0
    for q in e_in < 0.12:
        run_len = run_len + 1 if q else 0
        quiet_run = max(quiet_run, run_len)
    gaps = np.diff(np.concatenate([[d], b_in[b_in >= d], [end]])) if b_in.size else np.array([T])
    silence = max(quiet_run * period, float(gaps.max()) - period)
    pen_silence = 0.6 * max(0.0, silence - 1.0)
    # drop placement
    best_drop, drop_term = None, 0.0
    for rank, x in enumerate(an.drops):
        if x < d + 0.9 * bar or x > end - 0.9 * bar:
            continue
        i = int(np.searchsorted(beats, x - 1e-6))
        strength = (0.3 + min(1.0, 3.0 * max(0.0, _rise(energy, i, 16)))) / (1.0 + 0.3 * rank)
        s = _drop_position_score((x - a) / T) * strength
        if s > drop_term:
            best_drop, drop_term = x, s
    # end near a bar boundary
    end_dist = float(np.min(np.abs(dbs - end))) if dbs.size else bar / 2
    end_pen = 0.3 * min(1.0, end_dist / (bar / 2))
    # overlap with windows used by other reels
    ov = sum(max(0.0, min(end, float(e1)) - max(a, float(s1))) for s1, e1 in exclude)
    score = 2.0 * drop_term + mean_e - pen_silence - end_pen - 4.0 * ov / max(T, 1e-9)
    return score, best_drop


def _energy_drop(bt: np.ndarray, en: np.ndarray, dbs_rel: np.ndarray, T: float, bar: float,
                 first_rel: float) -> float | None:
    best, best_r = None, 0.12
    for x in dbs_rel:
        if x < first_rel + 0.9 * bar or x > T - 0.9 * bar:
            continue
        i = int(np.searchsorted(bt, x - 1e-6))
        r = _rise(en, i, 8)
        if r > best_r:
            best, best_r = float(x), r
    return best


def _sections(T: float, dbs_rel: np.ndarray, drop_rel: float | None, bt: np.ndarray, en: np.ndarray,
              bar: float) -> list[tuple[str, float, float]]:
    if T <= 0:
        return [("intro", 0.0, max(T, 0.0))]
    bnd = [0.0] + [float(x) for x in dbs_rel[1:] if 0.0 < x < T - 0.25 * bar] + [T]
    if drop_rel is not None and 0.0 < drop_rel < T and not any(abs(x - drop_rel) < 1e-6 for x in bnd):
        bnd = sorted(bnd + [float(drop_rel)])
    K = len(bnd) - 1
    mean_all = float(en.mean()) if en.size else 0.5
    bar_e = []
    for k in range(K):
        m = (bt >= bnd[k] - 1e-6) & (bt < bnd[k + 1] - 1e-6)
        bar_e.append(float(en[m].mean()) if m.any() else mean_all)
    bar_e = np.asarray(bar_e)
    labels = ["intro"] * K
    kd = None
    if drop_rel is not None:
        hits = [k for k in range(1, K) if abs(bnd[k] - drop_rel) < 1e-6]
        kd = hits[0] if hits else None
    if kd is not None:
        rest = K - kd
        n_out = 0 if rest <= 1 else (1 if rest <= 5 else 2)
        lim = K - n_out
        drop_end = min(kd + 4, lim)
        ref = float(bar_e[kd:drop_end].mean())
        while drop_end < min(kd + 8, lim) and bar_e[drop_end] >= 0.85 * ref:
            drop_end += 1
        for k in range(max(1, kd - 4), kd):
            labels[k] = "build"
        for k in range(kd, drop_end):
            labels[k] = "drop"
        for k in range(drop_end, lim):
            labels[k] = "build"
        for k in range(lim, K):
            labels[k] = "outro"
    elif K > 1:
        n_out = 0 if K <= 2 else (1 if K < 10 else 2)
        mid = list(range(1, K - n_out))
        if mid:
            vals = bar_e[mid]
            lo, hi = float(vals.min()), float(vals.max())
            if hi - lo < 0.08:  # flat energy: steady pacing
                for k in mid:
                    labels[k] = "build"
            else:
                thr = 0.5 * (lo + hi)
                for k in mid:
                    labels[k] = "drop" if bar_e[k] >= thr else "build"
        for k in range(K - n_out, K):
            labels[k] = "outro"
    out: list[tuple[str, float, float]] = []
    for k in range(K):
        if out and out[-1][0] == labels[k]:
            out[-1] = (labels[k], out[-1][1], bnd[k + 1])
        else:
            out.append((labels[k], bnd[k], bnd[k + 1]))
    return [(n, round(a, 6), round(b, 6)) for n, a, b in out]


def choose_window(an: MusicAnalysis, target_s: float, quantum_s: float = 1.0,
                  exclude: Sequence[tuple[float, float]] = ()) -> MusicWindow:
    """Pick the stretch of ``an`` that plays under a reel of ``target_s`` seconds.

    The musical start is a downbeat; the audio start is that downbeat floored to ``quantum_s`` (Instagram
    only lets the music start on whole seconds), so a short lead-in plays before the first downbeat."""
    T = float(target_s)
    if T <= 0:
        raise ValueError("target_s must be positive")
    q = max(0.0, float(quantum_s))
    exclude = [(float(s), float(e)) for s, e in exclude]
    beats, dbs, energy = _grid(an)
    period = 60.0 / _bpm_from_beats(beats, an.bpm or 120.0)
    bar = float(np.median(np.diff(dbs))) if len(dbs) > 1 else 4 * period
    fits = [(float(d), _quantize(float(d), q)) for d in dbs]
    ok = [(d, a) for d, a in fits if a + T <= an.duration_s + 1e-6]
    drop: float | None = None
    if ok:
        best = None
        for d, a in ok:
            score, x = _window_score(an, beats, dbs, energy, d, a, T, period, bar, exclude)
            if best is None or score > best[0] + 1e-9:
                best = (score, d, a, x)
        _, d, a, drop = best
    else:
        d, a = fits[0] if fits else (0.0, 0.0)
        log.warning("track (%.1f s) is shorter than the %.1f s reel; shortening the window",
                    an.duration_s, T)
        T = max(0.0, an.duration_s - a)
    end = a + T
    m = (beats >= a - 1e-9) & (beats < end - 1e-9)
    bt = np.round(beats[m] - a, 6)
    en = energy[m]
    db_set = {round(float(x), 5) for x in dbs}
    is_db = [round(float(x), 5) in db_set for x in beats[m]]
    dbs_rel = np.round(dbs[(dbs >= d - 1e-9) & (dbs < end - 1e-9)] - a, 6)
    first_rel = round(d - a, 6)
    drop_rel = round(drop - a, 6) if drop is not None else _energy_drop(bt, en, dbs_rel, T, bar, first_rel)
    sections = _sections(T, dbs_rel, drop_rel, bt, en, bar)
    return MusicWindow(
        audio_start_s=a,
        first_downbeat_s=d,
        duration_s=T,
        drop_s=drop_rel,
        sections=sections,
        beats=[(float(t), bool(b)) for t, b in zip(bt, is_db, strict=True)],
        bpm=round(_bpm_from_beats(beats[m], an.bpm or 120.0), 3),
        beat_energy=[float(x) for x in en],
    )


# ---------------------------------------------------------------------------------------- cut grid

_PRI_GRID, _PRI_SECTION, _PRI_DROP = 1, 2, 3


def _section_at(sections: list[tuple[str, float, float]], t: float) -> str:
    for name, a, b in sections:
        if a - 1e-6 <= t < b - 1e-6:
            return name
    return sections[-1][0] if sections else "drop"


def _frame(x: float, fps: int) -> int:
    return int(math.floor(x * fps + 0.5))


def cut_grid(win: MusicWindow, fps: int, *, cut_offset_ms: float = 0.0, min_slot_s: float = 0.4,
             beats_per_slot: dict[str, int] | None = None, hook_min_s: float = 1.5) -> CutGrid:
    """Frame-exact slots whose cuts land on beats (shifted by ``cut_offset_ms``)."""
    fps = round(float(fps))
    if fps <= 0:
        raise ValueError("fps must be positive")
    T = float(win.duration_s)
    total = max(1, int(round(T * fps)))
    off = float(cut_offset_ms) / 1000.0
    eps = 1e-6
    bps = {**DEFAULT_BEATS_PER_SLOT, **(beats_per_slot or {})}

    energies = list(win.beat_energy) if len(win.beat_energy) == len(win.beats) else [None] * len(win.beats)
    rows = sorted((float(t), bool(db), e) for (t, db), e in zip(win.beats, energies, strict=True)
                  if 0.0 <= float(t) < T)
    if rows:
        times = np.array([r[0] for r in rows])
        is_db = np.array([r[1] for r in rows], bool)
        beat_e = [r[2] for r in rows]
    else:
        p = 60.0 / (win.bpm or 120.0)
        times = np.arange(0.0, T, p)
        is_db = np.arange(len(times)) % 4 == 0
        beat_e = [None] * len(times)
    period = float(np.median(np.diff(times))) if len(times) > 1 else 60.0 / (win.bpm or 120.0)
    sections = sorted(win.sections, key=lambda s: s[1]) or [("drop", 0.0, T)]

    cuts: dict[float, int] = {}

    def add(t: float, p: int) -> None:
        if eps < t < T - eps:
            cuts[t] = max(cuts.get(t, 0), p)

    for name, s0, s1 in sections:
        idx = np.nonzero((times >= s0 - 1e-4) & (times < s1 - 1e-4))[0]
        if not idx.size:
            continue
        n = max(1, int(bps.get(name, 2)))
        while n * period < min_slot_s - 1e-9:
            n *= 2
        on_start = abs(times[idx[0]] - s0) <= 0.02 and s0 > eps
        if on_start:
            anchor = int(idx[0])
        else:
            dbi = idx[is_db[idx]]
            anchor = int(dbi[0]) if dbi.size else int(idx[0])
        for i in idx:
            if i >= anchor and (i - anchor) % n == 0:
                add(float(times[i]), _PRI_SECTION if (i == anchor and on_start) else _PRI_GRID)
    drop_t = None
    if win.drop_s is not None and eps < win.drop_s < T - eps:
        drop_t = float(win.drop_s)
        add(drop_t, _PRI_DROP)

    # hook: the first slot runs from 0 to the first cut at or after hook_min_s
    for t in list(cuts):
        if t < hook_min_s - eps and cuts[t] < _PRI_DROP:
            del cuts[t]

    kept: list[float] = []
    for t in sorted(cuts):
        while True:
            prev = kept[-1] if kept else 0.0
            if t - prev >= min_slot_s - eps:
                kept.append(t)
                break
            if kept and cuts[t] > cuts[kept[-1]]:
                kept.pop()
                continue
            break
    while kept and T - kept[-1] < min_slot_s - eps and cuts[kept[-1]] < _PRI_DROP:
        kept.pop()

    # frame quantization from absolute times (no drift); drop cuts that would collide
    final: list[tuple[float, int]] = []
    for t in kept:
        b = _frame(t + off, fps)
        if b <= 0 or b >= total:
            continue
        while final and b <= final[-1][1] and cuts[t] > cuts[final[-1][0]]:
            final.pop()
        if final and b <= final[-1][1]:
            continue
        final.append((t, b))

    music_starts = [0.0] + [t for t, _ in final]
    music_ends = music_starts[1:] + [T]
    frames = [0] + [b for _, b in final] + [total]
    ideal = [0.0] + [round(t + off, 6) for t, _ in final] + [T]
    slots: list[Slot] = []
    drop_slot = None
    for i in range(len(music_starts)):
        ms, me = music_starts[i], music_ends[i]
        sec = _section_at(sections, ms)
        sel = [e for t, e in zip(times, beat_e, strict=True) if ms - 1e-6 <= t < me - 1e-6 and e is not None]
        energy = float(np.mean(sel)) if sel else _SECTION_ENERGY.get(sec, 0.5)
        near = np.abs(times - ms) <= 1e-3 if len(times) else np.zeros(0, bool)
        on_db = bool(near.any() and is_db[near].any())
        is_drop = drop_t is not None and i > 0 and abs(ms - drop_t) < 1e-9
        if is_drop:
            drop_slot = i
        slots.append(Slot(i=i, start_s=ideal[i], end_s=ideal[i + 1], start_frame=frames[i],
                          end_frame=frames[i + 1], frames=frames[i + 1] - frames[i], section=sec,
                          energy=round(energy, 4), on_downbeat=on_db, is_drop=is_drop))
    errs = [abs(b / fps - (t + off)) for t, b in final]
    return CutGrid(fps=fps, total_frames=total, slots=slots, drop_slot=drop_slot,
                   max_error_s=float(max(errs)) if errs else 0.0,
                   cut_times_s=[round(t + off, 6) for t, _ in final])
