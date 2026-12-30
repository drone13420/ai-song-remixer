"""Stem downbeat detection, pitch-preserving FFmpeg atempo stretching, and WSOLA latency trimming."""

from __future__ import annotations

import os
import subprocess
from typing import Tuple

import numpy as np
import soundfile as sf


def _detect_onset_times(mono: np.ndarray, sr: int, max_seconds: float = 12.0, hop_ms: float = 2.0) -> np.ndarray:
    """Return onset peak timestamps (in seconds) using an RMS envelope first-difference detector."""
    hop = max(1, int(round(sr * (hop_ms / 1000.0))))
    limit = min(len(mono), int(round(sr * max_seconds)))
    if limit <= hop * 2:
        return np.array([], dtype=np.float64)

    n_frames = limit // hop
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    diff = np.maximum(0.0, np.diff(env))
    max_diff = float(np.max(diff))
    if max_diff <= 1e-9:
        return np.array([], dtype=np.float64)

    thr = max_diff * 0.18
    peaks = []
    i = 0
    while i < len(diff):
        if diff[i] > thr:
            j = min(len(diff), i + 50)
            p = i + int(np.argmax(diff[i:j]))
            peaks.append(p * (hop / sr))
            i = p + 60
        else:
            i += 1
    return np.array(peaks, dtype=np.float64)


def measure_grid_error_ms(audio: np.ndarray, sr: int, bpm: float, subdiv: int = 2, max_seconds: float = 8.0) -> float:
    """Measure median signed onset offset (ms) relative to a BPM subdivision grid (subdiv=2 -> 8th notes)."""
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    peaks = _detect_onset_times(mono, sr, max_seconds=max_seconds)
    if len(peaks) == 0:
        return 0.0
    grid = (60.0 / bpm) / float(subdiv)
    errs = ((peaks + grid / 2.0) % grid) - (grid / 2.0)
    return float(np.median(errs) * 1000.0)


def detect_grid_offset(wav_path: str, src_bpm: float, subdiv: int = 2, max_seconds: float = 12.0) -> float:
    """Detect leading pre-roll silence offset (seconds) before Bar 1 Beat 1 in a raw stem WAV."""
    audio, sr = sf.read(wav_path, dtype="float32")
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    first_nz = float(np.argmax(np.abs(mono) > 0.01) / sr)
    err_s = measure_grid_error_ms(mono, sr, src_bpm, subdiv=subdiv, max_seconds=max_seconds) / 1000.0
    grid = (60.0 / src_bpm) / float(subdiv)
    # Snap first_nz to the detected grid phase so pre-roll silence is accurately removed
    base = err_s % grid
    if first_nz > base + grid * 0.5:
        n_steps = round((first_nz - base) / grid)
        return max(0.0, base + n_steps * grid)
    return max(0.0, base)


def _build_atempo_chain(ratio: float) -> str:
    """Build a valid ffmpeg atempo filter chain for any positive tempo ratio."""
    factors = []
    rem = float(ratio)
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def stretch_and_sync_stem(
    src_wav: str,
    dst_wav: str,
    src_bpm: float,
    dst_bpm: float,
    start_bar: int = 0,
    duration_bars: int = 8,
    preroll_sec: float | None = None,
    sr: int = 44100,
    fade_ms: float = 5.0,
) -> Tuple[np.ndarray, float]:
    """
    Trim raw pre-roll, time-stretch a stem from `src_bpm` to `dst_bpm` using pitch-preserving
    FFmpeg WSOLA (`atempo`), and automatically measure & strip WSOLA buffer latency so Beat 1
    locks to 0.000s.

    Returns (synced_stereo_float32, measured_residual_error_ms).
    """
    if preroll_sec is None:
        preroll_sec = detect_grid_offset(src_wav, src_bpm)

    src_bar_sec = (60.0 / src_bpm) * 4.0
    dst_bar_sec = (60.0 / dst_bpm) * 4.0
    ss_sec = preroll_sec + start_bar * src_bar_sec
    # Grab a small tail buffer so WSOLA latency trimming never runs short
    read_sec = duration_bars * src_bar_sec + 0.6

    ratio = dst_bpm / src_bpm
    atempo_filter = _build_atempo_chain(ratio)

    tmp_wav = dst_wav + ".tmp_atempo.wav"
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{ss_sec:.6f}",
        "-i", src_wav,
        "-t", f"{read_sec:.6f}",
        "-filter:a", atempo_filter,
        "-ar", str(sr),
        tmp_wav,
    ]
    subprocess.run(cmd, check=True)

    audio, file_sr = sf.read(tmp_wav, dtype="float32")
    os.remove(tmp_wav)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    # Measure and strip ffmpeg atempo WSOLA buffer latency (typically +15 to +25 ms)
    wsola_err_ms = measure_grid_error_ms(audio, file_sr, dst_bpm, subdiv=2, max_seconds=6.0)
    trim_samples = max(0, int(round((wsola_err_ms / 1000.0) * file_sr))) if wsola_err_ms > 2.0 else 0
    target_samples = int(round(duration_bars * dst_bar_sec * file_sr))

    synced = audio[trim_samples : trim_samples + target_samples].copy()
    if len(synced) < target_samples:
        synced = np.pad(synced, ((0, target_samples - len(synced)), (0, 0)))

    fade_n = min(len(synced) // 4, int(round((fade_ms / 1000.0) * file_sr)))
    if fade_n > 0:
        synced[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        synced[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]

    sf.write(dst_wav, synced, file_sr)
    residual_ms = measure_grid_error_ms(synced, file_sr, dst_bpm, subdiv=2, max_seconds=6.0)
    return synced, residual_ms
