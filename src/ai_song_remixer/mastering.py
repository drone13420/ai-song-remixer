"""
ai_song_remixer.mastering — Studio VST3 Audio FX & Mastering Engine
===================================================================
Drives real Linux VST3 plugins from `drone13420/awesome-audio-software` via Spotify `Pedalboard`
plus ITU-R BS.1770-4 loudness metering (`pyloudnorm`) and Mid/Side stereo imaging:

  - Vocal / Lead Bus FX: `ZamDelay.vst3` (tempo-synced) + `DragonflyPlateReverb.vst3`
  - Synth / Pad Bus FX : `DragonflyHallReverb.vst3`
  - Master Bus Chain   : 30 Hz HPF -> <120 Hz Sub Mono-Center -> M/S High-Air Widener ->
                         Parallel `ZamAutoSat.vst3` -> `ZaMultiCompX2.vst3` (3-Band) ->
                         `ZamEQ2.vst3` Mastering EQ -> LUFS Calibration -> Pedalboard Limiter
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
from scipy.signal import butter, sosfiltfilt

VST3_DIR = "/usr/lib/vst3"


def _run_vst3(plugin_filename: str, stereo: np.ndarray, sr: int, params: Dict[str, Any] | None = None) -> np.ndarray:
    """Load a VST3 plugin via Pedalboard, apply parameters, and process (N, 2) float32 audio (auto dual-mono if 1-ch)."""
    path = os.path.join(VST3_DIR, plugin_filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"VST3 plugin not found: {path}")

    def _make_plug():
        p = pb.load_plugin(path)
        if params:
            for k, v in params.items():
                if k in p.parameters:
                    setattr(p, k, v)
        return p

    plug = _make_plug()
    try:
        out = plug(stereo.T.astype(np.float32), sr)
        return out.T.astype(np.float32)
    except ValueError as e:
        if "expects 1 input channels" not in str(e) and "does not support 2-channel" not in str(e):
            raise
        # Dual-mono processing with independent plugin instances for L and R channels
        out_l = plug(stereo[:, 0:1].T.astype(np.float32), sr)[0]
        plug_r = _make_plug()
        out_r = plug_r(stereo[:, 1:2].T.astype(np.float32), sr)[0]
        return np.stack([out_l, out_r], axis=1).astype(np.float32)


def measure_audio_metrics(stereo: np.ndarray, sr: int = 44100) -> Dict[str, float]:
    """Compute Integrated LUFS (ITU-R BS.1770-4), Peak dBFS, RMS dBFS, Crest Factor, and 5-band spectrum."""
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(stereo.astype(np.float64)))
    peak_lin = float(np.max(np.abs(stereo)) + 1e-12)
    rms_lin = float(np.sqrt(np.mean(stereo.astype(np.float64) ** 2)) + 1e-12)
    peak_db = 20.0 * np.log10(peak_lin)
    rms_db = 20.0 * np.log10(rms_lin)
    crest_db = peak_db - rms_db

    mono = stereo.mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    tot = float(fft.sum() + 1e-12)
    bands = {}
    for name, lo, hi in [
        ("sub_pct", 0, 100),
        ("low_pct", 100, 300),
        ("mid_pct", 300, 2000),
        ("pres_pct", 2000, 6000),
        ("air_pct", 6000, 22050),
    ]:
        m = (freqs >= lo) & (freqs < hi)
        bands[name] = round(100.0 * float(fft[m].sum()) / tot, 1)

    return {
        "lufs": round(lufs, 2),
        "peak_db": round(peak_db, 2),
        "rms_db": round(rms_db, 2),
        "crest_db": round(crest_db, 2),
        **bands,
    }


def apply_ms_imaging(stereo: np.ndarray, sr: int = 44100, mono_below_hz: float = 125.0, side_high_boost: float = 1.22) -> np.ndarray:
    """
    Studio Mid/Side stereo imaging:
      - Collapses sub-bass below `mono_below_hz` strictly to mono (tight, phase-coherent club low end)
      - Gently widens high-mid/air (> 1.8 kHz) Side channel by `side_high_boost`
    """
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1])

    # Remove Side energy below mono_below_hz
    hp_side = butter(3, mono_below_hz, btype="highpass", fs=sr, output="sos")
    side = sosfiltfilt(hp_side, side)

    # Gentle air/presence width lift on Side above 1.8 kHz
    hp_air = butter(2, 1800.0, btype="highpass", fs=sr, output="sos")
    side = side + (side_high_boost - 1.0) * sosfiltfilt(hp_air, side)

    left = mid + side
    right = mid - side
    return np.stack([left, right], axis=1).astype(np.float32)


def process_vocal_fx_vst3(stereo: np.ndarray, sr: int = 44100, bpm: float = 128.0) -> np.ndarray:
    """Apply tempo-synced `ZamDelay.vst3` (dotted-8th/8th) + `DragonflyPlateReverb.vst3` to vocals."""
    delay_ms = (60000.0 / bpm) * 0.75
    delayed = _run_vst3(
        "ZamDelay.vst3",
        stereo,
        sr,
        params={
            "time_ms": min(1000.0, delay_ms),
            "lpf_hz": 3600.0,
            "feedback": 0.24,
            "dry_wet": 0.16,
        },
    )
    plated = _run_vst3(
        "DragonflyPlateReverb.vst3",
        delayed,
        sr,
        params={
            "dry_level": 86.0,
            "wet_level": 24.0,
            "predelay_ms": 24.0,
            "decay_s": 1.65,
            "low_cut_hz": 200.0,
            "high_cut_hz": 8800.0,
            "width": 120.0,
        },
    )
    return plated


def process_hall_fx_vst3(stereo: np.ndarray, sr: int = 44100, wet_pct: float = 22.0) -> np.ndarray:
    """Apply `DragonflyHallReverb.vst3` studio concert hall reverb to pads, piano, strings, and leads."""
    return _run_vst3(
        "DragonflyHallReverb.vst3",
        stereo,
        sr,
        params={
            "dry_level": 88.0,
            "early_level": 12.0,
            "late_level": wet_pct,
            "size_m": 24.0,
            "width": 115.0,
            "predelay_ms": 18.0,
            "decay_s": 1.85,
            "low_cut_hz": 200.0,
            "high_cut_hz": 9200.0,
        },
    )


def master_track_vst3(
    stereo: np.ndarray,
    sr: int = 44100,
    target_lufs: float = -9.0,
    ceiling_db: float = -1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full multi-stage VST3 Studio Mastering Chain:
      1. 30 Hz subsonic HPF
      2. Mid/Side Imaging (mono sub < 125 Hz, +22% Side air > 1.8 kHz)
      3. Parallel `ZamAutoSat.vst3` analog harmonic saturation (20% blend)
      4. `ZaMultiCompX2.vst3` 3-band mastering multiband compression
      5. `ZamEQ2.vst3` mastering tonal polish (-1.3 dB @ 320 Hz, +1.4 dB @ 3.2 kHz, +1.8 dB shelf @ 9.5 kHz)
      6. ITU-R BS.1770-4 LUFS gain staging to `target_lufs`
      7. Spotify `Pedalboard` brickwall Limiter (`ceiling_db` true-peak ceiling)
    """
    before_metrics = measure_audio_metrics(stereo, sr=sr)

    # 1. Subsonic rumble cleanup (30 Hz)
    hp30 = butter(2, 30.0, btype="highpass", fs=sr, output="sos")
    x = np.stack([sosfiltfilt(hp30, stereo[:, 0]), sosfiltfilt(hp30, stereo[:, 1])], axis=1).astype(np.float32)

    # 2. Mid/Side stereo imaging
    x = apply_ms_imaging(x, sr=sr, mono_below_hz=125.0, side_high_boost=1.22)

    # 3. Parallel ZamAutoSat.vst3 harmonic glue (20% wet)
    sat = _run_vst3("ZamAutoSat.vst3", x, sr)
    x = (0.80 * x + 0.20 * sat).astype(np.float32)

    # 4. ZaMultiCompX2.vst3 — 3-band mastering multiband compression (all 3 bands engaged!)
    x = _run_vst3(
        "ZaMultiCompX2.vst3",
        x,
        sr,
        params={
            "zamcomp_1_on": 1.0, "zamcomp_2_on": 1.0, "zamcomp_3_on": 1.0,
            "crossover_freq_1_hz": 220.0, "crossover_freq_2_hz": 2800.0,
            "attack1_ms": 18.0, "release1_ms": 120.0, "ratio1": 2.2, "threshold_1_db": -18.0, "knee1_db": 3.0, "makeup_1_db": 1.0,
            "attack2_ms": 12.0, "release2_ms": 95.0,  "ratio2": 2.0, "threshold_2_db": -20.0, "knee2_db": 3.0, "makeup_2_db": 1.2,
            "attack3_ms": 8.0,  "release3_ms": 75.0,  "ratio3": 2.4, "threshold_3_db": -22.0, "knee3_db": 3.0, "makeup_3_db": 1.5,
        },
    )

    # 5. ZamEQ2.vst3 — gentle mastering tonal polish
    x = _run_vst3(
        "ZamEQ2.vst3",
        x,
        sr,
        params={
            "frequency_l_hz": 75.0,   "boost_cut_l_db": 0.6,
            "frequency_1_hz": 320.0,  "boost_cut_1_db": -1.3, "bandwidth_1": 1.1,
            "frequency_2_hz": 3200.0, "boost_cut_2_db": 1.4,  "bandwidth_2": 1.2,
            "frequency_h_hz": 9500.0, "boost_cut_h_db": 1.8,
            "master_gain_db": 0.0,
        },
    )

    # 6. ITU-R BS.1770-4 LUFS gain staging before final brickwall limiter
    meter = pyln.Meter(sr)
    cur_lufs = float(meter.integrated_loudness(x.astype(np.float64)))
    if np.isfinite(cur_lufs):
        gain_db = np.clip(target_lufs - cur_lufs, -12.0, 14.0)
        x = (x * (10.0 ** (gain_db / 20.0))).astype(np.float32)

    # 7. Spotify Pedalboard brickwall Limiter (-1.0 dBTP ceiling)
    lim = pb.Pedalboard([pb.Limiter(threshold_db=ceiling_db, release_ms=55.0)])
    x = lim(x.T, sr).T.astype(np.float32)

    after_metrics = measure_audio_metrics(x, sr=sr)
    return x, {
        "before": before_metrics,
        "after": after_metrics,
        "chain": [
            "30 Hz Subsonic HPF",
            "Mid/Side Imaging (Mono <125 Hz, +22% Side >1.8 kHz)",
            "ZamAutoSat.vst3 (20% Parallel Analog Saturation)",
            "ZaMultiCompX2.vst3 (3-Band Multiband Compression)",
            "ZamEQ2.vst3 (-1.3 dB @ 320 Hz, +1.4 dB @ 3.2 kHz, +1.8 dB @ 9.5 kHz)",
            f"ITU-R BS.1770-4 LUFS Stage ({target_lufs:.1f} LUFS) + Pedalboard Limiter ({ceiling_db:.1f} dBTP)",
        ],
    }
