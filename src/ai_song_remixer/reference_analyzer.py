"""
Reference Track Mastering Dissector & Spectral Matcher (`reference_analyzer.py`)
================================================================================
Dissects any reference master (FLAC/WAV/MP3) to extract its exact mastering profile:
  - Integrated LUFS, Short-Term 3s LUFS range (LRA), RMS, Peak, Crest Factor
  - 8-Band Mastering Spectral Curve (Sub, Bass, Low-Mid, Mid, Upper-Mid, Presence,
    Brilliance, Air) in both relative dB and % energy
  - Per-band Stereo Width (Side/Mid dB) and Phase Correlation (Low / Mid / High)
  - Musical 6-band Reference EQ + Stereo Width + LUFS Matcher (`match_master_to_reference`)
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
from scipy.signal import butter, sosfiltfilt


SPECTRAL_BANDS: List[Tuple[str, float, float]] = [
    ("sub_20_60",       20.0,    60.0),
    ("bass_60_120",     60.0,   120.0),
    ("lowmid_120_300", 120.0,   300.0),
    ("mid_300_800",    300.0,   800.0),
    ("upmid_800_2k",   800.0,  2000.0),
    ("pres_2k_5k",    2000.0,  5000.0),
    ("bril_5k_10k",   5000.0, 10000.0),
    ("air_10k_20k",  10000.0, 20000.0),
]

STEREO_BANDS: List[Tuple[str, float, float]] = [
    ("low_lt150",      20.0,   150.0),
    ("mid_150_2k",    150.0,  2000.0),
    ("high_gt2k",    2000.0, 18000.0),
]


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if a.ndim == 1:
        return np.stack([a, a], axis=1)
    if a.shape[1] > 2:
        return a[:, :2]
    return a


def analyze_master_profile(audio: np.ndarray, sr: int = 44100) -> Dict[str, Any]:
    """Compute a complete mastering profile (loudness, dynamics, 8-band spectrum, stereo width)."""
    st = _ensure_stereo(audio)
    mono = st.mean(axis=1)

    # 1. Loudness & Dynamics (ITU-R BS.1770-4)
    meter = pyln.Meter(sr)
    lufs_int = float(meter.integrated_loudness(st.astype(np.float64)))
    peak = float(np.max(np.abs(st)) + 1e-12)
    rms = float(np.sqrt(np.mean(st ** 2) + 1e-12))
    peak_db = float(20.0 * np.log10(peak))
    rms_db = float(20.0 * np.log10(rms))
    crest_db = peak_db - rms_db

    # Short-term 3s LUFS distribution -> Loudness Range (LRA = P95 - P10)
    win = int(3.0 * sr)
    hop = int(1.0 * sr)
    st_lufs = []
    for i in range(0, max(1, len(st) - win), hop):
        seg = st[i : i + win]
        if np.sqrt(np.mean(seg ** 2)) < 1e-3:
            continue
        v = float(meter.integrated_loudness(seg.astype(np.float64)))
        if np.isfinite(v) and v > -60.0:
            st_lufs.append(v)
    if st_lufs:
        p10, p50, p95 = np.percentile(st_lufs, [10, 50, 95])
        lra_lu = float(p95 - p10)
    else:
        p10 = p50 = p95 = lufs_int
        lra_lu = 0.0

    # 2. 8-Band Mastering Spectral Tilt (Welch-averaged FFT power)
    n_fft = 16384
    hop_fft = 8192
    hann = np.hanning(n_fft).astype(np.float32)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for i in range(0, max(1, len(mono) - n_fft), hop_fft):
        frame = mono[i : i + n_fft] * hann
        spec = np.fft.rfft(frame)
        psd += (np.abs(spec) ** 2)
        count += 1
    if count > 0:
        psd /= count
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    band_db: Dict[str, float] = {}
    band_power: Dict[str, float] = {}
    total_pwr = 1e-12
    for name, f0, f1 in SPECTRAL_BANDS:
        mask = (freqs >= f0) & (freqs < min(f1, sr * 0.49))
        p = float(np.sum(psd[mask])) + 1e-15
        band_power[name] = p
        total_pwr += p
        band_db[name] = float(10.0 * np.log10(p))

    # Relative spectral tilt anchored to mid_300_800 = 0.0 dB (level-independent!)
    mid_ref = band_db["mid_300_800"]
    band_rel_db = {k: round(v - mid_ref, 2) for k, v in band_db.items()}
    band_pct = {k: round(100.0 * p / total_pwr, 1) for k, p in band_power.items()}

    # 3. Stereo Width (Side/Mid dB) & Phase Correlation per Band
    stereo_info: Dict[str, Dict[str, float]] = {}
    for name, f0, f1 in STEREO_BANDS:
        hi = min(f1, sr * 0.48)
        sos = butter(3, [f0, hi], btype="bandpass", fs=sr, output="sos")
        b = sosfiltfilt(sos, st, axis=0).astype(np.float32)
        L, R = b[:, 0], b[:, 1]
        M = 0.5 * (L + R)
        S = 0.5 * (L - R)
        rms_m = float(np.sqrt(np.mean(M ** 2) + 1e-12))
        rms_s = float(np.sqrt(np.mean(S ** 2) + 1e-12))
        sm_db = float(20.0 * np.log10((rms_s + 1e-9) / (rms_m + 1e-9)))
        corr = float(np.sum(L * R) / (np.sqrt(np.sum(L ** 2) * np.sum(R ** 2)) + 1e-12))
        stereo_info[name] = {"side_vs_mid_db": round(sm_db, 2), "correlation": round(corr, 3)}

    return {
        "loudness": {
            "lufs_int": round(lufs_int, 2),
            "lufs_p10": round(float(p10), 2),
            "lufs_p50": round(float(p50), 2),
            "lufs_p95": round(float(p95), 2),
            "lra_lu": round(lra_lu, 2),
            "rms_db": round(rms_db, 2),
            "peak_db": round(peak_db, 2),
            "crest_db": round(crest_db, 2),
        },
        "spectral_rel_db": band_rel_db,
        "spectral_pct": band_pct,
        "stereo": stereo_info,
    }


def compare_profiles(mix_prof: Dict[str, Any], ref_prof: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact mastering deltas (mix - ref) across loudness, 8-band spectrum, and stereo width."""
    spec_delta = {
        k: round(mix_prof["spectral_rel_db"][k] - ref_prof["spectral_rel_db"][k], 2)
        for k, _, _ in SPECTRAL_BANDS
    }
    stereo_delta = {
        k: round(
            mix_prof["stereo"][k]["side_vs_mid_db"] - ref_prof["stereo"][k]["side_vs_mid_db"], 2
        )
        for k, _, _ in STEREO_BANDS
    }
    return {
        "lufs_delta": round(mix_prof["loudness"]["lufs_int"] - ref_prof["loudness"]["lufs_int"], 2),
        "crest_delta": round(mix_prof["loudness"]["crest_db"] - ref_prof["loudness"]["crest_db"], 2),
        "lra_delta": round(mix_prof["loudness"]["lra_lu"] - ref_prof["loudness"]["lra_lu"], 2),
        "spectral_delta_db": spec_delta,
        "stereo_width_delta_db": stereo_delta,
    }


def match_master_to_reference(
    audio: np.ndarray,
    sr: int,
    ref_prof: Dict[str, Any],
    eq_strength: float = 0.70,
    max_band_db: float = 5.5,
    match_lufs: bool = True,
    ceiling_db: float = -1.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Apply a musical 6-band Reference Matching EQ + M/S width trim + LUFS calibration
    to align `audio` with `ref_prof` (without harsh FFT-bin ringing!).
    """
    st = _ensure_stereo(audio)
    mix_prof = analyze_master_profile(st, sr)
    deltas = compare_profiles(mix_prof, ref_prof)["spectral_delta_db"]

    # Build smooth parametric matching EQ from (ref - mix) = -delta
    def g(band_key: str) -> float:
        return float(np.clip(-deltas[band_key] * eq_strength, -max_band_db, max_band_db))

    eq_gains = {
        "sub_45hz":    round(g("sub_20_60"), 2),
        "bass_90hz":   round(g("bass_60_120"), 2),
        "lowmid_210hz":round(g("lowmid_120_300"), 2),
        "upmid_1300hz":round(g("upmid_800_2k"), 2),
        "pres_3200hz": round(g("pres_2k_5k"), 2),
        "bril_7500hz": round(g("bril_5k_10k"), 2),
        "air_12500hz": round(g("air_10k_20k") * 0.65, 2),
    }

    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=28.0),
        pb.PeakFilter(cutoff_frequency_hz=45.0,    gain_db=eq_gains["sub_45hz"],     q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=90.0,    gain_db=eq_gains["bass_90hz"],    q=1.0),
        pb.PeakFilter(cutoff_frequency_hz=210.0,   gain_db=eq_gains["lowmid_210hz"], q=1.0),
        pb.PeakFilter(cutoff_frequency_hz=1300.0,  gain_db=eq_gains["upmid_1300hz"], q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=3200.0,  gain_db=eq_gains["pres_3200hz"],  q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=7500.0,  gain_db=eq_gains["bril_7500hz"],  q=0.8),
        pb.HighShelfFilter(cutoff_frequency_hz=12500.0, gain_db=eq_gains["air_12500hz"]),
    ])
    y = board(st.T, sr).T.astype(np.float32)

    # Gentle stereo width trim on mids/highs toward reference side/mid ratio
    st_delta = compare_profiles(mix_prof, ref_prof)["stereo_width_delta_db"]
    side_trim_db = float(np.clip(-st_delta["mid_150_2k"] * 0.5, -3.0, 3.0))
    M = 0.5 * (y[:, 0] + y[:, 1])
    S = 0.5 * (y[:, 0] - y[:, 1]) * (10.0 ** (side_trim_db / 20.0))
    y = np.stack([M + S, M - S], axis=1).astype(np.float32)

    # Match target LUFS + clean true-peak limiter
    if match_lufs:
        target_lufs = float(ref_prof["loudness"]["lufs_int"])
        meter = pyln.Meter(sr)
        cur_lufs = float(meter.integrated_loudness(y.astype(np.float64)))
        if np.isfinite(cur_lufs):
            y *= float(10.0 ** ((target_lufs - cur_lufs) / 20.0))

    lim = pb.Pedalboard([pb.Limiter(threshold_db=ceiling_db, release_ms=60.0)])
    y = lim(y.T, sr).T.astype(np.float32)
    y = np.clip(np.nan_to_num(y), -0.99, 0.99).astype(np.float32)

    after_prof = analyze_master_profile(y, sr)
    return y, {
        "eq_gains_db": eq_gains,
        "side_trim_db": round(side_trim_db, 2),
        "before": mix_prof,
        "after": after_prof,
        "remaining_deltas": compare_profiles(after_prof, ref_prof),
    }
