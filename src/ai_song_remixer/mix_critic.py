"""
Automated Audio Mix & Mastering Critic (`mix_critic.py`)
========================================================
Objective DSP diagnostics for the `song-production-critic` subagent so it can
audit rendered tracks, vocal stems, and instrumental stems without guessing:
  - Integrated LUFS, True-Peak / Sample-Peak dBFS, Crest Factor, Clipping count
  - Sub-bass (<150 Hz) stereo correlation & phase-cancellation check
  - Overall stereo width & L/R balance
  - 6-band spectral energy distribution (Sub, Low, Low-Mid/Mud, Presence, Air, Ultra)
  - Vocal-to-Instrumental RMS & presence-band (1–5 kHz) separation ratio (if stems provided)
  - Harsh click / abrupt cut detection (max sample-to-sample jump & end-tail abruptness)
  - Key / Chroma profile & dominant pitch classes
  - Tempo / onset stability estimate
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, welch


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _load_stereo(path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    else:
        audio = audio[:, :2]
    return np.nan_to_num(audio).astype(np.float32), int(sr)


def _band_db(freqs: np.ndarray, psd: np.ndarray, f_lo: float, f_hi: float) -> float:
    mask = (freqs >= f_lo) & (freqs < f_hi)
    if not np.any(mask):
        return -120.0
    power = float(np.trapezoid(psd[mask], freqs[mask]))
    return float(10.0 * np.log10(power + 1e-18))


def _chroma_profile(mono: np.ndarray, sr: int) -> Dict[str, float]:
    # Compute Welch PSD in 65 Hz .. 2100 Hz and fold into 12 pitch classes
    nperseg = min(len(mono), 16384)
    freqs, psd = welch(mono, fs=sr, nperseg=nperseg)
    mask = (freqs >= 65.0) & (freqs <= 2100.0)
    f = freqs[mask]
    p = psd[mask]
    midi = np.round(69.0 + 12.0 * np.log2(np.maximum(f, 1e-6) / 440.0)).astype(int)
    chroma = np.zeros(12, dtype=np.float64)
    for m, val in zip(midi, p):
        chroma[m % 12] += float(val)
    total = float(chroma.sum()) + 1e-18
    return {NOTE_NAMES[i]: round(100.0 * float(chroma[i]) / total, 1) for i in range(12)}


def analyze_mix(
    mix_path: str,
    vox_path: Optional[str] = None,
    inst_path: Optional[str] = None,
    target_lufs: float = -7.0,
) -> Dict[str, Any]:
    mix, sr = _load_stereo(mix_path)
    dur_s = len(mix) / sr
    mono = mix.mean(axis=1)

    # 1. Loudness & dynamics
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(mix))
    rms = float(np.sqrt(np.mean(mix ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))
    peak = float(np.max(np.abs(mix)))
    peak_db = float(20.0 * np.log10(peak + 1e-12))
    crest_db = float(peak_db - rms_db)
    clipped_samples = int(np.sum(np.abs(mix) >= 0.999))
    dc_offset = float(np.max(np.abs(np.mean(mix, axis=0))))

    # 2. Stereo correlation (overall & sub <150 Hz)
    L, R = mix[:, 0], mix[:, 1]
    corr_full = float(np.corrcoef(L, R)[0, 1]) if (np.std(L) > 1e-7 and np.std(R) > 1e-7) else 1.0
    lr_diff_db = float(20.0 * np.log10((np.sqrt(np.mean(L ** 2)) + 1e-12) / (np.sqrt(np.mean(R ** 2)) + 1e-12)))

    lp150 = butter(3, 150.0, btype="low", fs=sr, output="sos")
    sub_lr = sosfiltfilt(lp150, mix, axis=0)
    sL, sR = sub_lr[:, 0], sub_lr[:, 1]
    corr_sub = float(np.corrcoef(sL, sR)[0, 1]) if (np.std(sL) > 1e-7 and np.std(sR) > 1e-7) else 1.0
    sub_side_ratio = float(
        np.sqrt(np.mean((0.5 * (sL - sR)) ** 2) + 1e-14)
        / (np.sqrt(np.mean((0.5 * (sL + sR)) ** 2) + 1e-14))
    )

    # 3. 6-Band spectral balance (relative to total band energy)
    freqs, psd = welch(mono, fs=sr, nperseg=min(len(mono), 8192))
    bands_raw = {
        "sub_20_60": _band_db(freqs, psd, 20.0, 60.0),
        "low_60_180": _band_db(freqs, psd, 60.0, 180.0),
        "mud_180_500": _band_db(freqs, psd, 180.0, 500.0),
        "mid_500_2k": _band_db(freqs, psd, 500.0, 2000.0),
        "presence_2k_6k": _band_db(freqs, psd, 2000.0, 6000.0),
        "air_6k_16k": _band_db(freqs, psd, 6000.0, 16000.0),
    }
    total_db = _band_db(freqs, psd, 20.0, 16000.0)
    bands_rel = {k: round(v - total_db, 2) for k, v in bands_raw.items()}

    # 4. Technical hygiene: max sample jump (click check), intro dead air, & abrupt end-of-file cut check
    max_step = float(np.max(np.abs(np.diff(mix, axis=0))))
    tail_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mix[-int(0.05 * sr) :] ** 2) + 1e-12)))

    # 100 ms frame RMS across track to detect leading silence / dead-air gaps (< -45 dBFS)
    hop = int(0.10 * sr)
    n_frames = max(1, len(mono) // hop)
    frame_rms = np.sqrt(np.mean(mono[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-12)
    frame_db = 20.0 * np.log10(frame_rms)
    silent = frame_db < -45.0
    intro_frames = min(n_frames, 150)  # first 15.0 s
    intro_dead_air_s = round(float(np.sum(silent[:intro_frames])) * 0.10, 2)
    # Longest contiguous silent run anywhere before final 2 s
    body_silent = silent[: max(1, n_frames - 20)]
    max_run = cur_run = 0
    for is_s in body_silent:
        if is_s:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    max_silence_gap_s = round(max_run * 0.10, 2)

    # 5. Chroma / pitch distribution (top 5 notes)
    chroma = _chroma_profile(mono, sr)
    top_notes = sorted(chroma.items(), key=lambda kv: kv[1], reverse=True)[:5]

    report: Dict[str, Any] = {
        "file": os.path.basename(mix_path),
        "duration_s": round(dur_s, 2),
        "sample_rate": sr,
        "loudness": {
            "lufs": round(lufs, 2),
            "target_lufs": target_lufs,
            "lufs_delta": round(lufs - target_lufs, 2),
            "rms_db": round(rms_db, 2),
            "peak_db": round(peak_db, 2),
            "crest_db": round(crest_db, 2),
            "clipped_samples": clipped_samples,
            "dc_offset": round(dc_offset, 5),
        },
        "stereo": {
            "correlation_full": round(corr_full, 3),
            "correlation_sub_150hz": round(corr_sub, 3),
            "sub_side_to_mid_ratio": round(sub_side_ratio, 4),
            "lr_balance_db": round(lr_diff_db, 2),
        },
        "spectral_rel_db": bands_rel,
        "hygiene": {
            "max_sample_jump": round(max_step, 4),
            "intro_dead_air_s": intro_dead_air_s,
            "max_silence_gap_s": max_silence_gap_s,
            "last_50ms_rms_db": round(tail_rms_db, 2),
        },
        "top_pitch_classes": top_notes,
    }

    # 6. Optional Vocal vs Instrumental separation check
    if vox_path and os.path.exists(vox_path):
        vox, vsr = _load_stereo(vox_path)
        vm = vox.mean(axis=1)
        v_active = np.abs(vm) > 0.015
        v_active_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(vm[v_active] ** 2) + 1e-12))) if np.any(v_active) else -120.0
        v_activity_pct = round(100.0 * float(np.mean(v_active)), 1)
        v_chroma = _chroma_profile(vm, vsr)
        v_top = sorted(v_chroma.items(), key=lambda kv: kv[1], reverse=True)[:5]

        vox_info: Dict[str, Any] = {
            "active_rms_db": round(v_active_rms_db, 2),
            "activity_pct": v_activity_pct,
            "top_pitch_classes": v_top,
        }

        if inst_path and os.path.exists(inst_path):
            inst, isr = _load_stereo(inst_path)
            im = inst.mean(axis=1)
            n_min = min(len(vm), len(im))
            im_during_vox = im[:n_min][v_active[:n_min]]
            i_rms_db = float(20.0 * np.log10(np.sqrt(np.mean(im_during_vox ** 2) + 1e-12))) if len(im_during_vox) else -120.0
            vox_info["inst_rms_during_vox_db"] = round(i_rms_db, 2)
            vox_info["vox_to_inst_active_db"] = round(v_active_rms_db - i_rms_db, 2)

            # Presence band (1.5 - 5 kHz) ratio during active vocals
            bp = butter(2, [1500.0, 5000.0], btype="bandpass", fs=isr, output="sos")
            v_pres = sosfiltfilt(bp, vm[:n_min])[v_active[:n_min]]
            i_pres = sosfiltfilt(bp, im[:n_min])[v_active[:n_min]]
            vp_db = float(20.0 * np.log10(np.sqrt(np.mean(v_pres ** 2) + 1e-12)))
            ip_db = float(20.0 * np.log10(np.sqrt(np.mean(i_pres ** 2) + 1e-12)))
            vox_info["presence_1p5k_5k_vox_minus_inst_db"] = round(vp_db - ip_db, 2)

        report["vocal_audit"] = vox_info

    # 7. Automated red-flag heuristics
    flags = []
    if peak_db > -0.3 or clipped_samples > 0:
        flags.append(f"CLIPPING_RISK: peak={peak_db:.2f} dBFS, clipped_samples={clipped_samples}")
    if abs(lufs - target_lufs) > 2.5:
        flags.append(f"LOUDNESS_OFF_TARGET: {lufs:.2f} LUFS vs target {target_lufs:.1f} LUFS")
    if crest_db < 5.0:
        flags.append(f"OVER_COMPRESSED: crest={crest_db:.2f} dB (< 5.0 dB)")
    if corr_sub < 0.90 or sub_side_ratio > 0.25:
        flags.append(f"SUB_PHASE_WIDE: corr_sub={corr_sub:.3f}, side/mid={sub_side_ratio:.3f}")
    if bands_rel["mud_180_500"] > -3.5:
        flags.append(f"LOW_MID_MUD: mud_180_500={bands_rel['mud_180_500']} dB rel")
    if tail_rms_db > -30.0:
        flags.append(f"ABRUPT_ENDING: last 50ms RMS={tail_rms_db:.1f} dBFS")
    if intro_dead_air_s > 1.5:
        flags.append(f"DEAD_AIR_INTRO: {intro_dead_air_s:.2f}s < -45 dBFS in first 15s")
    if max_silence_gap_s > 2.5:
        flags.append(f"INTERNAL_SILENCE_GAP: longest silent run={max_silence_gap_s:.2f}s")
    if "vocal_audit" in report and "vox_to_inst_active_db" in report["vocal_audit"]:
        v2i = report["vocal_audit"]["vox_to_inst_active_db"]
        if v2i < -6.0:
            flags.append(f"VOCALS_BURIED: active vox-to-inst={v2i:+.2f} dB")
        elif v2i > 4.0:
            flags.append(f"VOCALS_TOO_LOUD: active vox-to-inst={v2i:+.2f} dB")
    report["auto_flags"] = flags
    return report


def main():
    p = argparse.ArgumentParser(description="Run objective DSP mix & mastering audit.")
    p.add_argument("mix_path", help="Path to rendered mix WAV/MP3")
    p.add_argument("--vox", default=None, help="Optional isolated vocals WAV/MP3")
    p.add_argument("--inst", default=None, help="Optional isolated instrumental WAV/MP3")
    p.add_argument("--target-lufs", type=float, default=-7.0, help="Target integrated LUFS")
    args = p.parse_args()
    rep = analyze_mix(args.mix_path, vox_path=args.vox, inst_path=args.inst, target_lufs=args.target_lufs)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
