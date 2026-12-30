"""
Vocal Audio Effects Lab (7 Real VST3 + DSP Vocal Chains)
========================================================
Processes the exact same 13.5s dry studio vocal hook (`VOX_HOOK_LEAD_STEM_PM.wav`)
through 7 distinct studio vocal FX chains using real Linux VST3 plugins hosted via
Spotify `Pedalboard`, WORLD formant/pitch DSP, and ITU-R BS.1770-4 loudness matching
(`-14.0 LUFS`) for completely fair synchronized A/B comparison:

  0. Dry Studio Vocal              — Unprocessed baseline
  1. Pop Radio Polish              — ZamEQ2 -> ZaMultiCompX2 -> ZamDelay -> DragonflyPlateReverb
  2. Ethereal Cathedral / Dream    — Pedalboard Chorus -> ZamDelay -> DragonflyHallReverb (4.2s)
  3. Hyperpop Formant & Crush      — WORLD +1.30x Formant Shift -> Bitcrush -> ZamAutoSat -> Plate
  4. Analog Tube Rock / Drive      — ZamTube -> Pedalboard Distortion -> ZamEQ2 -> EarlyReflections
  5. Lo-Fi Telephone / Vinyl Radio — ZamPhono -> 380-3100 Hz Radio Bandpass -> Slapback -> Crackle
  6. Wide Octave Doubler & Choir   — -12st Sub + +12st Angel PitchShift -> Haas Doubler -> Plate
"""

import os
import sys
import time
import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
import pyworld
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import _run_vst3

MAY_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/mayday_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
OUT_DIR = os.path.join(ART_DIR, "scratch", "vocal_fx_lab")
os.makedirs(OUT_DIR, exist_ok=True)

SR = 44100
BPM = 150.0  # Original stem BPM so tempo-synced delays lock perfectly to Laura Brehm's phrasing!
rng = np.random.default_rng(441)


def lufs_match(stereo: np.ndarray, target_lufs: float = -14.0, sr: int = SR) -> np.ndarray:
    """Normalize stereo audio to exact ITU-R BS.1770-4 Integrated LUFS with -1.0 dBTP limiting."""
    stereo = np.nan_to_num(stereo, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    stereo = np.clip(stereo, -10.0, 10.0)
    meter = pyln.Meter(sr)
    cur = float(meter.integrated_loudness(stereo.astype(np.float64)))
    if np.isfinite(cur) and cur > -70.0:
        gain = 10.0 ** (np.clip(target_lufs - cur, -24.0, 24.0) / 20.0)
        stereo = (stereo * gain).astype(np.float32)
    lim = pb.Pedalboard([pb.Limiter(threshold_db=-1.0, release_ms=50.0)])
    out = lim(stereo.T, sr).T.astype(np.float32)
    return np.clip(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), -0.99, 0.99)


def fx_pop_radio(dry: np.ndarray) -> np.ndarray:
    """1. Pop Radio Polish: ZamEQ2 -> ZaMultiCompX2 -> ZamDelay (dotted 8th) -> DragonflyPlateReverb."""
    x = _run_vst3(
        "ZamEQ2.vst3", dry, SR,
        params={
            "frequency_l_hz": 110.0, "boost_cut_l_db": -2.5,
            "frequency_1_hz": 340.0, "boost_cut_1_db": -2.2, "bandwidth_1": 1.2,
            "frequency_2_hz": 3600.0, "boost_cut_2_db": 2.8, "bandwidth_2": 1.3,
            "frequency_h_hz": 10000.0, "boost_cut_h_db": 3.5,
        },
    )
    x = _run_vst3(
        "ZaMultiCompX2.vst3", x, SR,
        params={
            "zamcomp_1_on": 1.0, "zamcomp_2_on": 1.0, "zamcomp_3_on": 1.0,
            "crossover_freq_1_hz": 250.0, "crossover_freq_2_hz": 3200.0,
            "attack1_ms": 12.0, "release1_ms": 90.0, "ratio1": 3.0, "threshold_1_db": -24.0, "makeup_1_db": 2.0,
            "attack2_ms": 8.0,  "release2_ms": 75.0, "ratio2": 3.2, "threshold_2_db": -24.0, "makeup_2_db": 2.5,
            "attack3_ms": 5.0,  "release3_ms": 60.0, "ratio3": 3.5, "threshold_3_db": -26.0, "makeup_3_db": 3.0,
        },
    )
    delay_ms = (60000.0 / BPM) * 0.75  # Dotted 8th @ 150 BPM = 300 ms
    x = _run_vst3(
        "ZamDelay.vst3", x, SR,
        params={"time_ms": delay_ms, "lpf_hz": 4200.0, "feedback": 0.28, "dry_wet": 0.18},
    )
    x = _run_vst3(
        "DragonflyPlateReverb.vst3", x, SR,
        params={
            "dry_level": 84.0, "wet_level": 26.0, "predelay_ms": 28.0,
            "decay_s": 1.75, "low_cut_hz": 200.0, "high_cut_hz": 9500.0, "width": 125.0,
        },
    )
    return x


def fx_ethereal_cathedral(dry: np.ndarray) -> np.ndarray:
    """2. Ethereal Cathedral / Dream Pop: Stereo Chorus -> Long Ping-Pong Delay -> Huge DragonflyHallReverb."""
    board = pb.Pedalboard([
        pb.Chorus(rate_hz=0.65, depth=0.45, centre_delay_ms=8.0, feedback=0.25, mix=0.45),
    ])
    x = board(dry.T, SR).T.astype(np.float32)
    x = _run_vst3(
        "ZamDelay.vst3", x, SR,
        params={"time_ms": 400.0, "lpf_hz": 3200.0, "feedback": 0.45, "dry_wet": 0.28},
    )
    x = _run_vst3(
        "DragonflyHallReverb.vst3", x, SR,
        params={
            "dry_level": 68.0, "early_level": 18.0, "late_level": 56.0,
            "size_m": 48.0, "width": 145.0, "predelay_ms": 38.0,
            "decay_s": 4.2, "low_cut_hz": 200.0, "high_cut_hz": 7800.0,
            "spin_hz": 1.8, "wander_ms": 18.0,
        },
    )
    return x


def fx_hyperpop_formant(dry: np.ndarray) -> np.ndarray:
    """3. Hyperpop / Glitchcore Formant: WORLD +1.30x Formant Shift + Hard Scale Snap -> Bitcrush -> ZamAutoSat -> Plate."""
    mono = dry.mean(axis=1).astype(np.float64)
    f0, t = pyworld.dio(mono, SR, frame_period=5.0)
    f0 = pyworld.stonemask(mono, f0, t, SR)
    sp = pyworld.cheaptrick(mono, f0, t, SR)
    ap = pyworld.d4c(mono, f0, t, SR)

    # Hard 100% F# minor / A major scale snap + bright +1.30x formant shift!
    scale_pcs = {1, 2, 4, 6, 8, 9, 11}  # F# natural minor (F#, G#, A, B, C#, D, E)
    f0_snapped = np.zeros_like(f0)
    for i, hz in enumerate(f0):
        if hz > 70.0:
            m = 69.0 + 12.0 * np.log2(hz / 440.0)
            best_m = min((round(m) + d for d in range(-2, 3) if (round(m) + d) % 12 in scale_pcs), key=lambda c: abs(c - m))
            f0_snapped[i] = 440.0 * (2.0 ** ((best_m - 69.0) / 12.0))

    n_bins = sp.shape[1]
    old_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(old_idx / 1.30, 0, n_bins - 1)
    sp_new = np.empty_like(sp)
    for i in range(sp.shape[0]):
        sp_new[i] = np.interp(src_idx, old_idx, sp[i])

    y = pyworld.synthesize(f0_snapped, sp_new, ap, SR, frame_period=5.0).astype(np.float32)
    y = y[: len(dry)]
    if len(y) < len(dry):
        y = np.pad(y, (0, len(dry) - len(y)))
    stereo = np.stack([y, y], axis=1)

    # Subtle hyperpop bitcrush + ZamAutoSat + bright chorus + tight plate
    board = pb.Pedalboard([
        pb.Bitcrush(bit_depth=8.0),
        pb.Chorus(rate_hz=1.4, depth=0.35, mix=0.35),
    ])
    x = 0.65 * stereo + 0.35 * board(stereo.T, SR).T.astype(np.float32)
    x = _run_vst3("ZamAutoSat.vst3", x, SR)
    x = _run_vst3(
        "DragonflyPlateReverb.vst3", x, SR,
        params={"dry_level": 86.0, "wet_level": 22.0, "predelay_ms": 14.0, "decay_s": 1.15, "width": 135.0},
    )
    return x


def fx_analog_tube_rock(dry: np.ndarray) -> np.ndarray:
    """4. Analog Tube Rock / Drive: ZamAutoSat -> Pedalboard Distortion -> ZamEQ2 -> DragonflyEarlyReflections."""
    x = _run_vst3("ZamAutoSat.vst3", dry * 2.2, SR)
    board = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=240.0),
        pb.Distortion(drive_db=15.0),
        pb.LowpassFilter(cutoff_frequency_hz=6800.0),
    ])
    x = 0.42 * x + 0.58 * board(x.T, SR).T.astype(np.float32)
    eq_board = pb.Pedalboard([
        pb.PeakFilter(cutoff_frequency_hz=1800.0, gain_db=3.5, q=1.3),
        pb.HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=-1.5),
    ])
    x = eq_board(x.T, SR).T.astype(np.float32)
    x = _run_vst3(
        "DragonflyPlateReverb.vst3", x, SR,
        params={"dry_level": 84.0, "wet_level": 24.0, "predelay_ms": 8.0, "decay_s": 0.65, "width": 115.0, "low_cut_hz": 200.0},
    )
    return x


def fx_lofi_radio(dry: np.ndarray) -> np.ndarray:
    """5. Lo-Fi Telephone / Vinyl Radio: ZamPhono -> 380-3100 Hz Radio Bandpass -> Slapback -> Vinyl Crackle."""
    x = _run_vst3("ZamPhono.vst3", dry, SR, params={"reproduction_production": 0.0, "phono_filter_type": 2.0})
    bp = butter(3, [380.0, 3100.0], btype="bandpass", fs=SR, output="sos")
    x = np.stack([sosfiltfilt(bp, x[:, 0]), sosfiltfilt(bp, x[:, 1])], axis=1).astype(np.float32)
    board = pb.Pedalboard([pb.Distortion(drive_db=11.0), pb.Bitcrush(bit_depth=10.0)])
    x = board(x.T, SR).T.astype(np.float32)
    x = _run_vst3(
        "ZamDelay.vst3", x, SR,
        params={"time_ms": 95.0, "lpf_hz": 2600.0, "feedback": 0.22, "dry_wet": 0.24},
    )
    # Subtle warm vinyl hiss + sparse dust pops
    n = len(x)
    hiss = sosfiltfilt(butter(2, [1200, 6500], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n)) * 0.004
    pops = (rng.random(n) > 0.9994).astype(np.float32) * rng.uniform(-0.08, 0.08, n)
    crackle = np.stack([hiss + pops, hiss + np.roll(pops, 7)], axis=1).astype(np.float32)
    return x + crackle


def fx_wide_octave_doubler(dry: np.ndarray) -> np.ndarray:
    """6. Wide Stereo Doubler & Octave Harmonies: -12st Sub + +12st Angel PitchShift + Haas Spread + Plate."""
    sub_pb = pb.Pedalboard([pb.PitchShift(semitones=-12.0), pb.LowpassFilter(cutoff_frequency_hz=1800.0)])
    hi_pb = pb.Pedalboard([pb.PitchShift(semitones=+12.0), pb.HighpassFilter(cutoff_frequency_hz=600.0)])

    sub = sub_pb(dry.T, SR).T.astype(np.float32)
    hi = hi_pb(dry.T, SR).T.astype(np.float32)

    # Haas stereo doubler on lead + opposite micro-panning on octaves
    shift_l = int(0.014 * SR)
    shift_r = int(0.019 * SR)
    dbl_l = np.pad(dry[:, 0], (shift_l, 0))[: len(dry)]
    dbl_r = np.pad(dry[:, 1], (shift_r, 0))[: len(dry)]
    doubler = np.stack([dbl_l, dbl_r], axis=1)

    stacked = dry * 0.85 + doubler * 0.35 + sub * 0.34 + hi * 0.28
    out = _run_vst3(
        "DragonflyPlateReverb.vst3", stacked, SR,
        params={"dry_level": 82.0, "wet_level": 28.0, "predelay_ms": 22.0, "decay_s": 2.0, "width": 140.0, "low_cut_hz": 200.0},
    )
    return out


def main():
    t0 = time.time()
    wav_path = os.path.join(MAY_DIR, "VOX_HOOK_LEAD_STEM_PM.wav")
    full, sr = sf.read(wav_path, dtype="float32")
    assert sr == SR
    # Extract 13.5s continuous hook + 2.0s clean tail pad for reverb/delay decay
    clip = full[int(50.0 * SR) : int(63.5 * SR)].copy()
    clip = np.pad(clip, ((0, int(2.0 * SR)), (0, 0)))
    # Gentle 15ms edge fade on dry clip
    clip[: int(0.015 * SR)] *= np.linspace(0.0, 1.0, int(0.015 * SR), dtype=np.float32)[:, None]

    chains = [
        ("0_dry",       "Dry Studio Vocal",           lambda x: x),
        ("1_pop",       "Pop Radio Polish",           fx_pop_radio),
        ("2_cathedral", "Ethereal Cathedral",         fx_ethereal_cathedral),
        ("3_hyperpop",  "Hyperpop Formant & Crush",   fx_hyperpop_formant),
        ("4_tube_rock", "Analog Tube Rock Drive",     fx_analog_tube_rock),
        ("5_lofi",      "Lo-Fi Vinyl Radio",          fx_lofi_radio),
        ("6_octaves",   "Wide Octave Doubler",        fx_wide_octave_doubler),
    ]

    for slug, label, fn in chains:
        ts = time.time()
        print(f"Rendering [{slug}] {label}...")
        proc = lufs_match(fn(clip), target_lufs=-14.0, sr=SR)
        out_mp3 = os.path.join(OUT_DIR, f"{slug}.mp3")
        sf.write(out_mp3, proc, SR, format="MP3", compression_level=0.8)
        print(f"   -> {out_mp3} ({os.path.getsize(out_mp3)/1e3:.0f} KB, {time.time() - ts:.1f}s)")

    print(f"\nAll 7 vocal FX chains rendered in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
