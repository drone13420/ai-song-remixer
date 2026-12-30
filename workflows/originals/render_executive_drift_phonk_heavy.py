"""
"EXECUTIVE DRIFT (OVERDRIVE)" — 148 BPM, F# Minor (Aggressive / Heavy Drift Phonk)
==================================================================================
Heavier, darker, blown-out Russian/Brazilian-style Drift Phonk upgrade of EXECUTIVE DRIFT:
  - Dual-detuned, hard-overdriven chromatic TR-808 cowbell lead + 1/16th triplet stutters
    and octave+fifth power-chord cowbell overdrive in the Final Drop
  - Massive blown-out gliding 808 sub + distorted mid-bass growl layer (`110–780 Hz`)
  - Bone-crushing hard-clipped Phonk kick, layered Memphis snare/clap, 1/32nd pitched hat rolls,
    and vinyl tape-stop drops before Bar 16 & Bar 48
  - Darker Memphis vocal chain (-3.5 st, megaphone saturation, machine-gun pre-drop stutters,
    and a -6.5 st chopped-and-screwed outro) with 600 Hz–4.2 kHz dynamic vocal-pocket ducking
  - Real Vital (`vitalium.vst3`) dark reese/pad atmosphere + eerie breakdown bells
  - Aggressive 6-Stage Real Linux VST3 Master (-5.8 LUFS)
"""

import os
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import (
    _run_vst3,
    master_track_vst3,
    process_hall_fx_vst3,
)
from ai_song_remixer.synth import midi_hz, patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "phonk_samples")

SR = 44100
BPM = 148.0
BEAT = 60.0 / BPM           # 0.405405 s
BAR = BEAT * 4.0            # 1.621622 s
STEP = BEAT / 4.0           # 0.101351 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 103.78 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(8088)


def add_stereo(buf: np.ndarray, sig: np.ndarray, t_sec: float, gain: float = 1.0, pan: float = 0.0):
    i0 = int(round(t_sec * SR))
    if i0 >= len(buf) or len(sig) == 0:
        return
    if sig.ndim == 1:
        gL = np.cos((pan + 1.0) * np.pi / 4.0) * gain
        gR = np.sin((pan + 1.0) * np.pi / 4.0) * gain
        st = np.stack([sig * gL, sig * gR], axis=1)
    else:
        st = sig * gain
    i1 = min(len(buf), i0 + len(st))
    if i0 < 0:
        st = st[-i0:]
        i0 = 0
        i1 = min(len(buf), len(st))
    if i1 > i0:
        buf[i0:i1] += st[: i1 - i0]


def slice_speech(audio: np.ndarray, t0: float, t1: float, pitch_st: float = -3.5, target_db: float = -10.0) -> np.ndarray:
    """Slice speech cleanly on verified silence valleys with 50ms fade-out & dark Memphis pitch shift."""
    seg = audio[int(round(t0 * SR)) : int(round(t1 * SR))].copy()
    if seg.ndim == 2:
        seg = seg.mean(axis=1)
    bp = butter(2, [240.0, 5200.0], btype="bandpass", fs=SR, output="sos")
    seg = sosfiltfilt(bp, seg).astype(np.float32)

    if abs(pitch_st) > 0.01:
        ps = pb.Pedalboard([pb.PitchShift(semitones=pitch_st)])
        seg = ps(seg[np.newaxis, :], SR)[0].astype(np.float32)

    f_in = min(len(seg) // 6, int(0.016 * SR))
    f_out = min(len(seg) // 4, int(0.050 * SR))
    if f_in > 0:
        seg[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        seg[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.4
    return mb.norm_rms(seg, target_db)


def synth_heavy_808_cowbell(midi_note: float, dur: float = 0.28, vel: float = 1.0, bright: float = 1.0) -> np.ndarray:
    """
    Aggressive dual-detuned TR-808 cowbell for Heavy Drift Phonk:
    2 pairs of 800:540 square oscillators detuned ±6 cents, hard-overdriven & bite-boosted.
    """
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f1a = midi_hz(midi_note - 0.06)
    f1b = midi_hz(midi_note + 0.06)
    ratio = 800.0 / 540.0

    sq = (
        0.32 * np.sign(np.sin(2.0 * np.pi * f1a * t))
        + 0.26 * np.sign(np.sin(2.0 * np.pi * f1a * ratio * t))
        + 0.32 * np.sign(np.sin(2.0 * np.pi * f1b * t))
        + 0.26 * np.sign(np.sin(2.0 * np.pi * f1b * ratio * t))
    ).astype(np.float32)

    att = max(1, int(0.0018 * SR))
    env = 0.52 * np.exp(-t / 0.020) + 0.48 * np.exp(-t / (dur * 0.68))
    env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    tail = min(n // 5, int(0.022 * SR))
    if tail > 0:
        env[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)

    sig = sq * env
    lo_hz = max(340.0, f1a * 0.72)
    hi_hz = min(7400.0, f1a * (5.4 if bright >= 1.0 else 3.4))
    bp = butter(2, [lo_hz, hi_hz], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(bp, sig).astype(np.float32)
    # Heavy asymmetric phonk crunch
    sig = np.tanh(sig * 4.2 * vel + 0.08) - 0.07
    sig = np.clip(sig, -0.92, 0.92).astype(np.float32)
    return sig


def synth_heavy_phonk_kick(dur: float = 0.30) -> np.ndarray:
    """Bone-crushing hard-clipped Drift Phonk kick with aggressive 120 Hz chest punch."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 46.0 + 195.0 * np.exp(-t / 0.020)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.125)
    punch = np.sin(2.0 * np.pi * 120.0 * t) * np.exp(-t / 0.032) * 0.42
    click = np.sin(2.0 * np.pi * 2100.0 * t) * np.exp(-t / 0.0035) * 0.48
    k = np.tanh((body + punch + click) * 4.4).astype(np.float32)
    k = np.clip(k * 1.15, -0.98, 0.98).astype(np.float32)
    f_out = int(0.015 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return k


def synth_heavy_memphis_snare(dur: float = 0.24) -> np.ndarray:
    """Layered crunchy Memphis snare + metallic rimshot + blown-out clap."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (205.0 + 150.0 * np.exp(-t / 0.010)) * t) * np.exp(-t / 0.052)
    rim = np.sin(2.0 * np.pi * 1180.0 * t) * np.exp(-t / 0.012) * 0.42
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [850.0, 8600.0], btype="bandpass", fs=SR, output="sos")
    # Multi-tap clap transient + snappy snare tail
    clap_env = (
        0.55 * np.exp(-t / 0.010)
        + 0.45 * np.exp(-np.maximum(0.0, t - 0.011) / 0.014) * (t >= 0.011)
        + 0.50 * np.exp(-t / 0.095)
    )
    snap = sosfilt(bp, noise).astype(np.float32) * clap_env
    sig = np.tanh((0.60 * tone + rim + 1.15 * snap) * 2.8).astype(np.float32)
    return np.clip(sig, -0.95, 0.95).astype(np.float32)


def synth_blown_808_sub(midi_start: float, midi_end: float, dur: float, drive: float = 5.6) -> np.ndarray:
    """
    Blown-out Russian/Brazilian Drift Phonk 808:
    Pure sub sine + pitch punch + distorted mid-bass growl octave (110–780 Hz) glued together.
    """
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f0 = midi_hz(midi_start)
    f1 = midi_hz(midi_end)
    glide_n = max(1, int(n * 0.30))
    f_curve = np.full(n, f1, dtype=np.float32)
    if abs(midi_end - midi_start) > 0.05:
        f_curve[:glide_n] = np.geomspace(f0, f1, glide_n)
    else:
        f_curve[:] = f0
    # Aggressive initial pitch slam
    f_curve += f0 * 2.4 * np.exp(-t / 0.014)
    phase = 2.0 * np.pi * np.cumsum(f_curve) / SR

    # Pure deep sub foundation
    sub = np.sin(phase)
    # Aggressive distorted growl layer (+1 octave saw/square harmonics)
    growl_raw = sub + 0.38 * np.sin(2.0 * phase) + 0.22 * np.sign(np.sin(2.0 * phase))
    growl = np.tanh(growl_raw * drive + 0.18) - 0.15
    growl = np.clip(growl * 1.15, -0.95, 0.95)
    bp_g = butter(2, [105.0, 820.0], btype="bandpass", fs=SR, output="sos")
    growl = sosfilt(bp_g, growl).astype(np.float32)

    lp_s = butter(3, 130.0, btype="low", fs=SR, output="sos")
    clean_sub = sosfilt(lp_s, np.tanh(sub * 1.9)).astype(np.float32)

    out = clean_sub * 0.82 + growl * 0.68
    env = np.ones(n, dtype=np.float32)
    att = max(1, int(0.004 * SR))
    rel = min(n // 4, int(0.032 * SR))
    env[:att] = np.linspace(0.0, 1.0, att)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    env *= np.exp(-t * 0.42)
    return (out * env).astype(np.float32)


def synth_sub_drop_impact(dur: float = 1.4) -> np.ndarray:
    """Massive sub-bass pitch-dive impact for drop downbeats."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 95.0 * np.exp(-t / 0.32) + 28.0
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    sig = np.tanh(np.sin(phase) * 3.0) * np.exp(-t / 0.48)
    return sig.astype(np.float32)


def synth_riser_sweep(dur: float) -> np.ndarray:
    """Dark resonant noise riser leading into pre-drop silence."""
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [500.0, 5200.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(bp, noise).astype(np.float32) * (t ** 2.6)
    return np.tanh(sig * 2.2).astype(np.float32)


def make_cassette_noise(n_samples: int) -> np.ndarray:
    """Gritty Memphis cassette tape hiss + vinyl crackle."""
    w = rng.standard_normal((n_samples, 2)).astype(np.float32)
    bp = butter(2, [450.0, 5400.0], btype="bandpass", fs=SR, output="sos")
    hiss = sosfilt(bp, w, axis=0).astype(np.float32) * 0.017
    n_pops = int(n_samples / SR * 8)
    idx = rng.integers(0, n_samples - 4, size=n_pops)
    for ix in idx:
        amp = rng.uniform(0.025, 0.075) * rng.choice([-1.0, 1.0])
        ch = rng.integers(0, 2)
        hiss[ix : ix + 3, ch] += amp * np.array([1.0, -0.5, 0.2], dtype=np.float32)
    return hiss


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.76) -> np.ndarray:
    """Dynamically duck 600 Hz - 4.2 kHz on competing synths/cowbells whenever vocals speak."""
    bp = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    mid = sosfiltfilt(bp, bed, axis=0).astype(np.float32)
    rest = bed - mid

    win = int(0.032 * SR)
    sq = vocal_mono.astype(np.float32) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak = max(float(np.percentile(env, 98)), 1e-4)
    norm_env = np.clip(env / peak, 0.0, 1.0)
    duck = (1.0 - depth * norm_env)[:, np.newaxis]
    return (rest + mid * duck).astype(np.float32)


def main():
    t_start = time.time()
    print(f"=== Rendering EXECUTIVE DRIFT (OVERDRIVE) — 148 BPM, F# Minor ({N_BARS} bars) ===")

    raw_path = os.path.join(SAMP_DIR, "speech_raw.wav")
    raw_speech, sr_in = sf.read(raw_path, dtype="float32")
    assert sr_in == SR

    # 1. Slice verified clean archival phrases (darker -3.5 st Memphis pitch!)
    print("1/6 Slicing darker (-3.5 st) Memphis speech phrases...")
    s_challenges   = slice_speech(raw_speech, 3.32,   5.04,   pitch_st=-3.5, target_db=-10.0)
    s_job_done     = slice_speech(raw_speech, 7.88,   10.28,  pitch_st=-3.5, target_db=-10.0)
    s_all_changes  = slice_speech(raw_speech, 129.40, 131.32, pitch_st=-3.5, target_db=-10.0)
    s_right_here   = slice_speech(raw_speech, 132.02, 133.76, pitch_st=-3.5, target_db=-10.0)
    s_right_now    = slice_speech(raw_speech, 134.00, 135.38, pitch_st=-3.5, target_db=-9.4)
    s_this_moment  = slice_speech(raw_speech, 135.80, 138.22, pitch_st=-3.5, target_db=-10.0)
    s_belongs      = slice_speech(raw_speech, 138.22, 140.48, pitch_st=-3.5, target_db=-10.0)
    s_your_day     = slice_speech(raw_speech, 154.12, 155.56, pitch_st=-3.5, target_db=-9.8)
    # Chopped-and-screwed deep outro tag (-6.5 st!)
    s_thank_screw  = slice_speech(raw_speech, 32.68,  33.50,  pitch_st=-6.5, target_db=-10.4)

    # Machine-gun stutter chops
    s_now_chop = s_right_now[int(0.28 * SR) : int(0.52 * SR)].copy()
    f_c = int(0.010 * SR)
    s_now_chop[:f_c] *= np.linspace(0, 1, f_c)
    s_now_chop[-f_c:] *= np.linspace(1, 0, f_c)

    # 2. Arrange Vocals with machine-gun pre-drop stutters
    print("2/6 Arranging Memphis vocals + megaphone saturation & VST3 delay/plate...")
    vox_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # Intro (0-8)
    add_stereo(vox_dry, s_challenges, 1.0 * BAR, gain=1.08)
    add_stereo(vox_dry, s_job_done,   4.0 * BAR, gain=1.08)

    # Build 1 (8-16): accelerating machine-gun stutter -> dead silence -> DROP 1
    add_stereo(vox_dry, s_all_changes, 8.5 * BAR,  gain=1.10)
    add_stereo(vox_dry, s_right_here,  11.5 * BAR, gain=1.10)
    for k in range(6):
        add_stereo(vox_dry, s_now_chop, 13.75 * BAR + k * (BEAT * 0.25), gain=0.92 + 0.05 * k, pan=(-0.32 if k % 2 == 0 else 0.32))
    add_stereo(vox_dry, s_right_now,   14.70 * BAR, gain=1.24)

    # Drop 1 (16-32)
    add_stereo(vox_dry, s_your_day,    20.0 * BAR, gain=1.12)
    add_stereo(vox_dry, s_belongs,     24.0 * BAR, gain=1.08)
    add_stereo(vox_dry, s_job_done,    28.0 * BAR, gain=1.10)

    # Breakdown (32-40)
    add_stereo(vox_dry, s_this_moment, 33.0 * BAR, gain=1.10)
    add_stereo(vox_dry, s_belongs,     36.5 * BAR, gain=1.08)

    # Build 2 (40-48): rapid 1/16th machine-gun stutter -> dead silence -> FINAL DROP
    add_stereo(vox_dry, s_challenges,  40.5 * BAR, gain=1.08)
    add_stereo(vox_dry, s_all_changes, 43.5 * BAR, gain=1.10)
    for k in range(8):
        add_stereo(vox_dry, s_now_chop, 45.75 * BAR + k * (BEAT * 0.25), gain=0.88 + 0.045 * k, pan=(-0.35 if k % 2 == 0 else 0.35))
    add_stereo(vox_dry, s_right_now,   46.80 * BAR, gain=1.26)

    # Final Drop (48-60)
    add_stereo(vox_dry, s_your_day,    52.0 * BAR, gain=1.15)
    add_stereo(vox_dry, s_job_done,    56.0 * BAR, gain=1.14)

    # Chopped-and-screwed Outro (60-64)
    add_stereo(vox_dry, s_thank_screw, 61.2 * BAR, gain=1.12)

    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.PeakFilter(cutoff_frequency_hz=2650.0, gain_db=3.8, q=1.3),
        pb.Distortion(drive_db=10.0),
        pb.Compressor(threshold_db=-18.0, ratio=4.5, attack_ms=3.0, release_ms=55.0),
    ])(vox_dry.T, SR).T.astype(np.float32)

    vox_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_eq,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.30, "dry_wet": 0.24},
    )
    vox_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        vox_wet,
        SR,
        {"dry_level": 80.0, "early_level": 15.0, "late_level": 26.0, "decay_s": 1.5, "low_cut_hz": 190.0, "high_cut_hz": 5200.0},
    )
    vox_bus = mb.norm_rms(np.nan_to_num(vox_wet), -9.8)

    # 3. Screaming Overdriven Chromatic TR-808 Cowbell Lead + Triplet Stutters
    print("3/6 Synthesizing heavy dual-detuned 808 cowbell lead + power-chord overdrive...")
    cowbell_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    riff_4bar = [
        [(0, 66, 2.0, 1.0), (2, 69, 2.0, 0.94), (4, 73, 2.0, 1.0), (6, 71, 1.0, 0.88), (7, 69, 1.5, 0.92),
         (8, 66, 2.5, 1.0), (11, 69, 1.5, 0.90), (12, 68, 2.0, 0.95), (14, 66, 2.0, 0.90)],
        [(0, 74, 2.0, 1.0), (2, 73, 2.0, 0.96), (4, 69, 2.0, 0.94), (6, 66, 1.0, 0.88), (7, 69, 1.5, 0.92),
         (8, 71, 2.0, 0.98), (10, 69, 1.0, 0.90), (11, 68, 1.5, 0.88), (12, 66, 3.5, 0.98)],
        [(0, 66, 2.0, 1.0), (2, 69, 1.0, 0.94), (3, 73, 1.5, 1.0), (4, 74, 2.0, 1.0), (6, 73, 1.0, 0.92),
         (7, 69, 1.5, 0.92), (8, 71, 2.0, 0.98), (10, 69, 1.0, 0.90), (11, 66, 1.5, 0.92), (12, 68, 2.0, 0.95), (14, 71, 2.0, 0.98)],
        [(0, 73, 2.0, 1.0), (2, 71, 1.0, 0.92), (3, 69, 1.5, 0.92), (4, 68, 2.0, 1.0), (6, 66, 1.0, 0.90),
         (7, 65, 1.5, 0.94), (8, 66, 2.5, 1.0), (11, 73, 1.0, 0.96), (12, 73, 1.0, 0.96), (13, 71, 1.0, 0.94), (14, 68, 2.0, 0.96)],
    ]

    for bar in range(N_BARS):
        is_intro_tease = 4 <= bar < 8
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop1 = 16 <= bar < 32
        is_drop2 = 48 <= bar < 60
        if not (is_intro_tease or is_build or is_drop1 or is_drop2):
            continue

        pattern = riff_4bar[bar % 4]
        for st, midi, d_st, vel in pattern:
            t_note = bar * BAR + st * STEP
            dur = max(0.14, d_st * STEP * 1.18)
            if is_intro_tease:
                sig = synth_heavy_808_cowbell(midi, dur=dur, vel=vel * 0.65, bright=0.6)
                add_stereo(cowbell_bus, sig, t_note, gain=0.46, pan=0.10 * np.sin(bar))
            elif is_build:
                prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 40) / 7.0)
                sig = synth_heavy_808_cowbell(midi, dur=dur, vel=vel * (0.68 + 0.35 * prog), bright=0.72 + 0.28 * prog)
                add_stereo(cowbell_bus, sig, t_note, gain=0.58 + 0.38 * prog)
            else:
                sig = synth_heavy_808_cowbell(midi, dur=dur, vel=vel, bright=1.0)
                add_stereo(cowbell_bus, sig, t_note, gain=1.02)
                # Drop 1 & Drop 2: aggressive -1 octave sub-cowbell grit on downbeats
                if st in (0, 4, 8):
                    sig_lo = synth_heavy_808_cowbell(midi - 12, dur=dur * 0.9, vel=vel * 0.65, bright=0.8)
                    add_stereo(cowbell_bus, sig_lo, t_note, gain=0.32)
                # Final Drop: wide +1 octave AND +7 fifth power-chord cowbell overdrive!
                if is_drop2:
                    sig_hi = synth_heavy_808_cowbell(midi + 12, dur=dur * 0.85, vel=vel * 0.82, bright=1.0)
                    add_stereo(cowbell_bus, sig_hi, t_note, gain=0.44, pan=-0.40 if (st % 4 == 0) else 0.40)
                    if st in (0, 4, 8, 12):
                        sig_5th = synth_heavy_808_cowbell(midi + 7, dur=dur * 0.8, vel=vel * 0.65, bright=1.0)
                        add_stereo(cowbell_bus, sig_5th, t_note, gain=0.28, pan=0.40 if (st % 4 == 0) else -0.40)

    cb_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=350.0),
        pb.PeakFilter(cutoff_frequency_hz=1450.0, gain_db=2.8, q=1.1),
        pb.Distortion(drive_db=6.5),
        pb.Chorus(rate_hz=1.3, depth=0.25, mix=0.26),
    ])(cowbell_bus.T, SR).T.astype(np.float32)
    cowbell_bus = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        cb_fx,
        SR,
        {"dry_level": 88.0, "early_level": 12.0, "late_level": 15.0, "decay_s": 0.85, "low_cut_hz": 200.0, "high_cut_hz": 7000.0},
    )
    cowbell_bus = mb.norm_rms(np.nan_to_num(cowbell_bus), -11.8)

    # 4. Blown-Out Gliding 808 Sub + Growl & Crushing Memphis Drums
    print("4/6 Synthesizing blown-out 808 sub/growl, heavy kick/snare, and 1/32nd hat rolls...")
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_hit = synth_heavy_phonk_kick()
    snare_hit = synth_heavy_memphis_snare()
    sub_impact = synth_sub_drop_impact()

    # Sub-drop impacts right on Drop 1 (Bar 16) and Final Drop (Bar 48)
    add_stereo(fx_bus, sub_impact, 16.0 * BAR, gain=0.95)
    add_stereo(fx_bus, sub_impact, 48.0 * BAR, gain=1.05)
    # Dark risers into both pre-drop silences
    add_stereo(fx_bus, synth_riser_sweep(3.5 * BAR), 12.0 * BAR, gain=0.52)
    add_stereo(fx_bus, synth_riser_sweep(3.5 * BAR), 44.0 * BAR, gain=0.58)

    bass_roots = [30, 26, 30, 25]  # F#1 -> D1 -> F#1 -> C#1

    for bar in range(N_BARS):
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop = (16 <= bar < 32) or (48 <= bar < 60)
        is_drop2 = 48 <= bar < 60

        if is_drop:
            k_steps = [0, 6, 10] if (bar % 2 == 0) else [0, 3, 6, 10, 14]
            for ks in k_steps:
                tk = bar * BAR + ks * STEP
                add_stereo(drums_bus, kick_hit, tk, gain=1.18)
                kick_env_hits.append(tk)

            # Half-time Beat-3 Memphis Snare/Clap
            add_stereo(drums_bus, snare_hit, bar * BAR + 8 * STEP, gain=1.12)
            if bar % 4 == 3:
                add_stereo(drums_bus, snare_hit, bar * BAR + 13 * STEP, gain=0.72)
                add_stereo(drums_bus, snare_hit, bar * BAR + 15 * STEP, gain=0.82)

            # Blown-Out Gliding 808 Sub + Growl
            r = bass_roots[bar % 4]
            drv = 5.4 if not is_drop2 else 6.8
            add_stereo(bass_bus, synth_blown_808_sub(r, r, dur=5.8 * STEP, drive=drv), bar * BAR + 0 * STEP, gain=1.05)
            add_stereo(bass_bus, synth_blown_808_sub(r, r, dur=3.8 * STEP, drive=drv * 0.95), bar * BAR + 6 * STEP, gain=0.98)
            # Aggressive octave/fifth slide at end of bar
            slide_to = r + 12 if (bar % 2 == 1) else r + 7
            add_stereo(bass_bus, synth_blown_808_sub(r, slide_to, dur=5.6 * STEP, drive=drv * 1.05), bar * BAR + 10 * STEP, gain=1.02)

            # Aggressive Memphis Trap Hi-Hats + 1/32nd triplet rolls
            for st in range(16):
                t_hat = bar * BAR + st * STEP
                if st % 2 == 0:
                    h = patch_metallic_909_hat(dur=0.046, open_hat=False)
                    add_stereo(drums_bus, h, t_hat, gain=0.44 if st % 4 == 0 else 0.30, pan=0.16)
                if (bar % 2 == 1) and st in (10, 11, 12, 13, 14, 15):
                    n_sub = 3 if (is_drop2 and st >= 13) else 2
                    for sub_i in range(n_sub):
                        h_roll = patch_metallic_909_hat(dur=0.028, open_hat=False)
                        add_stereo(
                            drums_bus, h_roll, t_hat + sub_i * (STEP / n_sub),
                            gain=0.28 + 0.03 * (st - 10),
                            pan=-0.24 if (sub_i % 2 == 0) else 0.24,
                        )
                if st == 6:
                    oh = patch_metallic_909_hat(dur=0.15, open_hat=True)
                    add_stereo(drums_bus, oh, t_hat, gain=0.26, pan=-0.24)

        elif is_build:
            prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 40) / 7.0)
            div = 4 if prog < 0.42 else (8 if prog < 0.72 else 16)
            for k in range(div):
                t_sn = bar * BAR + k * (BAR / div)
                add_stereo(drums_bus, snare_hit, t_sn, gain=0.32 + 0.65 * prog)
            for st in range(0, 16, 2):
                h = patch_metallic_909_hat(dur=0.044, open_hat=False)
                add_stereo(drums_bus, h, bar * BAR + st * STEP, gain=0.24 + 0.20 * prog, pan=0.16)

    bass_bus = mb.norm_rms(np.nan_to_num(bass_bus), -9.6)
    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus), -9.4)
    fx_bus = mb.norm_rms(np.nan_to_num(fx_bus), -15.5)

    # 5. Real Vital (vitalium.vst3) Dark Pad & Eerie Breakdown Bells
    print("5/6 Rendering Real Vital (vitalium.vst3) dark atmosphere...")
    pad_notes = []
    bell_notes = []
    chords = [
        [54, 57, 61],   # F#m
        [50, 54, 57],   # D
        [47, 50, 54],   # Bm
        [49, 53, 56],   # C#
    ]
    for bar in range(N_BARS):
        if bar in (15, 47):
            continue
        for n_midi in chords[bar % 4]:
            pad_notes.append((bar * BAR, BAR * 0.96, n_midi, 86))
        if (0 <= bar < 8) or (32 <= bar < 40) or (60 <= bar < 64):
            bell_seq = [78, 81, 85, 80] if (bar % 2 == 0) else [86, 85, 81, 78]
            for bi, bm in enumerate(bell_seq):
                bell_notes.append((bar * BAR + bi * BEAT, BEAT * 0.9, bm, 76))

    vital_pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    lp_pad = butter(3, 1200.0, btype="low", fs=SR, output="sos")
    vital_pad = sosfiltfilt(lp_pad, vital_pad_raw, axis=0).astype(np.float32)
    vital_pad = process_hall_fx_vst3(vital_pad, SR, wet_pct=36.0)
    vital_pad = mb.norm_rms(np.nan_to_num(vital_pad), -19.2)

    vital_bells_raw = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, sr=SR)
    vital_bells = process_hall_fx_vst3(vital_bells_raw, SR, wet_pct=42.0)
    vital_bells = mb.norm_rms(np.nan_to_num(vital_bells), -20.0)

    # 6. Heavy Sidechain Pump, Dynamic Vocal-Pocket Ducking, & Aggressive -5.8 LUFS Master
    print("6/6 Mixing with deep sidechain pump, vocal-pocket ducking, & -5.8 LUFS VST3 Master...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.155 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.2, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    # Heavy pumping on 808/pads/cowbell, light on vocals
    bass_sc = bass_bus * (0.16 + 0.84 * sc_env)[:, np.newaxis]
    pad_sc = vital_pad * (0.35 + 0.65 * sc_env)[:, np.newaxis]
    cowbell_sc = cowbell_bus * (0.55 + 0.45 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.88 + 0.12 * sc_env)[:, np.newaxis]

    vox_mono = vox_sc.mean(axis=1)
    melodic_bed = cowbell_sc + pad_sc + vital_bells
    melodic_ducked = apply_vocal_pocket_duck(melodic_bed, vox_mono, depth=0.76)

    cassette = make_cassette_noise(TOTAL_LEN)
    for b_cut in (15, 47):
        c0 = int((b_cut * BAR + 3.4 * BEAT) * SR)
        c1 = int(((b_cut + 1) * BAR) * SR)
        cassette[c0:c1] *= 0.0

    mix = drums_bus * 1.12 + bass_sc * 1.14 + melodic_ducked + fx_bus + vox_sc * 1.18 + cassette

    # Soft bus clipper before mastering for authentic heavy Drift Phonk glue
    mix = np.tanh(mix * 1.25).astype(np.float32)

    f_end = int(2.0 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-5.8,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "executive_drift_phonk_heavy_148bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "executive_drift_phonk_heavy_148bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
