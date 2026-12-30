"""
"X MINUS RAVE" — 185 BPM, E Minor / G Major (LapFox Trax / Renard Style)
========================================================================
High-energy 185 BPM Raggacore / Breakcore / Happy Hardcore / Mashcore track built
around non-song archival 1955 sci-fi radio speech from archive.org
(`OTRR_X_Minus_One_Singles` — `XMinusOne55-05-08003MarsIsHeaven.mp3`):
  - Beat-locked 1955 sci-fi countdown ("X minus 5-4-3-2-1 ... FIRE!") into both drops
  - Both original vintage radio announcer & pitched-up (+5/+7 st) Renard-style vocal stutters
  - Chopped Amen-style breakcore drums with pitch-swept 1/32nd & 1/64th snare rushes
  - 4-on-the-floor distorted Happy Hardcore / Gabber kicks + offbeat UK Hardcore donk bass
  - 4× Real Vital (`vitalium.vst3`) patches (`vital_pc_supersaw`, `vital_rave_screech`,
    `vital_bubblegum_donk`, `vital_sparkle_bells`) + FluidSynth M1-style Bright Rave Piano
  - Dynamic 600 Hz–4.2 kHz vocal-pocket ducking + 6-Stage Real Linux VST3 Master (-6.5 LUFS)

Structure (80 bars @ 185 BPM = 103.78s / 1:44):
  0-8 Rave Piano Intro -> 8-16 Countdown Build 1 -> 16-32 Drop 1 (Hardcore + Breakcore) ->
  32-40 Breakcore Madness -> 40-48 Euphoric Breakdown -> 48-56 Build 2 ->
  56-72 Final Maximalist LapFox Drop -> 72-80 Glitch-Out Outro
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

from ai_song_remixer.external_synths import render_fluidsynth_events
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
SAMP_DIR = os.path.join(ART_DIR, "scratch", "lapfox_samples")

SR = 44100
BPM = 185.0
BEAT = 60.0 / BPM           # 0.324324 s
BAR = BEAT * 4.0            # 1.297297 s
STEP = BEAT / 4.0           # 0.081081 s (1/16th note)
N_BARS = 80
TOTAL_DUR = N_BARS * BAR    # 103.78 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1955)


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


def slice_radio_speech(audio: np.ndarray, t0: float, t1: float, pitch_st: float = 0.0, target_db: float = -10.0) -> np.ndarray:
    """Slice 1955 radio speech on verified silence valleys with clean fade-outs & optional Renard pitch-up."""
    seg = audio[int(round(t0 * SR)) : int(round(t1 * SR))].copy()
    if seg.ndim == 2:
        seg = seg.mean(axis=1)
    bp = butter(2, [280.0, 5600.0], btype="bandpass", fs=SR, output="sos")
    seg = sosfiltfilt(bp, seg).astype(np.float32)

    if abs(pitch_st) > 0.01:
        ps = pb.Pedalboard([pb.PitchShift(semitones=pitch_st)])
        seg = ps(seg[np.newaxis, :], SR)[0].astype(np.float32)

    f_in = min(len(seg) // 6, int(0.012 * SR))
    f_out = min(len(seg) // 4, int(0.040 * SR))
    if f_in > 0:
        seg[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        seg[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.4
    return mb.norm_rms(seg, target_db)


def synth_rave_kick(dur: float = 0.24, gabber: float = 1.0) -> np.ndarray:
    """Punchy 185 BPM Happy Hardcore / Gabber distorted 4x4 kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 54.0 + 230.0 * np.exp(-t / 0.016)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.095)
    click = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.003) * 0.45
    k = np.tanh((body + click) * (2.6 + 1.8 * gabber)).astype(np.float32)
    k = np.clip(k, -0.96, 0.96)
    f_out = int(0.012 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return k


def synth_amen_kick(dur: float = 0.14) -> np.ndarray:
    """Tight, dusty vintage funk breakbeat kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 68.0 + 140.0 * np.exp(-t / 0.014)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    k = np.tanh(np.sin(phase) * np.exp(-t / 0.055) * 2.2).astype(np.float32)
    return k


def synth_amen_snare(pitch_mul: float = 1.0, dur: float = 0.15, ghost: bool = False) -> np.ndarray:
    """High-tuned, crunchy, metallic Amen-style breakcore snare (pitchable for snare rushes!)."""
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f0 = 265.0 * pitch_mul
    tone = np.sin(2.0 * np.pi * (f0 + 140.0 * pitch_mul * np.exp(-t / 0.009)) * t) * np.exp(-t / 0.036)
    ring = np.sin(2.0 * np.pi * 540.0 * pitch_mul * t) * np.exp(-t / 0.055) * 0.35
    noise = rng.standard_normal(n).astype(np.float32)
    lo = min(1400.0 * pitch_mul, 6000.0)
    hi = min(9800.0 * pitch_mul, 16500.0)
    if lo >= hi - 200:
        lo, hi = 1200.0, 9500.0
    bp = butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / (0.045 if ghost else 0.072))
    sig = np.tanh((0.55 * tone + ring + 1.05 * snap) * (1.8 if ghost else 2.7)).astype(np.float32)
    f_out = min(n // 4, int(0.010 * SR))
    sig[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return sig


def synth_amen_ride(dur: float = 0.095) -> np.ndarray:
    """Bright crunchy jungle ride/shaker slice."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    hp = butter(2, 4800.0, btype="high", fs=SR, output="sos")
    cym = sosfilt(hp, noise).astype(np.float32) * np.exp(-t / 0.038)
    metal = np.sin(2.0 * np.pi * 6200.0 * t) * np.sin(2.0 * np.pi * 930.0 * t) * np.exp(-t / 0.025) * 0.35
    return np.tanh((cym + metal) * 1.9).astype(np.float32)


def add_amen_bar(buf: np.ndarray, bar_t: float, intense: bool = False, madness: bool = False, gain: float = 1.0):
    """
    Program a classic 185 BPM Breakcore / Jungle Amen bar with:
    - Syncopated 2-step kick/snare/ghost groove
    - Pitch-swept 1/32nd & 1/64th Renard snare rushes on intense/madness bars
    """
    ak = synth_amen_kick()
    sn = synth_amen_snare(1.0)
    gsn = synth_amen_snare(1.08, dur=0.09, ghost=True)
    rd = synth_amen_ride()

    # Classic Amen 16-step skeleton
    for st in range(16):
        t = bar_t + st * STEP
        # Shuffled ride/hat on every 8th
        if st % 2 == 0:
            add_stereo(buf, rd, t, gain=0.28 * gain, pan=0.14 if (st % 4 == 0) else -0.14)
        if st in (0, 2, 10):
            add_stereo(buf, ak, t, gain=0.78 * gain)
        if st in (4, 12):
            add_stereo(buf, sn, t, gain=0.95 * gain)
        if st in (7, 9, 15):
            add_stereo(buf, gsn, t, gain=0.52 * gain, pan=-0.12 if st == 7 else 0.12)

    # Intense bar-end breakcore snare rush (steps 12..16)
    if intense and not madness:
        n_hits = 8
        for k in range(n_hits):
            pm = 0.90 + 0.55 * (k / max(1, n_hits - 1))
            s_hit = synth_amen_snare(pitch_mul=pm, dur=0.065)
            add_stereo(buf, s_hit, bar_t + 12 * STEP + k * (STEP * 0.5), gain=(0.68 + 0.35 * (k / n_hits)) * gain, pan=-0.35 + 0.7 * (k / n_hits))

    # Full Renard / Breakcore Madness: chopped 1/32nd & 1/64th pitch-bent drill rolls!
    if madness:
        # Beat 2-3 drill roll (pitch down)
        for k in range(8):
            pm = 1.45 - 0.65 * (k / 7.0)
            s_hit = synth_amen_snare(pitch_mul=pm, dur=0.055)
            add_stereo(buf, s_hit, bar_t + 4 * STEP + k * (STEP * 0.5), gain=0.85 * gain, pan=(-0.38 if k % 2 == 0 else 0.38))
        # Beat 4 ultra-fast 1/64th buzz roll (pitch up!)
        for k in range(12):
            pm = 0.85 + 0.95 * (k / 11.0)
            s_hit = synth_amen_snare(pitch_mul=pm, dur=0.040)
            add_stereo(buf, s_hit, bar_t + 12 * STEP + k * (STEP / 3.0), gain=(0.75 + 0.30 * (k / 11.0)) * gain, pan=np.sin(k) * 0.45)


def synth_sub_stab(midi_note: float, dur: float = 0.35) -> np.ndarray:
    """Punchy jungle/raggacore 808 sub bass stab."""
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f = midi_hz(midi_note)
    sig = np.tanh(np.sin(2.0 * np.pi * f * t) * 2.1) * np.exp(-t / (dur * 0.75))
    f_in = min(n // 8, int(0.004 * SR))
    sig[:f_in] *= np.linspace(0, 1, f_in)
    return sig.astype(np.float32)


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.72) -> np.ndarray:
    """Dynamically duck 600 Hz - 4.2 kHz on competing rave synths whenever vocals speak."""
    bp = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    mid = sosfiltfilt(bp, bed, axis=0).astype(np.float32)
    rest = bed - mid
    win = int(0.028 * SR)
    sq = vocal_mono.astype(np.float32) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak = max(float(np.percentile(env, 98)), 1e-4)
    norm_env = np.clip(env / peak, 0.0, 1.0)
    duck = (1.0 - depth * norm_env)[:, np.newaxis]
    return (rest + mid * duck).astype(np.float32)


def main():
    t_start = time.time()
    print(f"=== Rendering X MINUS RAVE (LapFox / Renard Style, 185 BPM, E Minor, {N_BARS} bars) ===")

    raw_path = os.path.join(SAMP_DIR, "xminusone.wav")
    raw_audio, sr_in = sf.read(raw_path, dtype="float32")
    assert sr_in == SR

    # 1. Slice verified 1955 X Minus One phrases (both normal radio & Renard +5/+7 st pitched!)
    print("1/7 Slicing verified 1955 X Minus One sci-fi announcer phrases...")
    s_countdown   = slice_radio_speech(raw_audio, 4.60,  6.65,  pitch_st=0.0, target_db=-10.0)
    s_xm5         = slice_radio_speech(raw_audio, 6.80,  8.25,  pitch_st=0.0, target_db=-9.8)
    s_m4          = slice_radio_speech(raw_audio, 8.60,  9.60,  pitch_st=0.0, target_db=-9.8)
    s_m3          = slice_radio_speech(raw_audio, 9.60,  10.55, pitch_st=0.0, target_db=-9.8)
    s_m2          = slice_radio_speech(raw_audio, 10.60, 11.80, pitch_st=0.0, target_db=-9.8)
    s_xm1         = slice_radio_speech(raw_audio, 11.85, 13.45, pitch_st=0.0, target_db=-9.5)
    s_fire        = slice_radio_speech(raw_audio, 14.12, 15.10, pitch_st=0.0, target_db=-9.0)
    s_dimensions  = slice_radio_speech(raw_audio, 25.55, 28.20, pitch_st=0.0, target_db=-10.2)
    s_future      = slice_radio_speech(raw_audio, 28.25, 31.00, pitch_st=0.0, target_db=-10.2)
    s_maybe       = slice_radio_speech(raw_audio, 35.30, 37.35, pitch_st=0.0, target_db=-10.0)
    s_mars        = slice_radio_speech(raw_audio, 57.45, 59.65, pitch_st=0.0, target_db=-10.0)

    # Classic Renard / LapFox pitched-up (+5 st & +7 st) squeaky Mashcore vocal chops!
    s_maybe_hi    = slice_radio_speech(raw_audio, 35.30, 37.35, pitch_st=+5.0, target_db=-10.2)
    s_fire_hi     = slice_radio_speech(raw_audio, 14.12, 14.85, pitch_st=+7.0, target_db=-9.8)
    s_dim_hi      = slice_radio_speech(raw_audio, 25.55, 28.20, pitch_st=+5.0, target_db=-10.2)
    s_mars_hi     = slice_radio_speech(raw_audio, 57.45, 59.65, pitch_st=+5.0, target_db=-10.2)

    # Short stutter syllables ("FIRE!" & "X!")
    s_fire_chop = s_fire[: int(0.22 * SR)].copy()
    s_fire_chop[-int(0.015 * SR):] *= np.linspace(1, 0, int(0.015 * SR))
    s_x_chop = s_xm1[: int(0.20 * SR)].copy()
    s_x_chop[-int(0.015 * SR):] *= np.linspace(1, 0, int(0.015 * SR))

    # 2. Arrange Vocals across 80 bars
    print("2/7 Arranging beat-locked countdown & Renard pitched vocal stutters...")
    vox_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # Intro (0-8)
    add_stereo(vox_dry, s_dimensions, 1.0 * BAR, gain=1.08)
    add_stereo(vox_dry, s_maybe,      5.0 * BAR, gain=1.08)

    # Build 1 (8-16): EXACT beat-locked X Minus 5-4-3-2-1 FIRE!
    add_stereo(vox_dry, s_countdown, 8.0 * BAR,  gain=1.10)
    add_stereo(vox_dry, s_xm5,       10.0 * BAR, gain=1.12)
    add_stereo(vox_dry, s_m4,        11.5 * BAR, gain=1.12)
    add_stereo(vox_dry, s_m3,        12.5 * BAR, gain=1.14)
    add_stereo(vox_dry, s_m2,        13.5 * BAR, gain=1.16)
    add_stereo(vox_dry, s_xm1,       14.25 * BAR, gain=1.18)
    add_stereo(vox_dry, s_fire,      15.5 * BAR, gain=1.28)

    # Drop 1 (16-32): squeaky Renard Mashcore call-and-response!
    add_stereo(vox_dry, s_maybe_hi,  20.0 * BAR, gain=1.06, pan=0.0)
    for k in range(4):
        add_stereo(vox_dry, s_fire_chop, 23.0 * BAR + k * (BEAT * 0.5), gain=0.95, pan=(-0.35 if k % 2 == 0 else 0.35))
    add_stereo(vox_dry, s_dim_hi,    26.0 * BAR, gain=1.06)
    add_stereo(vox_dry, s_fire_hi,   31.5 * BAR, gain=1.15)

    # Breakcore Madness (32-40): frantic chopped vocal mayhem!
    for k in range(6):
        add_stereo(vox_dry, s_x_chop, 32.0 * BAR + k * (BEAT * 0.5), gain=0.96, pan=(-0.4 if k % 2 == 0 else 0.4))
    add_stereo(vox_dry, s_mars,      34.5 * BAR, gain=1.12)
    for k in range(4):
        add_stereo(vox_dry, s_fire_chop, 38.0 * BAR + k * (BEAT * 0.5), gain=1.02, pan=(-0.35 if k % 2 == 0 else 0.35))
    add_stereo(vox_dry, s_fire_hi,   39.5 * BAR, gain=1.15)

    # Euphoric Rave Piano Breakdown (40-48)
    add_stereo(vox_dry, s_future,    41.0 * BAR, gain=1.10)
    add_stereo(vox_dry, s_maybe,     44.5 * BAR, gain=1.12)

    # Build 2 (48-56): Manic double-time countdown + X-X-X stutter -> FIRE!
    add_stereo(vox_dry, s_xm5,       49.0 * BAR, gain=1.12)
    add_stereo(vox_dry, s_m4,        50.5 * BAR, gain=1.14)
    add_stereo(vox_dry, s_m3,        51.5 * BAR, gain=1.16)
    add_stereo(vox_dry, s_m2,        52.5 * BAR, gain=1.18)
    for k in range(6):
        add_stereo(vox_dry, s_x_chop, 53.5 * BAR + k * (BEAT * 0.25), gain=0.95 + 0.04 * k, pan=(-0.38 if k % 2 == 0 else 0.38))
    add_stereo(vox_dry, s_xm1,       54.5 * BAR, gain=1.20)
    add_stereo(vox_dry, s_fire,      55.5 * BAR, gain=1.30)

    # Final Maximalist LapFox Drop (56-72)
    add_stereo(vox_dry, s_maybe_hi,  60.0 * BAR, gain=1.10)
    add_stereo(vox_dry, s_mars_hi,   64.0 * BAR, gain=1.10)
    for k in range(4):
        add_stereo(vox_dry, s_fire_chop, 67.0 * BAR + k * (BEAT * 0.5), gain=1.02, pan=(-0.4 if k % 2 == 0 else 0.4))
    add_stereo(vox_dry, s_dim_hi,    68.5 * BAR, gain=1.10)

    # Glitch-Out Outro (72-80)
    add_stereo(vox_dry, s_mars,      76.0 * BAR, gain=1.12)

    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.PeakFilter(cutoff_frequency_hz=3100.0, gain_db=3.4, q=1.2),
        pb.Distortion(drive_db=5.5),
        pb.Compressor(threshold_db=-16.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])(vox_dry.T, SR).T.astype(np.float32)

    vox_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_eq,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.30, "dry_wet": 0.22},
    )
    vox_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        vox_wet,
        SR,
        {"dry_level": 84.0, "early_level": 12.0, "late_level": 20.0, "decay_s": 1.25, "low_cut_hz": 200.0, "high_cut_hz": 6800.0},
    )
    vox_bus = mb.norm_rms(np.nan_to_num(vox_wet), -9.8)

    # 3. Drums: 4x4 Happy Hardcore/Gabber Kicks + Chopped Breakcore Amen Breaks!
    print("3/7 Generating 185 BPM Happy Hardcore 4x4 kicks & chopped Amen breakcore drums...")
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    rave_kick_1 = synth_rave_kick(gabber=0.8)
    rave_kick_2 = synth_rave_kick(gabber=1.4)
    kick_env_hits = []

    for bar in range(N_BARS):
        bt = bar * BAR
        is_intro_break = 4 <= bar < 8
        is_build = (8 <= bar < 15) or (48 <= bar < 55)
        is_drop1 = 16 <= bar < 32
        is_madness = 32 <= bar < 40
        is_drop2 = 56 <= bar < 72
        is_outro_shred = 72 <= bar < 75

        if is_intro_break:
            add_amen_bar(drums_bus, bt, intense=(bar == 7), madness=False, gain=0.72)

        elif is_build:
            prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 48) / 7.0)
            # Accelerating Amen snare roll!
            div = 4 if prog < 0.42 else (8 if prog < 0.75 else 16)
            for k in range(div):
                pm = 0.90 + 0.55 * prog + 0.25 * (k / max(1, div))
                sn = synth_amen_snare(pitch_mul=pm, dur=0.07)
                add_stereo(drums_bus, sn, bt + k * (BAR / div), gain=0.40 + 0.60 * prog)
            # Rising 4x4 kick pulse
            if prog > 0.3:
                for b in range(4):
                    add_stereo(drums_bus, rave_kick_1, bt + b * BEAT, gain=0.50 + 0.45 * prog)

        elif is_drop1 or is_drop2:
            # Pounding 4-on-the-floor Happy Hardcore / Gabber kick!
            kh = rave_kick_2 if is_drop2 else rave_kick_1
            for b in range(4):
                tk = bt + b * BEAT
                add_stereo(drums_bus, kh, tk, gain=1.12 if is_drop2 else 1.04)
                kick_env_hits.append(tk)
            # Offbeat crisp 909 open hi-hat (classic UK Hardcore energy!)
            for b in range(4):
                oh = patch_metallic_909_hat(dur=0.11, open_hat=True)
                add_stereo(drums_bus, oh, bt + (b + 0.5) * BEAT, gain=0.34, pan=0.18 if b % 2 == 0 else -0.18)
            # Colliding Chopped Amen Breakbeat on top!
            add_amen_bar(drums_bus, bt, intense=(bar % 4 == 3), madness=(is_drop2 and bar % 8 == 7), gain=0.92)

        elif is_madness:
            # Pure frantic Breakcore / Raggacore Amen madness!
            add_amen_bar(drums_bus, bt, intense=True, madness=(bar % 2 == 1), gain=1.12)
            # Occasional surprise gabber kick double-stomp
            if bar % 2 == 0:
                add_stereo(drums_bus, rave_kick_2, bt, gain=1.0)
                add_stereo(drums_bus, rave_kick_2, bt + 1.5 * BEAT, gain=0.95)
                kick_env_hits.extend([bt, bt + 1.5 * BEAT])

        elif is_outro_shred:
            add_amen_bar(drums_bus, bt, intense=True, madness=(bar == 74), gain=0.95)

    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus), -9.6)

    # 4. Euphoric UK Hardcore / LapFox Chord Progression (Em -> C -> G -> D)
    # Real Vital (vitalium.vst3) Supersaw Chords + Screaming Rave Lead + Offbeat Donk Bass + Bells
    print("4/7 Rendering 4x Real Vital (vitalium.vst3) rave patches...")
    chords_4bar = [
        [52, 55, 59, 64],  # Em
        [48, 52, 55, 60],  # C
        [55, 59, 62, 67],  # G
        [50, 54, 57, 62],  # D
    ]
    bass_roots = [40, 36, 43, 38]  # E2, C2, G2, D2

    # Catchy, joyful 16th-note Happy Hardcore / Makina lead melody in E Minor / G Major!
    # (step, midi, dur_steps)
    lead_4bar = [
        # Bar 0 (Em): E5 - G5 - B5 - A5 - G5 - F#5 - E5 - D5
        [(0, 76, 2), (2, 79, 2), (4, 83, 2), (6, 81, 2), (8, 79, 2), (10, 78, 2), (12, 76, 2), (14, 79, 2)],
        # Bar 1 (C): C6 - B5 - G5 - E5 - G5 - A5 - B5 - G5
        [(0, 84, 2), (2, 83, 2), (4, 79, 2), (6, 76, 2), (8, 79, 2), (10, 81, 2), (12, 83, 2), (14, 79, 2)],
        # Bar 2 (G): B5 - D6 - B5 - A5 - G5 - A5 - B5 - D6
        [(0, 83, 2), (2, 86, 2), (4, 83, 2), (6, 81, 2), (8, 79, 2), (10, 81, 2), (12, 83, 2), (14, 86, 2)],
        # Bar 3 (D): A5 - F#5 - D5 - F#5 - A5 - B5 - A5 - F#5
        [(0, 81, 2), (2, 78, 2), (4, 74, 2), (6, 78, 2), (8, 81, 2), (10, 83, 2), (12, 81, 2), (14, 78, 2)],
    ]

    supersaw_notes = []
    lead_notes = []
    donk_notes = []
    bell_notes = []
    piano_events = []  # (t_sec, dur, midi, vel) for FluidSynth Bright Rave Piano

    for bar in range(N_BARS):
        bt = bar * BAR
        ch = chords_4bar[bar % 4]
        root = bass_roots[bar % 4]

        is_intro = 0 <= bar < 8
        is_build = (8 <= bar < 15) or (48 <= bar < 55)
        is_drop1 = 16 <= bar < 32
        is_madness = 32 <= bar < 40
        is_break = 40 <= bar < 48
        is_drop2 = 56 <= bar < 72
        is_outro = 75 <= bar < 80

        # M1-style Bright Rave Piano stabs (Intro, Breakdown, Final Drop!)
        if is_intro or is_break or is_drop2:
            stab_steps = [0, 3, 6, 8, 11, 14] if (is_drop2 or is_intro) else [0, 6, 12]
            for st in stab_steps:
                for nm in ch:
                    piano_events.append((0, 1, bt + st * STEP, STEP * 1.6, nm + 12, 108 if is_drop2 else 94))

        # Vital Supersaw Euphoric Chords (Builds + Both Drops)
        if is_build or is_drop1 or is_drop2:
            # Classic UK Hardcore offbeat pulsing chords!
            for b in range(4):
                for nm in ch:
                    supersaw_notes.append((bt + (b + 0.5) * BEAT, BEAT * 0.48, nm + 12, 92 if is_build else 112))

        # Vital Screaming Happy Hardcore Lead (Drops + second half of Builds)
        if is_drop1 or is_drop2 or (12 <= bar < 15) or (52 <= bar < 55):
            for st, midi, d_st in lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.88, midi, 104 if is_drop2 else 94))

        # Vital Bouncy Offbeat UK Hardcore Donk Bass (Drops!)
        if is_drop1 or is_drop2:
            for b in range(4):
                donk_notes.append((bt + (b + 0.5) * BEAT, BEAT * 0.45, root, 115))
                # Extra syncopated bounce on beat 4.75 every 2nd bar
                if (bar % 2 == 1) and b == 3:
                    donk_notes.append((bt + 3.75 * BEAT, BEAT * 0.22, root + 12, 105))

        # Sparkling Vital Bells (Breakdown + Outro)
        if is_break or is_outro:
            for bi, nm in enumerate(ch):
                bell_notes.append((bt + bi * BEAT, BEAT * 0.9, nm + 24, 86))

    vital_saw = render_vital_track("vital_pc_supersaw", supersaw_notes, TOTAL_DUR, sr=SR)
    vital_saw = process_hall_fx_vst3(vital_saw, SR, wet_pct=24.0)
    vital_saw = mb.norm_rms(np.nan_to_num(vital_saw), -14.2)

    vital_lead = render_vital_track("vital_rave_screech", lead_notes, TOTAL_DUR, sr=SR)
    vital_lead = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vital_lead,
        SR,
        {"time_ms": float(BEAT * 0.5 * 1000.0), "feedback": 0.28, "dry_wet": 0.22},
    )
    vital_lead = mb.norm_rms(np.nan_to_num(vital_lead), -14.8)

    vital_donk = render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, sr=SR)
    vital_donk = mb.norm_rms(np.nan_to_num(vital_donk), -11.4)

    vital_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, sr=SR)
    vital_bells = process_hall_fx_vst3(vital_bells, SR, wet_pct=38.0)
    vital_bells = mb.norm_rms(np.nan_to_num(vital_bells), -18.5)

    # 5. FluidSynth Bright Rave Piano (90s M1 Rave Stab energy!) + Jungle Sub Stabs during Breakcore Madness
    print("5/7 Rendering FluidSynth Bright Rave Piano & Breakcore sub-bass stabs...")
    piano_raw = render_fluidsynth_events(piano_events, TOTAL_DUR, bpm=BPM, sr=SR)
    piano_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.PeakFilter(cutoff_frequency_hz=3600.0, gain_db=2.8, q=1.0),
        pb.Chorus(rate_hz=1.4, depth=0.22, mix=0.25),
    ])(piano_raw.T, SR).T.astype(np.float32)
    piano_bus = process_hall_fx_vst3(piano_fx, SR, wet_pct=22.0)
    piano_bus = mb.norm_rms(np.nan_to_num(piano_bus), -14.6)

    sub_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    for bar in range(32, 40):  # Breakcore Madness deep jungle sub stabs
        r = bass_roots[bar % 4] - 12
        add_stereo(sub_bus, synth_sub_stab(r, dur=BEAT * 1.8), bar * BAR, gain=1.0)
        add_stereo(sub_bus, synth_sub_stab(r + 7, dur=BEAT * 1.4), bar * BAR + 2.5 * BEAT, gain=0.92)
    sub_bus = mb.norm_rms(np.nan_to_num(sub_bus), -11.8)

    # 6. Sidechain Pumping, Dynamic Vocal-Pocket Ducking, & Mix
    print("6/7 Applying Happy Hardcore sidechain pump & 600 Hz–4.2 kHz vocal-pocket ducking...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.125 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.8, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    donk_sc = vital_donk * (0.18 + 0.82 * sc_env)[:, np.newaxis]
    saw_sc = vital_saw * (0.28 + 0.72 * sc_env)[:, np.newaxis]
    lead_sc = vital_lead * (0.55 + 0.45 * sc_env)[:, np.newaxis]
    piano_sc = piano_bus * (0.55 + 0.45 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.90 + 0.10 * sc_env)[:, np.newaxis]

    vox_mono = vox_sc.mean(axis=1)
    melodic_bed = saw_sc + lead_sc + piano_sc + vital_bells
    melodic_ducked = apply_vocal_pocket_duck(melodic_bed, vox_mono, depth=0.72)

    mix = drums_bus * 1.08 + donk_sc * 1.05 + sub_bus + melodic_ducked + vox_sc * 1.18

    # Hard digital glitch cut at Bar 75.0 right before "Mars is Heaven..." outro!
    cut_i0 = int(74.85 * BAR * SR)
    cut_i1 = int(75.50 * BAR * SR)
    mix[cut_i0:cut_i1] *= 0.0

    # Clean fade-out on very end
    f_end = int(1.6 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    # 7. 6-Stage Real Linux VST3 Mastering Chain (-6.5 LUFS)
    print("7/7 Running 6-Stage Real Linux VST3 Mastering Chain (-6.5 LUFS)...")
    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-6.5,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "x_minus_rave_lapfox_185bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "x_minus_rave_lapfox_185bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
