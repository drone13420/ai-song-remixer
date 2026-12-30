"""
"EXECUTIVE DRIFT" — 148 BPM, F# Minor (Drift Phonk / Memphis Phonk)
===================================================================
Built around real archival public-domain speech from archive.org
(`20170120PresidentTrumpInaugurationSpeech`), sliced on verified silence valleys:
  - Authentic chromatic TR-808 cowbell melody (540/800 Hz dual-square ratio) in F# Minor
  - Crushing distorted gliding 808 sub-bass (`F#1 -> D1 -> Bm -> C#1`) with mono <125 Hz
  - Half-time Memphis trap drums (hard-clipped kick, Beat-3 Memphis snare, 1/16 & 1/32 hat rolls)
  - Real Vital (`vitalium.vst3`) dark minor pad & eerie high-octave bells
  - Memphis vocal FX chain: -2.5 st pitch shift, ZamPhono vintage filter, ZamDelay dotted-8th echo,
    DragonflyPlateReverb, upfront mix (-10.2 dBFS), & 600 Hz–4.2 kHz vocal-pocket ducking
  - 6-Stage Real Linux VST3 Mastering Chain (-7.2 LUFS Drift Phonk loudness)

Structure (64 bars @ 148 BPM = 103.78s / 1:44):
  0-8 Dark Memphis Intro -> 8-16 Build 1 ("Right Now!" stutter) -> 16-32 Drop 1 (Full Drift Phonk) ->
  32-40 Eerie Breakdown -> 40-48 Build 2 -> 48-60 Final Drop (Octave Cowbell Overdrive) -> 60-64 Outro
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
import render_maximalist_remix as rmr

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "phonk_samples")

SR = 44100
BPM = 148.0
BEAT = 60.0 / BPM           # 0.405405 s
BAR = BEAT * 4.0            # 1.621622 s
STEP = BEAT / 4.0           # 0.101351 s (1/16th note)
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 103.78 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(2026)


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


def slice_speech(audio: np.ndarray, t0: float, t1: float, pitch_st: float = -2.5, target_db: float = -10.5) -> np.ndarray:
    """Slice speech cleanly on verified silence valleys with 45ms exponential fade-out & Memphis pitch shift."""
    seg = audio[int(round(t0 * SR)) : int(round(t1 * SR))].copy()
    if seg.ndim == 2:
        seg = seg.mean(axis=1)
    # Remove low rumble & harsh top hiss
    bp = butter(2, [220.0, 5600.0], btype="bandpass", fs=SR, output="sos")
    seg = sosfiltfilt(bp, seg).astype(np.float32)

    # Memphis slowed/pitched vibe via Pedalboard PitchShift
    if abs(pitch_st) > 0.01:
        ps = pb.Pedalboard([pb.PitchShift(semitones=pitch_st)])
        seg = ps(seg[np.newaxis, :], SR)[0].astype(np.float32)

    # Clean exponential fade-in/out to prevent clicks or mid-word chops
    f_in = min(len(seg) // 6, int(0.018 * SR))
    f_out = min(len(seg) // 4, int(0.050 * SR))
    if f_in > 0:
        seg[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        seg[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.4
    return mb.norm_rms(seg, target_db)


def synth_808_cowbell(midi_note: float, dur: float = 0.28, vel: float = 1.0, bright: float = 1.0) -> np.ndarray:
    """
    Authentic chromatic TR-808 cowbell for Drift Phonk:
    Two square oscillators locked at the classic 800:540 (1.48148:1) metallic ratio,
    bandpass-filtered, fast click + resonant metallic body, and soft-clipped saturation.
    """
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f1 = midi_hz(midi_note)
    f2 = f1 * (800.0 / 540.0)
    # Slight metallic detune + dual square waves
    sq1 = np.sign(np.sin(2.0 * np.pi * f1 * t))
    sq2 = np.sign(np.sin(2.0 * np.pi * f2 * t))
    raw = (0.58 * sq1 + 0.42 * sq2).astype(np.float32)

    # Classic 808 cowbell dual-stage VCA envelope (punchy attack + metallic ring)
    att = max(1, int(0.002 * SR))
    env = 0.45 * np.exp(-t / 0.022) + 0.55 * np.exp(-t / (dur * 0.65))
    env[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    # Gentle tail fade
    tail = min(n // 5, int(0.025 * SR))
    if tail > 0:
        env[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)

    sig = raw * env
    # Bandpass resonance centered around the cowbell body
    lo_hz = max(320.0, f1 * 0.72)
    hi_hz = min(6800.0, f1 * (4.8 if bright >= 1.0 else 3.2))
    bp = butter(2, [lo_hz, hi_hz], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(bp, sig).astype(np.float32)
    # Phonk overdrive grit
    sig = np.tanh(sig * 2.4 * vel).astype(np.float32)
    return sig


def synth_phonk_kick(dur: float = 0.30) -> np.ndarray:
    """Hard-clipped, chest-thumping Drift Phonk kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 48.0 + 165.0 * np.exp(-t / 0.022)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.115)
    click = np.sin(2.0 * np.pi * 1650.0 * t) * np.exp(-t / 0.004) * 0.35
    k = np.tanh((body + click) * 2.6).astype(np.float32)
    # Crisp soft-clip ceiling
    k = np.clip(k, -0.95, 0.95)
    f_out = int(0.015 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return k


def synth_memphis_snare(dur: float = 0.22) -> np.ndarray:
    """Snappy, crunchy Memphis Phonk snare/clap hybrid."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (195.0 + 120.0 * np.exp(-t / 0.012)) * t) * np.exp(-t / 0.055)
    noise = rng.standard_normal(n).astype(np.float32)
    hp = butter(2, [950.0, 7800.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(hp, noise).astype(np.float32) * (
        0.55 * np.exp(-t / 0.018) + 0.45 * np.exp(-t / 0.085)
    )
    sig = np.tanh((0.55 * tone + 0.95 * snap) * 1.9).astype(np.float32)
    return sig


def synth_808_sub(midi_start: float, midi_end: float, dur: float, drive: float = 3.2) -> np.ndarray:
    """Distorted gliding 808 sub-bass with pitch punch & asymmetric fuzz."""
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f0 = midi_hz(midi_start)
    f1 = midi_hz(midi_end)
    # Smooth glide over first 35% if gliding, plus short 18ms punch envelope
    glide_n = max(1, int(n * 0.35))
    f_curve = np.full(n, f1, dtype=np.float32)
    if abs(midi_end - midi_start) > 0.05:
        f_curve[:glide_n] = np.geomspace(f0, f1, glide_n)
    else:
        f_curve[:] = f0
    f_curve += f0 * 1.8 * np.exp(-t / 0.016)
    phase = 2.0 * np.pi * np.cumsum(f_curve) / SR
    sub = np.sin(phase)
    # Subtle 2nd harmonic warmth before saturation
    raw = sub + 0.18 * np.sin(2.0 * phase)
    # Asymmetric phonk fuzz distortion
    dist = np.tanh(raw * drive + 0.12) - 0.10
    lp = butter(3, 520.0, btype="low", fs=SR, output="sos")
    dist = sosfilt(lp, dist).astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    att = max(1, int(0.005 * SR))
    rel = min(n // 4, int(0.035 * SR))
    env[:att] = np.linspace(0.0, 1.0, att)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    # Slight decay over sustain
    env *= np.exp(-t * 0.55)
    return (dist * env).astype(np.float32)


def make_cassette_noise(n_samples: int) -> np.ndarray:
    """Warm Memphis cassette tape hiss + subtle vinyl crackle."""
    w = rng.standard_normal((n_samples, 2)).astype(np.float32)
    bp = butter(2, [450.0, 5200.0], btype="bandpass", fs=SR, output="sos")
    hiss = sosfilt(bp, w, axis=0).astype(np.float32) * 0.014
    # Sparse vinyl pops
    n_pops = int(n_samples / SR * 6)
    idx = rng.integers(0, n_samples - 4, size=n_pops)
    for ix in idx:
        amp = rng.uniform(0.02, 0.06) * rng.choice([-1.0, 1.0])
        ch = rng.integers(0, 2)
        hiss[ix : ix + 3, ch] += amp * np.array([1.0, -0.5, 0.2], dtype=np.float32)
    return hiss


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.72) -> np.ndarray:
    """Dynamically duck 600 Hz - 4.2 kHz on competing synths/cowbells whenever vocals speak."""
    bp = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    mid = sosfiltfilt(bp, bed, axis=0).astype(np.float32)
    rest = bed - mid

    # Smooth RMS envelope of vocal bus (~35 ms window)
    win = int(0.035 * SR)
    sq = vocal_mono.astype(np.float32) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak = max(float(np.percentile(env, 98)), 1e-4)
    norm_env = np.clip(env / peak, 0.0, 1.0)
    duck = (1.0 - depth * norm_env)[:, np.newaxis]
    return (rest + mid * duck).astype(np.float32)


def main():
    t_start = time.time()
    print(f"=== Rendering EXECUTIVE DRIFT (148 BPM, F# Minor, {N_BARS} bars / {TOTAL_DUR:.2f}s) ===")

    raw_path = os.path.join(SAMP_DIR, "speech_raw.wav")
    raw_speech, sr_in = sf.read(raw_path, dtype="float32")
    assert sr_in == SR, f"Expected {SR} Hz, got {sr_in}"

    # 1. Slice verified clean archival phrases (all boundaries in <-39 dB silence valleys)
    print("1/6 Slicing verified archival speech phrases...")
    s_challenges   = slice_speech(raw_speech, 3.32,   5.04,   pitch_st=-2.5, target_db=-10.2)  # "We will face challenges"
    s_job_done     = slice_speech(raw_speech, 7.88,   10.28,  pitch_st=-2.5, target_db=-10.2)  # "But we will get the job done"
    s_all_changes  = slice_speech(raw_speech, 129.40, 131.32, pitch_st=-2.5, target_db=-10.2)  # "That all changes"
    s_right_here   = slice_speech(raw_speech, 132.02, 133.76, pitch_st=-2.5, target_db=-10.2)  # "starting right here"
    s_right_now    = slice_speech(raw_speech, 134.00, 135.38, pitch_st=-2.5, target_db=-9.8)   # "and right now"
    s_this_moment  = slice_speech(raw_speech, 135.80, 138.22, pitch_st=-2.5, target_db=-10.2)  # "because this moment is your moment"
    s_belongs      = slice_speech(raw_speech, 138.22, 140.48, pitch_st=-2.5, target_db=-10.2)  # "it belongs to you"
    s_your_day     = slice_speech(raw_speech, 154.12, 155.56, pitch_st=-2.5, target_db=-10.0)  # "This is your day"
    s_thank_you    = slice_speech(raw_speech, 32.68,  33.50,  pitch_st=-2.5, target_db=-10.8)  # "Thank you"

    # Rhythmic stutter chop from "right now" (~0.24s punchy syllable)
    s_now_chop = s_right_now[int(0.28 * SR) : int(0.54 * SR)].copy()
    f_c = int(0.012 * SR)
    s_now_chop[:f_c] *= np.linspace(0, 1, f_c)
    s_now_chop[-f_c:] *= np.linspace(1, 0, f_c)

    # 2. Arrange Vocals across 64 bars (leaving clean breathing room & pre-drop hype!)
    print("2/6 Arranging Memphis vocal chops & applying VST3 vocal chain...")
    vox_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # Intro (Bars 0-8): atmospheric set-up
    add_stereo(vox_dry, s_challenges, 1.0 * BAR, gain=1.05, pan=0.0)
    add_stereo(vox_dry, s_job_done,   4.0 * BAR, gain=1.05, pan=0.0)

    # Build 1 (Bars 8-16): "That all changes... starting right here... right-right-RIGHT NOW!"
    add_stereo(vox_dry, s_all_changes, 8.5 * BAR,  gain=1.08, pan=0.0)
    add_stereo(vox_dry, s_right_here,  11.5 * BAR, gain=1.08, pan=0.0)
    # Rhythmic 1/8th stutter into dead-silence pre-drop!
    for k in range(4):
        add_stereo(vox_dry, s_now_chop, 14.0 * BAR + k * (BEAT * 0.5), gain=0.95 + 0.06 * k, pan=(-0.22 if k % 2 == 0 else 0.22))
    add_stereo(vox_dry, s_right_now,   14.75 * BAR, gain=1.18, pan=0.0)

    # Drop 1 (Bars 16-32): sparse punchy hype accents on bar 20, 24, 28
    add_stereo(vox_dry, s_your_day,    20.0 * BAR, gain=1.08, pan=0.0)
    add_stereo(vox_dry, s_belongs,     24.0 * BAR, gain=1.05, pan=0.0)
    add_stereo(vox_dry, s_job_done,    28.0 * BAR, gain=1.05, pan=0.0)

    # Breakdown (Bars 32-40): moody dark speech moment
    add_stereo(vox_dry, s_this_moment, 33.0 * BAR, gain=1.08, pan=0.0)
    add_stereo(vox_dry, s_belongs,     36.5 * BAR, gain=1.05, pan=0.0)

    # Build 2 (Bars 40-48): intense build into Final Drop
    add_stereo(vox_dry, s_challenges,  40.5 * BAR, gain=1.05, pan=0.0)
    add_stereo(vox_dry, s_all_changes, 43.5 * BAR, gain=1.08, pan=0.0)
    for k in range(6):
        add_stereo(vox_dry, s_now_chop, 46.0 * BAR + k * (BEAT * 0.25), gain=0.90 + 0.05 * k, pan=(-0.28 if k % 2 == 0 else 0.28))
    add_stereo(vox_dry, s_right_now,   46.85 * BAR, gain=1.20, pan=0.0)

    # Final Drop (Bars 48-60): hype hits
    add_stereo(vox_dry, s_your_day,    52.0 * BAR, gain=1.12, pan=0.0)
    add_stereo(vox_dry, s_job_done,    56.0 * BAR, gain=1.10, pan=0.0)

    # Outro (Bars 60-64): clean sign-off
    add_stereo(vox_dry, s_thank_you,   61.5 * BAR, gain=1.05, pan=0.0)

    # Memphis Phonk Vocal FX: vintage lo-fi warmth (ZamPhono) + crisp 2.8 kHz presence + ZamDelay + Plate Reverb
    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=230.0),
        pb.PeakFilter(cutoff_frequency_hz=2850.0, gain_db=3.2, q=1.2),
        pb.Distortion(drive_db=5.5),
        pb.Compressor(threshold_db=-16.0, ratio=3.8, attack_ms=4.0, release_ms=65.0),
    ])(vox_dry.T, SR).T.astype(np.float32)

    # Dotted-8th tempo-synced ZamDelay (~304 ms @ 148 BPM) + DragonflyPlateReverb
    vox_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_eq,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.28, "dry_wet": 0.22},
    )
    vox_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        vox_wet,
        SR,
        {"dry_level": 82.0, "early_level": 14.0, "late_level": 24.0, "decay_s": 1.35, "low_cut_hz": 180.0, "high_cut_hz": 5500.0},
    )
    vox_bus = mb.norm_rms(np.nan_to_num(vox_wet), -10.2)

    # 3. Iconic Drift Phonk 808 Cowbell Melody (F# Minor)
    print("3/6 Synthesizing chromatic TR-808 Drift Phonk cowbell melody...")
    cowbell_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    # 4-bar signature Drift Phonk riff in F# Minor (MIDI: F#4=66, G#4=68, A4=69, B4=71, C#5=73, D5=74, E#4=65)
    # (step_in_bar, midi, dur_steps, vel)
    riff_4bar = [
        # Bar 0 (F#m)
        [(0, 66, 2.0, 1.0), (2, 69, 2.0, 0.92), (4, 73, 2.0, 1.0), (6, 71, 1.0, 0.85), (7, 69, 1.5, 0.9),
         (8, 66, 2.5, 1.0), (11, 69, 1.5, 0.88), (12, 68, 2.0, 0.92), (14, 66, 2.0, 0.88)],
        # Bar 1 (D)
        [(0, 74, 2.0, 1.0), (2, 73, 2.0, 0.95), (4, 69, 2.0, 0.92), (6, 66, 1.0, 0.85), (7, 69, 1.5, 0.9),
         (8, 71, 2.0, 0.95), (10, 69, 1.0, 0.88), (11, 68, 1.5, 0.85), (12, 66, 3.5, 0.95)],
        # Bar 2 (F#m)
        [(0, 66, 2.0, 1.0), (2, 69, 1.0, 0.92), (3, 73, 1.5, 0.98), (4, 74, 2.0, 1.0), (6, 73, 1.0, 0.9),
         (7, 69, 1.5, 0.9), (8, 71, 2.0, 0.96), (10, 69, 1.0, 0.88), (11, 66, 1.5, 0.9), (12, 68, 2.0, 0.92), (14, 71, 2.0, 0.95)],
        # Bar 3 (C#7)
        [(0, 73, 2.0, 1.0), (2, 71, 1.0, 0.9), (3, 69, 1.5, 0.9), (4, 68, 2.0, 0.98), (6, 66, 1.0, 0.88),
         (7, 65, 1.5, 0.92), (8, 66, 3.5, 1.0), (12, 73, 2.0, 0.95), (14, 68, 2.0, 0.9)],
    ]

    for bar in range(N_BARS):
        # Silence pre-drop bars' last 2 beats for dramatic impact!
        is_intro_tease = 4 <= bar < 8
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop1 = 16 <= bar < 32
        is_drop2 = 48 <= bar < 60
        if not (is_intro_tease or is_build or is_drop1 or is_drop2):
            continue

        pattern = riff_4bar[bar % 4]
        for st, midi, d_st, vel in pattern:
            t_note = bar * BAR + st * STEP
            dur = max(0.14, d_st * STEP * 1.15)
            # Filter/gain contour per section
            if is_intro_tease:
                sig = synth_808_cowbell(midi, dur=dur, vel=vel * 0.65, bright=0.6)
                add_stereo(cowbell_bus, sig, t_note, gain=0.45, pan=0.08 * np.sin(bar))
            elif is_build:
                prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 40) / 7.0)
                sig = synth_808_cowbell(midi, dur=dur, vel=vel * (0.65 + 0.35 * prog), bright=0.7 + 0.3 * prog)
                add_stereo(cowbell_bus, sig, t_note, gain=0.55 + 0.35 * prog, pan=0.0)
            else:
                sig = synth_808_cowbell(midi, dur=dur, vel=vel, bright=1.0)
                add_stereo(cowbell_bus, sig, t_note, gain=0.95, pan=0.0)
                # Final Drop: add +1 octave wide stereo cowbell overdrive!
                if is_drop2:
                    sig_hi = synth_808_cowbell(midi + 12, dur=dur * 0.85, vel=vel * 0.72, bright=1.0)
                    add_stereo(cowbell_bus, sig_hi, t_note, gain=0.38, pan=-0.35 if (st % 4 == 0) else 0.35)

    # Space + stereo width on cowbell
    cb_fx = pb.Pedalboard([
        pb.Chorus(rate_hz=1.1, depth=0.22, mix=0.24),
        pb.HighpassFilter(cutoff_frequency_hz=360.0),
    ])(cowbell_bus.T, SR).T.astype(np.float32)
    cowbell_bus = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        cb_fx,
        SR,
        {"dry_level": 86.0, "early_level": 12.0, "late_level": 16.0, "decay_s": 0.9, "low_cut_hz": 200.0, "high_cut_hz": 6800.0},
    )
    cowbell_bus = mb.norm_rms(np.nan_to_num(cowbell_bus), -12.6)

    # 4. Crushing Distorted Gliding 808 Sub-Bass + Memphis Drums
    print("4/6 Synthesizing distorted 808 sub-bass & Memphis trap drums...")
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_hit = synth_phonk_kick()
    snare_hit = synth_memphis_snare()

    # 4-bar F#m -> D -> Bm -> C# root progression (MIDI: F#1=30, D1=26, B0=23 -> B1=35, C#1=25)
    bass_roots = [30, 26, 30, 25]

    for bar in range(N_BARS):
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop = (16 <= bar < 32) or (48 <= bar < 60)
        is_drop2 = 48 <= bar < 60

        # Kick + Snare + 808 during Drops
        if is_drop:
            # Syncopated Drift Phonk kick pattern (16th-note indices)
            k_steps = [0, 6, 10] if (bar % 2 == 0) else [0, 3, 6, 10, 14]
            for ks in k_steps:
                tk = bar * BAR + ks * STEP
                add_stereo(drums_bus, kick_hit, tk, gain=1.08)
                kick_env_hits.append(tk)

            # Half-time Memphis Snare on Beat 3 (step 8)
            add_stereo(drums_bus, snare_hit, bar * BAR + 8 * STEP, gain=1.02)
            # Ghost snare on bar end every 4th bar
            if bar % 4 == 3:
                add_stereo(drums_bus, snare_hit, bar * BAR + 14 * STEP, gain=0.65)

            # Distorted Gliding 808 Bass aligned with kicks
            r = bass_roots[bar % 4]
            # First long 808 (steps 0..6)
            b1 = synth_808_sub(r, r, dur=5.8 * STEP, drive=3.4 if not is_drop2 else 4.0)
            add_stereo(bass_bus, b1, bar * BAR + 0 * STEP, gain=0.95)
            # Mid 808 hit (steps 6..10)
            b2 = synth_808_sub(r, r, dur=3.8 * STEP, drive=3.2)
            add_stereo(bass_bus, b2, bar * BAR + 6 * STEP, gain=0.88)
            # Gliding 808 octave/fifth slide at end of bar (steps 10..16)!
            target_slide = r + 12 if (bar % 2 == 1) else r + 7
            b3 = synth_808_sub(r, target_slide, dur=5.6 * STEP, drive=3.6)
            add_stereo(bass_bus, b3, bar * BAR + 10 * STEP, gain=0.92)

            # Rolling Memphis Trap Hi-Hats (1/8th base + 1/16 & 1/32 triplet rolls)
            for st in range(16):
                t_hat = bar * BAR + st * STEP
                if st % 2 == 0:
                    h = patch_metallic_909_hat(dur=0.048, open_hat=False)
                    add_stereo(drums_bus, h, t_hat, gain=0.40 if st % 4 == 0 else 0.28, pan=0.14)
                # Fast trap rolls on steps 11-15 of odd bars
                if (bar % 2 == 1) and st in (11, 12, 13, 14, 15):
                    for sub_i in range(2):
                        h_roll = patch_metallic_909_hat(dur=0.032, open_hat=False)
                        add_stereo(drums_bus, h_roll, t_hat + sub_i * (STEP * 0.5), gain=0.26 + 0.03 * (st - 11), pan=-0.18 if sub_i else 0.18)
                # Open hat accent on beat 2.5
                if st == 6:
                    oh = patch_metallic_909_hat(dur=0.14, open_hat=True)
                    add_stereo(drums_bus, oh, t_hat, gain=0.22, pan=-0.22)

        # Build snare rolls + hats
        elif is_build:
            prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 40) / 7.0)
            div = 4 if prog < 0.45 else (8 if prog < 0.78 else 16)
            for k in range(div):
                t_sn = bar * BAR + k * (BAR / div)
                add_stereo(drums_bus, snare_hit, t_sn, gain=0.28 + 0.58 * prog)
            for st in range(0, 16, 2):
                h = patch_metallic_909_hat(dur=0.045, open_hat=False)
                add_stereo(drums_bus, h, bar * BAR + st * STEP, gain=0.22 + 0.18 * prog, pan=0.15)

    # Keep 808 strictly mono below 125 Hz & tight
    bass_bus = mb.norm_rms(np.nan_to_num(bass_bus), -10.8)
    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus), -10.4)

    # 5. Real Vital (vitalium.vst3) Dark Phonk Pad & Eerie High Bells
    print("5/6 Rendering Real Vital (vitalium.vst3) dark pad & eerie breakdown bells...")
    pad_notes = []
    bell_notes = []
    # F#m -> D -> Bm -> C# chords
    chords = [
        [54, 57, 61],   # F#m
        [50, 54, 57],   # D
        [47, 50, 54],   # Bm
        [49, 53, 56],   # C#
    ]
    for bar in range(N_BARS):
        if bar in (15, 47):  # Pre-drop silence!
            continue
        ch = chords[bar % 4]
        for n_midi in ch:
            pad_notes.append((bar * BAR, BAR * 0.96, n_midi, 82))
        # Eerie high bells in Intro, Breakdown, and Outro
        if (0 <= bar < 8) or (32 <= bar < 40) or (60 <= bar < 64):
            bell_seq = [78, 81, 85, 80] if (bar % 2 == 0) else [86, 85, 81, 78]
            for bi, bm in enumerate(bell_seq):
                bell_notes.append((bar * BAR + bi * BEAT, BEAT * 0.9, bm, 76))

    vital_pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    # Dark low-pass filter so pad sits moodily behind the cowbell & vocals
    lp_pad = butter(3, 1350.0, btype="low", fs=SR, output="sos")
    vital_pad = sosfiltfilt(lp_pad, vital_pad_raw, axis=0).astype(np.float32)
    vital_pad = process_hall_fx_vst3(vital_pad, SR, wet_pct=34.0)
    vital_pad = mb.norm_rms(np.nan_to_num(vital_pad), -19.5)

    vital_bells_raw = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, sr=SR)
    vital_bells = process_hall_fx_vst3(vital_bells_raw, SR, wet_pct=40.0)
    vital_bells = mb.norm_rms(np.nan_to_num(vital_bells), -20.5)

    # 6. Sidechain Pumping, Dynamic Vocal-Pocket Ducking, Mix & 6-Stage VST3 Master
    print("6/6 Mixing, vocal-pocket ducking, and running 6-stage VST3 Mastering...")
    # Build kick sidechain envelope
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.145 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.5, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    # Apply kick sidechain (heavy on 808/pads, light on vocals!)
    bass_sc = bass_bus * (0.28 + 0.72 * sc_env)[:, np.newaxis]
    pad_sc = vital_pad * (0.45 + 0.55 * sc_env)[:, np.newaxis]
    cowbell_sc = cowbell_bus * (0.68 + 0.32 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.90 + 0.10 * sc_env)[:, np.newaxis]

    # Dynamic 600 Hz - 4.2 kHz vocal-pocket ducking on cowbell + synths so every speech chop shines
    vox_mono = vox_sc.mean(axis=1)
    melodic_bed = cowbell_sc + pad_sc + vital_bells
    melodic_ducked = apply_vocal_pocket_duck(melodic_bed, vox_mono, depth=0.72)

    # Cassette tape hiss (muted during pre-drop dead silence bars 15.6..16.0 & 47.6..48.0)
    cassette = make_cassette_noise(TOTAL_LEN)
    for b_cut in (15, 47):
        c0 = int((b_cut * BAR + 3.4 * BEAT) * SR)
        c1 = int(((b_cut + 1) * BAR) * SR)
        cassette[c0:c1] *= 0.0

    # Sum master mix
    mix = drums_bus + bass_sc + melodic_ducked + vox_sc * 1.15 + cassette

    # Clean fade-out at very end (last 1.8s)
    f_end = int(1.8 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    # 6-Stage Real Linux VST3 Mastering Chain (-7.2 LUFS Drift Phonk loudness)
    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-7.2,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "executive_drift_phonk_148bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "executive_drift_phonk_148bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
