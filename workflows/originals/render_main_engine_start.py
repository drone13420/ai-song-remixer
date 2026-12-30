"""
"MAIN ENGINE START" — 136 BPM, G Minor (Found-Speech Electronic / Future-Rave)
==============================================================================
Built around non-musical public-domain speech from NASA's Apollo 11 Launch Control
(`archive.org/details/NasaAudioHighlightReels` — `Apollo11Highlights.mp3`):
  - Exact beat-locked NASA countdown ("FOUR · THREE · TWO · ONE · ZERO!") into both drops
  - WORLD Speech-to-Melody vocoding: maps the 1969 Launch Director's spoken cadence
    ("We have main engine start") onto a real G Minor melodic hook (`G4-Bb4-D5-C5-Bb4-G4`)!
  - Real Saturn V rocket liftoff roar sculpted into filtered risers & drop impacts
  - Authentic 2525 Hz / 2475 Hz Apollo Quindar radio beeps
  - 4× Real Vital (`vitalium.vst3`) patches (`vital_sparkle_bells`, `vital_pc_supersaw`,
    `vital_bubblegum_donk`, `vital_future_lead`) in `Gm9 -> EbMaj7 -> BbMaj7 -> F6/9`
  - Upfront vocal balance + dynamic 600 Hz - 4.2 kHz vocal-pocket ducking + 6-stage VST3 Master

Structure (64 bars @ 136 BPM = 112.94s / 1:53):
  0-8 Intro (Quindar + Telemetry + Launch Go) -> 8-16 Build 1 (Saturn V Riser + 4-3-2-1 Countdown!) ->
  16-32 Drop 1 ("ZERO!" + Speech-to-Melody Hook + Vital Bass/Lead) -> 32-40 Orbital Breakdown ->
  40-48 Build 2 (Double-Time Snare + 4-3-2-1 Countdown!) -> 48-60 Final Drop -> 60-64 Orbital Outro
"""

import os
import sys
import time
import numpy as np
import pedalboard as pb
import pyworld
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.mastering import (
    _run_vst3,
    master_track_vst3,
    process_hall_fx_vst3,
    process_vocal_fx_vst3,
)
from ai_song_remixer.synth import midi_hz, patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb
import render_maximalist_remix as rmr

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "found_speech_samples")

SR = 44100
BPM = 136.0
BEAT = 60.0 / BPM          # 0.441176 s
BAR = BEAT * 4.0           # 1.764706 s
STEP = BEAT / 4.0          # 0.110294 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR   # 112.94 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1969)


def slice_speech(audio: np.ndarray, t0: float, t1: float, target_db: float = -11.5) -> np.ndarray:
    seg = audio[int(round(t0 * SR)) : int(round(t1 * SR))].copy()
    if seg.ndim == 2:
        seg = seg.mean(axis=1)
    bp = butter(2, [300.0, 4400.0], btype="bandpass", fs=SR, output="sos")
    seg = sosfiltfilt(bp, seg).astype(np.float32)
    f_in = min(len(seg) // 5, int(0.015 * SR))
    f_out = min(len(seg) // 4, int(0.045 * SR))
    if f_in > 0:
        seg[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        seg[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.4
    return mb.norm_rms(seg, target_db)


def speech_to_melody_world(mono: np.ndarray, melody_midis: list[float], formant_ratio: float = 1.10) -> np.ndarray:
    """
    Polished WORLD speech-to-melody vocoder:
    - Preserves unvoiced consonants (s/t/sh) cleanly so words stay super intelligible
    - Smooths note transitions with a 25ms glide (5 frames @ 5ms) for silky Daft Punk / Porter vibe
    - Adds subtle stereo chorus width
    """
    x = mono.astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=5.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    sp = pyworld.cheaptrick(x, f0, t, SR)
    ap = pyworld.d4c(x, f0, t, SR)

    n_f = len(f0)
    target_f0 = np.zeros(n_f, dtype=np.float64)
    for i in range(n_f):
        idx = min(len(melody_midis) - 1, int((i / max(1, n_f)) * len(melody_midis)))
        target_f0[i] = midi_hz(melody_midis[idx])

    # Smooth 25ms glide across target melody notes
    win = 5
    smooth_target = np.convolve(np.pad(target_f0, (win // 2, win // 2), mode="edge"), np.ones(win) / win, mode="valid")[:n_f]
    # Only pitch-map genuinely voiced vowel frames so consonants stay crisp!
    f0_mel = np.where(f0 > 55.0, smooth_target, 0.0)

    n_bins = sp.shape[1]
    old_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(old_idx / formant_ratio, 0, n_bins - 1)
    sp_new = np.empty_like(sp)
    for i in range(n_f):
        sp_new[i] = np.interp(src_idx, old_idx, sp[i])

    y = pyworld.synthesize(f0_mel, sp_new, ap * 0.65, SR, frame_period=5.0).astype(np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    f = min(len(y) // 6, int(0.015 * SR))
    if f > 0:
        y[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
        y[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
    stereo = np.stack([y, y], axis=1)
    chor = pb.Pedalboard([pb.Chorus(rate_hz=0.8, depth=0.30, mix=0.35)])
    stereo = chor(stereo.T, SR).T.astype(np.float32)
    return mb.norm_rms(stereo, -11.0)


def synth_sub_impact(dur: float = 1.15) -> np.ndarray:
    """Cinematic 90 Hz -> 36 Hz sub-drop impact boom for 'ZERO!' drop downbeats."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f = 36.0 + 56.0 * np.exp(-t / 0.14)
    sig = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.42)
    sig[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    return (np.tanh(sig * 1.4) * 0.90).astype(np.float32)


def synth_crash_cymbal(dur: float = 1.8) -> np.ndarray:
    """Bright shimmering stereo EDM crash cymbal for drop downbeats."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    hp = butter(3, 5200.0, btype="highpass", fs=SR, output="sos")
    nl = sosfiltfilt(hp, rng.standard_normal(n)) * np.exp(-t / 0.55)
    nr = sosfiltfilt(hp, rng.standard_normal(n)) * np.exp(-t / 0.58)
    env_in = np.linspace(0.0, 1.0, int(0.006 * SR))
    nl[: len(env_in)] *= env_in
    nr[: len(env_in)] *= env_in
    out = np.stack([nl, nr], axis=1)
    return (out / (np.max(np.abs(out)) + 1e-9) * 0.65).astype(np.float32)


def synth_quindar_beep(freq_hz: float = 2525.0, dur: float = 0.22) -> np.ndarray:
    """Authentic NASA Apollo Quindar radio transmission tone (2525 Hz intro / 2475 Hz outro)."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = np.sin(2.0 * np.pi * freq_hz * t) * 0.45
    f = int(0.008 * SR)
    sig[:f] *= np.linspace(0, 1, f)
    sig[-f:] *= np.linspace(1, 0, f)
    return sig.astype(np.float32)


def main():
    t0 = time.time()
    print(f'Building Original Found-Speech Track: "MAIN ENGINE START" ({BPM:.0f} BPM, G Minor, {N_BARS} bars)...')

    # 1. Extract real NASA Apollo 11 Mission Control speech & Saturn V roar
    print("1. Slicing Apollo 11 countdown, comms & rendering WORLD Speech-to-Melody hooks...")
    apollo, _ = sf.read(os.path.join(SAMP_DIR, "apollo11_95s.wav"), dtype="float32")

    # Verified envelope silence valleys (7.48s before "seven", 9.14s before next countdown digit!):
    sp_go_start   = slice_speech(apollo, 1.50, 7.48, target_db=-11.5)   # "We have a go for main engine start"
    sp_main_eng   = slice_speech(apollo, 7.92, 9.14, target_db=-11.0)   # "We have main engine start"
    sp_4          = slice_speech(apollo, 9.45, 10.15, target_db=-10.5)  # "Four"
    sp_3          = slice_speech(apollo, 10.35, 10.88, target_db=-10.5) # "Three"
    sp_2          = slice_speech(apollo, 11.48, 11.92, target_db=-10.5) # "Two"
    sp_1          = slice_speech(apollo, 12.48, 12.92, target_db=-10.5) # "One"
    sp_0          = slice_speech(apollo, 13.48, 13.98, target_db=-10.0) # "Zero!"

    # Speech-to-Melody hooks: NASA Launch Director literally SINGS in G Minor!
    sung_hook_a = speech_to_melody_world(sp_main_eng, [67, 70, 74, 72, 70, 67], formant_ratio=1.12)  # G4-Bb4-D5-C5-Bb4-G4
    sung_hook_b = speech_to_melody_world(sp_main_eng, [74, 72, 70, 69, 67, 65], formant_ratio=1.16)  # D5-C5-Bb4-A4-G4-F4
    sung_zero   = speech_to_melody_world(sp_0,        [74, 79],                 formant_ratio=1.15)  # D5 -> G5 soaring "ZERO!"

    # Real Saturn V rocket liftoff roar (15.0s - 20.5s) sculpted into a rising sweep!
    roar_raw = apollo[int(15.0 * SR) : int(20.5 * SR)].mean(axis=1).astype(np.float32)
    roar_riser = mb.norm_rms(roar_raw, -14.0)
    roar_riser *= np.linspace(0.05, 1.0, len(roar_riser), dtype=np.float32) ** 1.6
    roar_riser[-int(0.04 * SR):] *= np.linspace(1.0, 0.0, int(0.04 * SR), dtype=np.float32)

    quindar_in  = synth_quindar_beep(2525.0, 0.20)
    quindar_out = synth_quindar_beep(2475.0, 0.20)

    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    mel_vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick_main = mb.synth_melbourne_kick(0.28)
    kick_hc = rmr.synth_clipped_kick(0.28, punch_hz=230, sub_hz=49.0, drive=4.8, hardcore=True)
    clap = mb.synth_club_clap(0.18)
    snare_b = mb.synth_snare_build(0.13)
    pipe_hi = rmr.synth_pipe_clang(74, 0.26)
    hat_c = patch_metallic_909_hat(0.040, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.14, open_hat=True, rng=rng)

    # Cosmic G Minor 4-bar progression: Gm9 -> EbMaj7 -> BbMaj7 -> F6/9
    bass_roots = [43, 39, 46, 41]  # G2, Eb2, Bb2, F2
    saw_chords = [
        [55, 58, 62, 65, 69],      # Gm9
        [51, 55, 58, 62, 67],      # EbMaj7/9
        [58, 62, 65, 69, 72],      # BbMaj7/9
        [53, 57, 60, 62, 67],      # F6/9
    ]
    bell_arps = [
        [67, 70, 74, 79, 74, 70, 67, 74],
        [63, 67, 70, 74, 70, 67, 63, 70],
        [70, 74, 77, 81, 77, 74, 70, 77],
        [65, 69, 72, 77, 79, 77, 72, 69],
    ]
    lead_hooks = [
        [(0, 74, 1.5), (3, 79, 1.5), (6, 77, 1.8), (10, 74, 1.5), (14, 70, 1.5)],
        [(0, 75, 1.5), (3, 74, 1.5), (6, 70, 1.8), (10, 67, 1.8), (14, 70, 1.5)],
        [(0, 74, 1.5), (3, 77, 1.5), (6, 81, 1.8), (10, 79, 1.5), (14, 77, 1.5)],
        [(0, 77, 1.5), (3, 74, 1.5), (6, 72, 1.6), (10, 70, 1.5), (13, 72, 1.2), (15, 74, 1.0)],
    ]

    # Place NASA Apollo 11 Spoken Comms, Beat-Locked Countdowns & Sung Speech-to-Melody Hooks!
    # Intro: Quindar beep -> "We have a go for main engine start" -> Quindar out
    mb.add_stereo(fx_bus, quindar_in, int(0.10 * SR), gain=0.45)
    mb.add_stereo(vox_bus, sp_go_start, int(round(0.45 * SR)), gain=1.05)
    mb.add_stereo(fx_bus, quindar_out, int(round(6.80 * SR)), gain=0.40)

    # Build 1 (Bar 12-15): Saturn V rocket roar + "We have main engine start" (Bar 14) + EXACT BEAT-LOCKED 4-3-2-1 (Bar 15)!
    mb.add_stereo(fx_bus, roar_riser, int(round((16.0 * BAR - len(roar_riser) / SR) * SR)), gain=0.72)
    mb.add_stereo(vox_bus, sp_main_eng, int(round(14.0 * BAR * SR)), gain=1.12)
    for beat_i, num_clip in enumerate([sp_4, sp_3, sp_2, sp_1]):
        mb.add_stereo(vox_bus, num_clip, int(round((15.0 * BAR + beat_i * BEAT) * SR)), gain=1.22)
    # Drop 1 Beat 1: "ZERO!"
    mb.add_stereo(vox_bus, sp_0, int(round(16.0 * BAR * SR)), gain=1.25)

    # Drop 1 (Bars 16-32): Speech-to-Melody singing hooks every 4 bars!
    for bar_s, hook_sig in [(18, sung_hook_a), (22, sung_hook_b), (26, sung_hook_a), (30, sung_hook_b)]:
        mb.add_stereo(mel_vox_bus, hook_sig, int(round(bar_s * BAR * SR)), gain=1.12)
    mb.add_stereo(mel_vox_bus, sung_zero, int(round(24.0 * BAR * SR)), gain=1.10)

    # Orbital Breakdown (Bars 32-40): Quindar + "We have a go for main engine start"
    mb.add_stereo(fx_bus, quindar_in, int(round(32.0 * BAR * SR)), gain=0.45)
    mb.add_stereo(vox_bus, sp_go_start, int(round((32.5 * BAR) * SR)), gain=1.05)
    mb.add_stereo(fx_bus, quindar_out, int(round(37.0 * BAR * SR)), gain=0.40)

    # Build 2 (Bars 44-47): Saturn V roar + EXACT BEAT-LOCKED 4-3-2-1 COUNTDOWN -> FINAL DROP!
    mb.add_stereo(fx_bus, roar_riser, int(round((48.0 * BAR - len(roar_riser) / SR) * SR)), gain=0.80)
    mb.add_stereo(vox_bus, sp_main_eng, int(round(46.0 * BAR * SR)), gain=1.15)
    for beat_i, num_clip in enumerate([sp_4, sp_3, sp_2, sp_1]):
        mb.add_stereo(vox_bus, num_clip, int(round((47.0 * BAR + beat_i * BEAT) * SR)), gain=1.25)
    mb.add_stereo(vox_bus, sp_0, int(round(48.0 * BAR * SR)), gain=1.28)

    # Final Drop (Bars 48-60): Sung Speech-to-Melody hooks + soaring "ZERO!"
    for bar_s, hook_sig in [(50, sung_hook_a), (54, sung_hook_b), (58, sung_hook_a)]:
        mb.add_stereo(mel_vox_bus, hook_sig, int(round(bar_s * BAR * SR)), gain=1.18)
    mb.add_stereo(mel_vox_bus, sung_zero, int(round(56.0 * BAR * SR)), gain=1.15)

    # Outro callback
    mb.add_stereo(fx_bus, quindar_in, int(round(61.0 * BAR * SR)), gain=0.40)
    mb.add_stereo(vox_bus, sp_main_eng, int(round(61.3 * BAR * SR)), gain=0.90)
    mb.add_stereo(fx_bus, quindar_out, int(round(62.8 * BAR * SR)), gain=0.38)

    bell_notes, saw_notes, bass_notes, lead_notes = [], [], [], []
    countdown_bars = [15, 47]

    print("2. Arranging 64 bars of 136 BPM UKG / Future-Rave around Apollo 11...")
    for bar in range(N_BARS):
        t_bar = bar * BAR
        b0 = int(round(t_bar * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        # 0-8: Intro (Telemetry bells + deep space pads + 2-step tick on bar 4)
        if bar < 8:
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.3, bell_arps[c_idx][k], 88))
            if bar >= 4:
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.92, m, 76))
                for s in (0, 6, 10):
                    mb.add_stereo(drums_bus, kick_main, b0 + int(round(s * STEP * SR)), gain=0.76)
                for beat in (1, 3):
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.36)

        # 8-16: Build 1 (UKG bounce groove -> snare roll -> Bar 15 dead-air 4-3-2-1 countdown!)
        elif bar < 16:
            is_build = bar >= 12
            is_cd = bar == 15
            if not is_cd:
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.92, m, 92 if not is_build else 108))
            if not is_build:
                for s in (0, 6, 10):
                    mb.add_stereo(drums_bus, kick_main, b0 + int(round(s * STEP * SR)), gain=0.88)
                for beat in (1, 3):
                    mb.add_stereo(drums_bus, clap, b0 + int(round(beat * BEAT * SR)), gain=0.70)
                for s in range(0, 16, 2):
                    mb.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.38, pan=0.4 if s % 4 == 0 else -0.4)
                for s in (0, 6, 10, 14):
                    bass_notes.append((t_bar + s * STEP, STEP * 1.5, root, 100))
            elif not is_cd:
                b_idx = bar - 12
                div = 4 if b_idx == 0 else (8 if b_idx == 1 else 16)
                for k in range(div):
                    mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.42 + 0.48 * (b_idx / 2.0))
            else:
                # Bar 15: Clean rhythmic pulse right on "4 - 3 - 2 - 1"!
                for beat in range(4):
                    mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(beat * BEAT * SR)), gain=0.48, pan=-0.4 if beat % 2 == 0 else 0.4)

        # 16-32 & 48-60: DROP 1 & FINAL DROP!
        elif bar < 32 or (48 <= bar < 60):
            is_final = bar >= 48
            energy = 1.06 if is_final else 0.98
            vel = int(min(127, 110 * energy))

            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.94, m, vel))
            for k in (0, 4, 8, 12):
                bell_notes.append((t_bar + k * STEP, STEP * 1.1, bell_arps[c_idx][(k // 2) % 8], 92))

            # Hybrid UKG 2-step -> driving 4-on-the-floor rave drop!
            k_steps = (0, 4, 8, 12) if (is_final or bar >= 24) else (0, 6, 10)
            for s in k_steps:
                mb.add_stereo(drums_bus, kick_hc if (is_final and s in (0, 8)) else kick_main, b0 + int(round(s * STEP * SR)), gain=1.06 * energy)
            for beat in (1, 3):
                mb.add_stereo(drums_bus, clap, b0 + int(round(beat * BEAT * SR)), gain=0.90 * energy)
            for s in range(16):
                if s % 2 == 0:
                    mb.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.40 * energy, pan=0.4 if s % 4 == 0 else -0.4)
                if s in (2, 10, 14):
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round(s * STEP * SR)), gain=0.46 * energy, pan=-0.45 if s == 2 else 0.45)

            for s, oct_a in [(0, 0), (2, 12), (6, 0), (8, 0), (10, 12), (14, 7 if c_idx == 3 else 0)]:
                bass_notes.append((t_bar + s * STEP, STEP * 1.5, root + oct_a, vel))
            for st_idx, m_note, d_steps in lead_hooks[c_idx]:
                lead_notes.append((t_bar + st_idx * STEP, d_steps * STEP, m_note, int(vel * 0.92)))

        # 32-40: Orbital Breakdown
        elif bar < 40:
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.94, m, 82))
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, bell_arps[c_idx][k], 94))

        # 40-48: Build 2 -> Bar 47 4-3-2-1 Countdown!
        elif bar < 48:
            is_cd = bar == 47
            prog = (bar - 40) / 7.0
            if not is_cd:
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.92, m, int(88 + 30 * prog)))
                div = 4 if bar < 43 else (8 if bar < 45 else 16)
                for k in range(div):
                    mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.38 + 0.52 * prog)
            else:
                for beat in range(4):
                    mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(beat * BEAT * SR)), gain=0.52, pan=-0.4 if beat % 2 == 0 else 0.4)

        # 60-64: Orbital Outro
        else:
            fade_o = max(0.20, 1.0 - ((bar - 60) / 4.0))
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, bell_arps[c_idx][k], int(88 * fade_o)))

    print("3. Rendering 4 real Vital (vitalium.vst3) synth layers...")
    t_v = time.time()
    v_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_saw   = render_vital_track("vital_pc_supersaw",   saw_notes,  TOTAL_DUR, bpm=BPM, sr=SR)
    v_bass  = render_vital_track("vital_bubblegum_donk", bass_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_lead  = render_vital_track("vital_future_lead",   lead_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    print(f"   All 4 Vital VST3 layers rendered in {time.time() - t_v:.1f}s!")

    hp_syn = butter(2, 220, btype="highpass", fs=SR, output="sos")
    for bus in (v_saw, v_bells, v_lead):
        bus[:, 0] = sosfiltfilt(hp_syn, bus[:, 0])
        bus[:, 1] = sosfiltfilt(hp_syn, bus[:, 1])

    # Sidechain pumping during drops
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in list(range(16, 32)) + list(range(48, 60)):
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
            sc_env[s0:s1] = 1.0 - 0.78 * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.8)

    v_saw *= (0.18 + 0.82 * sc_env)[:, None]
    v_lead *= (0.28 + 0.72 * sc_env)[:, None]

    # Dynamic vocal-pocket ducking (600 Hz - 4.2 kHz) whenever NASA speech OR sung melody is active!
    all_vox_dry = vox_bus + mel_vox_bus
    vox_abs = np.abs(all_vox_dry.mean(axis=1))
    lp_env = butter(2, 6.0, btype="lowpass", fs=SR, output="sos")
    vox_env = np.clip(sosfiltfilt(lp_env, vox_abs) * 5.0, 0.0, 1.0).astype(np.float32)
    bp_pkt = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    for bus, depth in [(v_saw, 0.75), (v_lead, 0.78)]:
        for ch in (0, 1):
            pkt = sosfiltfilt(bp_pkt, bus[:, ch]).astype(np.float32)
            bus[:, ch] -= (depth * vox_env) * pkt

    # Place sub-impact booms + crash cymbals right on "ZERO!" (Bars 16 & 48) + crisp 40ms pre-drop roar cut!
    sub_boom = synth_sub_impact(1.15)
    crash = synth_crash_cymbal(1.85)
    for drop_b in (16, 48):
        dp = int(round(drop_b * BAR * SR))
        fx_bus[max(0, dp - int(0.045 * SR)) : dp] = 0.0  # Crisp 45ms breath before impact!
        mb.add_stereo(fx_bus, sub_boom, dp, gain=0.95)
        mb.add_stereo(fx_bus, crash, dp, gain=0.72)

    # Render lush FluidSynth String Ensemble swells for Orbital Breakdown (32-40) & Final Drop (48-60)!
    fs_events = []
    for bar in list(range(32, 40)) + list(range(48, 60)):
        c_idx = bar % 4
        t_b = bar * BAR
        vel_s = 76 if bar < 40 else 86
        for m in saw_chords[c_idx][:4]:
            fs_events.append((0, 48, t_b, BAR * 0.96, m, vel_s))
    strings_bus = render_fluidsynth_events(fs_events, total_dur=TOTAL_DUR, bpm=BPM, sr=SR)
    hp_str = butter(2, 240.0, btype="highpass", fs=SR, output="sos")
    strings_bus[:, 0] = sosfiltfilt(hp_str, strings_bus[:, 0])
    strings_bus[:, 1] = sosfiltfilt(hp_str, strings_bus[:, 1])
    strings_bus = process_hall_fx_vst3(strings_bus, sr=SR, wet_pct=28.0)
    strings_bus *= (0.35 + 0.65 * sc_env)[:, None]

    # 4. Real VST3 Vocal FX + Shared Bus Glue + 6-Stage VST3 Mastering!
    print("4. Applying VST3 Radio/Plate FX, Orbital Strings, Vocal-Pocket Ducking & 6-Stage Master...")
    vox_phono = _run_vst3("ZamPhono.vst3", vox_bus, SR, params={"reproduction_production": 0.0, "phono_filter_type": 2.0})
    spoken_fx = process_vocal_fx_vst3(0.65 * vox_bus + 0.35 * vox_phono, sr=SR, bpm=BPM)
    sung_fx   = process_vocal_fx_vst3(mel_vox_bus, sr=SR, bpm=BPM)

    vox_polish = pb.Pedalboard([
        pb.PeakFilter(cutoff_frequency_hz=2800.0, gain_db=2.6, q=1.1),
        pb.HighShelfFilter(cutoff_frequency_hz=8200.0, gain_db=2.0),
    ])
    combined_vox = vox_polish((spoken_fx + sung_fx * 1.05).T.astype(np.float32), SR).T.astype(np.float32)

    music_vox_bus = (
        mb.norm_rms(v_saw, -17.8)
        + mb.norm_rms(combined_vox, -10.8)
        + mb.norm_rms(v_lead, -18.4)
        + mb.norm_rms(v_bells, -18.8)
        + mb.norm_rms(strings_bus, -18.5)
    )
    glue = pb.Pedalboard([pb.Compressor(threshold_db=-14.0, ratio=2.0, attack_ms=18.0, release_ms=85.0)])
    music_vox_bus = glue(music_vox_bus.T.astype(np.float32), SR).T.astype(np.float32)

    mix_sum = (
        mb.norm_rms(drums_bus, -14.8)
        + mb.norm_rms(v_bass, -15.0)
        + music_vox_bus
        + mb.norm_rms(fx_bus, -18.2)
    )

    fade_start = int(round(61.5 * BAR * SR))
    mix_sum[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    mastered, report = master_track_vst3(mix_sum, sr=SR, target_lufs=-8.2, ceiling_db=-1.0)
    out_mp3 = os.path.join(ART_DIR, "main_engine_start_v2_polished.mp3")
    sf.write(out_mp3, mastered, SR, format="MP3", compression_level=0.8)
    print(f'\nSaved "MAIN ENGINE START v2 (Polished)": {out_mp3} ({TOTAL_DUR:.1f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time() - t0:.1f}s')
    print("Master metrics:", report["after"])


if __name__ == "__main__":
    main()
