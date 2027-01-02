"""
"DUMBEST GIRL ALIVE" (100 gecs) — 150 BPM Hyperpop / PC Music / Glitchcore Remix
================================================================================
Sample-locked (0.0 ms offset, exact 150.0 BPM, 85 bars = 136.0s, A Minor/Phrygian)
remix built from the official lossless studio stems (`Vocal`, `Guitar`, `FX`, `Synth`,
`Drums`, `Bass`):
  - Bars  0-14 (0:00-0:22.4): Official THX swell + sparkling `vital_crystal_pluck` +
                              ping-pong Guitar riff + pre-drop ratchet & tape-stop
  - Bars 14-28 (0:22.4-0:44.8): Drop 1 — Official Guitar + slamming 150 BPM hyperpop
                              kicks, SOPHIE metallic pipe snares, gliding clipped 808s,
                              `vital_pc_supersaw`, `vital_bubblegum_donk` + breakcore fills
  - Bars 28-60 (0:44.8-1:36.0): Full 32-bar official `Vocal` hyperpop/dariacore wall
                              with `vital_pc_supersaw`, `vital_rave_screech`, `vital_bubblegum_donk`,
                              smooth RMS vocal-pocket ducking & `glitch_fx.py` turnarounds
  - Bars 60-68 (1:36.0-1:48.8): Glossy breakdown (`Guitar` + `Vocal` + FFT spectral smear +
                              tuned Karplus resonator + rising snare roll -> tape-stop)
  - Bars 68-85 (1:48.8-2:16.0): Final Maximalist Glitch-Rave Drop -> Bouncing-Ball & Tape-Stop Outro

Exports loudness-matched (`-5.8 LUFS`) Remix, Remix Instrumental, and Original Stems Mix
for instant 0.0 ms-synced A/B/C comparison!
"""

import os
import subprocess
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.glitch_fx import (
    bitcrush_downsample,
    bouncing_ball_delay,
    buffer_stutter_repeat,
    cd_skip_dropout,
    comb_flange_buffer,
    karplus_metallic_resonator,
    ping_pong_tempo_delay,
    reverse_slice_buildup,
    rhythmic_gate,
    spectral_fft_freeze_smear,
    stutter_slice_scramble,
    tape_stop,
    wavefold_chaos_shaper,
)
from ai_song_remixer.mastering import _run_vst3, master_track_vst3
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
STEM_DIR = os.environ.get("AI_REMIXER_DGA_STEMS", os.path.join(OUT_DIR, "scratch", "dga_stems"))
WORK_DIR = os.path.join(OUT_DIR, "scratch", "dga_remix")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
BPM = 150.0
BEAT = 60.0 / BPM           # 0.400000 s (exact!)
BAR = BEAT * 4.0            # 1.600000 s (exact!)
STEP = BEAT / 4.0           # 0.100000 s (exact!)
EIGHTH = BEAT / 2.0         # 0.200000 s (exact!)
N_BARS = 85
TOTAL_DUR = N_BARS * BAR    # 136.000 s (exact!)
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(10000)


def to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(x.astype(np.float32))
    return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]


def fit_len(x: np.ndarray, n: int = TOTAL_LEN) -> np.ndarray:
    st = to_stereo(x)
    if len(st) >= n:
        return st[:n].copy()
    return np.vstack([st, np.zeros((n - len(st), 2), dtype=np.float32)])


def norm_rms(x: np.ndarray, target_db: float) -> np.ndarray:
    st = to_stereo(x)
    r = float(np.sqrt(np.mean(st ** 2) + 1e-12))
    return (st * (10.0 ** (target_db / 20.0) / r)).astype(np.float32)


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


def synth_hyperpop_kick(dur: float = 0.24) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 45.0 + 220.0 * np.exp(-t / 0.011)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.078)
    click = np.sin(2.0 * np.pi * 3600.0 * t) * np.exp(-t / 0.002) * 0.60
    return np.clip(np.tanh((body + click) * 3.8) * 1.15, -0.98, 0.98).astype(np.float32)


def synth_sophie_pipe_snare(dur: float = 0.24, freq: float = 440.0) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    m1 = np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.055)
    m2 = np.sin(2.0 * np.pi * (freq * 2.41) * t) * np.exp(-t / 0.038) * 0.62
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [2000.0, 12500.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.052)
    raw = (0.85 * m1 + 0.55 * m2 + 0.95 * snap).astype(np.float32)
    d = int(0.0030 * SR)
    out = raw.copy()
    for k in range(1, 5):
        if k * d < n:
            out[k * d :] += raw[: n - k * d] * (0.45 ** k)
    return np.tanh(out * 2.3).astype(np.float32)


def synth_gliding_808(f0: float, f1: float, dur: float) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = f0 + (f1 - f0) * (1.0 - np.exp(-t / 0.050))
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    sub = np.sin(phase) * np.exp(-t / max(dur * 0.85, 0.08))
    return np.tanh(sub * 3.2).astype(np.float32)


def main():
    t0 = time.time()
    print("=== Rendering DUMBEST GIRL ALIVE — 150 BPM Hyperpop / Glitchcore Remix (85 bars) ===")

    # 1. Load all 6 official lossless stems (exact 150.0 BPM, 136.0s)
    print("1/6 Loading official lossless studio stems...")
    stems = {}
    for name in ["Vocal", "Guitar", "Drums", "Bass", "Synth", "FX"]:
        w, sr = sf.read(os.path.join(STEM_DIR, f"{name}.wav"), dtype="float32")
        assert sr == SR
        stems[name] = fit_len(w, TOTAL_LEN)

    # Original reference mix (for 0.0 ms synced A/B comparison!)
    orig_ref = (
        stems["Vocal"] + stems["Guitar"] + stems["Drums"]
        + stems["Bass"] + stems["Synth"] + stems["FX"]
    )

    # 2. New 150 BPM Hyperpop / Hardcore Drums + SOPHIE Pipe Clangs + Gliding 808s
    print("2/6 Programming 150 BPM hyperpop kicks, SOPHIE metallic pipes, hats & gliding 808s...")
    drums = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    sub808 = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_hits = []

    kick_h = synth_hyperpop_kick()
    pipe_a = synth_sophie_pipe_snare(freq=440.0)   # A4 tuned metallic pipe!
    pipe_e = synth_sophie_pipe_snare(freq=659.25)  # E5 tuned metallic pipe!

    # A Minor / Phrygian progression matching Bass+Guitar pitch classes (A, G#, F, E):
    # Am -> F -> E -> A# (or Am -> F -> E -> G#dim)
    roots = [45, 41, 40, 44]  # A2, F2, E2, G#2
    midi_to_hz = lambda m: 440.0 * (2.0 ** ((m - 69) / 12.0))

    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 14 or (60 <= bar < 66) or bar >= 82:
            # Intro THX/Guitar, Breakdown, and Outro power-down -> no kick!
            if bar == 13:
                # Accelerating pre-drop snare roll on beats 0..2, dead silence on beats 2..4!
                for s in range(8):
                    add_stereo(drums, pipe_e, bt + s * (BEAT / 4.0), gain=0.45 + 0.08 * s, pan=-0.2 if s % 2 else 0.2)
            continue

        if 66 <= bar < 68:
            # Rising breakdown snare roll into Final Drop (Bar 68)
            n_s = 8 if bar == 66 else 16
            if bar == 67:
                # Stop on beat 3 for split-second pre-drop silence!
                for s in range(12):
                    add_stereo(drums, pipe_e, bt + s * STEP, gain=0.42 + 0.05 * s)
            else:
                for s in range(n_s):
                    add_stereo(drums, pipe_a, bt + s * (BAR / n_s), gain=0.40 + 0.45 * (s / n_s))
            continue

        is_drop1 = 14 <= bar < 28
        is_vox_a = 28 <= bar < 36
        is_vox_b = 36 <= bar < 60
        is_drop2 = 68 <= bar < 82

        if is_vox_a:
            # Bouncy 2-step hyperpop groove at start of vocal section
            for ks in (0, 6, 8, 14):
                tk = bt + ks * STEP
                add_stereo(drums, kick_h, tk, gain=0.95)
                kick_hits.append(tk)
            add_stereo(drums, pipe_a, bt + 1.0 * BEAT, gain=0.90, pan=-0.05)
            add_stereo(drums, pipe_e, bt + 3.0 * BEAT, gain=0.95, pan=+0.05)
        else:
            # Slamming 4-on-the-floor Hyperpop / Hardcore Rave Assault!
            for b in range(4):
                tk = bt + b * BEAT
                add_stereo(drums, kick_h, tk, gain=1.10 if (is_drop1 or is_drop2) else 1.00)
                kick_hits.append(tk)
            add_stereo(drums, pipe_a, bt + 1.0 * BEAT, gain=1.02, pan=-0.06)
            add_stereo(drums, pipe_e, bt + 3.0 * BEAT, gain=1.06, pan=+0.06)
            if bar % 2 == 1:
                add_stereo(drums, pipe_e, bt + 3.5 * BEAT, gain=0.70, pan=0.22)

        for s in range(16):
            is_open = (s in (2, 10)) and (is_drop2 or is_vox_b)
            h = patch_metallic_909_hat(dur=0.10 if is_open else 0.026, open_hat=is_open)
            add_stereo(drums, h, bt + s * STEP, gain=0.32 if (s % 2 == 0) else 0.18, pan=-0.22 if s % 2 else 0.22)

        # Gliding clipped 808 sub locked to A Minor / Phrygian roots!
        r_hz = midi_to_hz(roots[bar % 4] - 12)
        nxt_hz = midi_to_hz(roots[(bar + 1) % 4] - 12)
        add_stereo(sub808, synth_gliding_808(r_hz, r_hz, BEAT * 1.5), bt, gain=0.82)
        add_stereo(sub808, synth_gliding_808(r_hz, nxt_hz if (bar % 2 == 1) else r_hz * 1.5, BEAT * 1.4), bt + 2.5 * BEAT, gain=0.74)

    drums_bus = norm_rms(drums, -9.0)
    sub_bus = norm_rms(sub808, -11.0)

    # 3. 4 REAL VITAL VST3 SYNTHS (A Minor / Harmonic Minor — locked to official Guitar/Bass!)
    print("3/6 Rendering 4 Real Vital VST3 synths (supersaws, bubblegum donk, crystal pluck & screech)...")
    chords = [
        [57, 60, 64, 69],  # Am
        [53, 57, 60, 65],  # F
        [52, 56, 59, 64],  # E
        [56, 59, 62, 68],  # G#dim7 -> resolves hard back into Am!
    ]
    arps = [
        [69, 72, 76, 81, 76, 72, 69, 72],
        [65, 69, 72, 77, 72, 69, 65, 69],
        [64, 68, 71, 76, 71, 68, 64, 68],
        [68, 71, 74, 80, 74, 71, 68, 71],
    ]
    screech_4bar = [
        [(0, 81, 2.0), (2, 80, 1.5), (4, 76, 2.0), (8, 81, 2.0), (10, 84, 1.5), (12, 81, 3.0)],
        [(0, 77, 2.0), (2, 76, 1.5), (4, 72, 2.0), (8, 77, 2.0), (10, 81, 1.5), (12, 76, 3.0)],
        [(0, 76, 2.0), (2, 74, 1.5), (4, 71, 2.0), (8, 76, 2.0), (10, 80, 1.5), (12, 76, 3.0)],
        [(0, 80, 2.0), (4, 76, 2.0), (8, 80, 2.0), (12, 81, 3.5)],
    ]

    saw_notes, donk_notes, pluck_notes, screech_notes = [], [], [], []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar in (13, 67) or bar >= 82:
            continue
        ch = chords[bar % 4]
        rm = roots[bar % 4]
        # Sparkling crystal pluck in Intro (Bars 6-13), Vox A (28-36), and Breakdown (60-66)
        if (6 <= bar < 13) or (28 <= bar < 36) or (60 <= bar < 66):
            for e, nm in enumerate(arps[bar % 4]):
                pluck_notes.append((bt + e * EIGHTH, EIGHTH * 0.85, nm, 90))
        # Blindingly bright Vital PC Supersaws in Drop 1, Vox B (36-60), and Final Drop 2!
        if (14 <= bar < 28) or (36 <= bar < 60) or (68 <= bar < 82):
            for nm in ch:
                saw_notes.append((bt, BAR * 0.94, nm + 12, 98 if (bar < 28 or bar >= 68) else 86))
        # Elastic offbeat FM Donk bass throughout drops & vocal chorus!
        if (14 <= bar < 60) or (68 <= bar < 82):
            for b in range(4):
                donk_notes.append((bt + (b + 0.5) * BEAT, EIGHTH * 0.82, rm + 12, 108))
        # Screeching hyperpop rave counter-lead in Vox B (44-60) & Final Drop 2!
        if (44 <= bar < 60) or (68 <= bar < 82):
            for st, nm, d_st in screech_4bar[bar % 4]:
                screech_notes.append((bt + st * STEP, d_st * STEP * 0.85, nm, 84))

    saw_bus = norm_rms(render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, sr=SR), -11.4)
    donk_bus = norm_rms(render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, sr=SR), -11.0)
    pluck_bus = norm_rms(render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, sr=SR), -14.0)
    screech_bus = norm_rms(render_vital_track("vital_rave_screech", screech_notes, TOTAL_DUR, sr=SR), -16.2)

    # 4. OFFICIAL STEMS POLISH: Hyperpop-brightened Vocal + Ping-Pong Guitar + THX Intro FX!
    print("4/6 Processing official Vocal, Guitar, Synth & FX stems with sidechain & vocal-pocket ducking...")
    vox_proc = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=160.0),
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=2.8, q=0.9),
        pb.HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=3.2),
        pb.Compressor(threshold_db=-16.0, ratio=3.5, attack_ms=4.0, release_ms=70.0),
    ])(stems["Vocal"].T, SR).T.astype(np.float32)
    vox_bus = ping_pong_tempo_delay(vox_proc, SR, delay_sec=BEAT * 0.75, feedback=0.35, wet=0.18, lp_hz=8500.0)

    # Official Guitar gets crisp ping-pong delay in Intro & Breakdown, punchy HPF in drops so 808s breathe!
    gtr_clean = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=130.0),
        pb.PeakFilter(cutoff_frequency_hz=2600.0, gain_db=2.0, q=0.9),
    ])(stems["Guitar"].T, SR).T.astype(np.float32)
    gtr_bus = ping_pong_tempo_delay(gtr_clean, SR, delay_sec=BEAT * 0.75, feedback=0.32, wet=0.16, lp_hz=7200.0)

    # Industrial 80% sidechain pumping on supersaws & synths
    sc = np.ones(TOTAL_LEN, dtype=np.float32)
    dn = int(0.11 * SR)
    curve = 1.0 - np.exp(-np.linspace(0.0, 5.2, dn, dtype=np.float32))
    for tk in kick_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + dn)
        if i1 > i0:
            sc[i0:i1] = np.minimum(sc[i0:i1], curve[: i1 - i0])
    pump_heavy = (0.20 + 0.80 * sc)[:, np.newaxis]
    pump_med = (0.45 + 0.55 * sc)[:, np.newaxis]

    # Smooth RMS vocal-pocket ducking (-2.8 dB on supersaws & screech when official vocals sing!)
    venv = np.sqrt(uniform_filter1d(stems["Vocal"].mean(axis=1) ** 2, size=int(0.12 * SR)) + 1e-12)
    v_thr = np.percentile(venv[venv > 1e-3], 80) if np.any(venv > 1e-3) else 1.0
    venv = np.clip(venv / (v_thr + 1e-6), 0.0, 1.0)
    vd = (1.0 - 0.28 * venv)[:, np.newaxis].astype(np.float32)

    inst_mix = (
        stems["FX"] * 1.15
        + stems["Synth"] * 1.10
        + gtr_bus * 1.05
        + drums_bus * 1.02
        + sub_bus * pump_med * 0.96
        + donk_bus * pump_med * 0.94
        + saw_bus * pump_heavy * vd * 0.92
        + pluck_bus * vd * 0.85
        + screech_bus * pump_med * vd * 0.78
    )

    # 5. SIGNATURE GLITCH_FX.PY CHAOS ACROSS ALL TRANSITIONS & DROPS!
    print("5/6 Injecting glitch_fx.py ratchets, tape-stops, breakcore scrambles & spectral breakdown...")
    # Pre-Drop 1 ratchet + tape-stop at Bar 13.0 -> 14.0
    inst_mix = buffer_stutter_repeat(inst_mix, SR, t_start=12.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.0, ping_pong=True, accelerate=True)
    # Drop 1 breakcore scramble & 5-bit crush
    inst_mix = stutter_slice_scramble(inst_mix, SR, t_start=21.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP / 2.0, reverse_prob=0.45, pitch_jump_prob=0.4, seed=101)
    inst_mix = bitcrush_downsample(inst_mix, SR, t_start=27.25 * BAR, t_dur=0.75 * BAR, bits=5, hold=12, wet=0.88)
    # Vocal section turnarounds (instrumental layer only so vocals stay 100% intelligible!)
    inst_mix = comb_flange_buffer(inst_mix, SR, t_start=35.0 * BAR, t_dur=1.0 * BAR, delay_ms=4.5, lfo_hz=2.2, depth_ms=2.2, feedback=0.62, wet=0.55)
    inst_mix = rhythmic_gate(inst_mix, SR, t_start=43.5 * BAR, t_dur=0.5 * BAR, step_sec=STEP / 2.0, pattern=(1, 0, 1, 1, 0, 1, 0, 1))
    inst_mix = wavefold_chaos_shaper(inst_mix, SR, t_start=51.5 * BAR, t_dur=0.5 * BAR, drive=3.4, wet=0.75)
    inst_mix = reverse_slice_buildup(inst_mix, SR, t_start=59.25 * BAR, t_dur=0.75 * BAR, swell_exp=1.8)
    # Glossy Breakdown (Bars 60-68): Spectral FFT shimmer + tuned A-Minor Karplus metallic resonator!
    inst_mix = spectral_fft_freeze_smear(inst_mix, SR, t_start=60.0 * BAR, t_dur=2.0 * BAR, n_fft=2048, hop=512, bin_scramble=4, wet=0.45, seed=202)
    inst_mix = karplus_metallic_resonator(inst_mix, SR, t_start=62.0 * BAR, t_dur=3.5 * BAR, midi_chord=(57, 64, 69, 76), feedback=0.76, wet=0.48)
    # Final Drop 2 (Bars 68-85): Full Glitch-Rave + CD Skip + Bouncing-Ball -> Tape-Stop Finale!
    inst_mix = stutter_slice_scramble(inst_mix, SR, t_start=75.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP / 2.0, reverse_prob=0.5, pitch_jump_prob=0.5, seed=303)
    inst_mix = cd_skip_dropout(inst_mix, SR, t_start=80.5 * BAR, t_dur=1.0 * BAR, skip_ms=22.0, dropout_prob=0.30, seed=404)
    inst_mix = bouncing_ball_delay(inst_mix, SR, t_start=81.5 * BAR, t_dur=1.5 * BAR, initial_delay_sec=0.22, shrink_ratio=0.70, n_bounces=14, decay=0.88, wet=0.85)
    inst_mix = tape_stop(inst_mix, SR, t_start=83.0 * BAR, t_dur=2.0 * BAR, curve_exp=2.0, min_speed=0.02)

    # Combine official vocals with glitched hyperpop instrumental (+ micro-stutter tag at Bar 59.5!)
    full_mix = inst_mix + vox_bus * 1.18
    full_mix = buffer_stutter_repeat(full_mix, SR, t_start=59.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.0, ping_pong=True)

    # 6. 6-STAGE REAL LINUX VST3 MASTER (-5.8 LUFS) ON REMIX, INST, AND ORIGINAL REF!
    print("6/6 Mastering Remix, Remix Instrumental, and Original Stems Mix to matched -5.8 LUFS...")
    rem_m, rep_r = master_track_vst3(np.clip(full_mix, -1.6, 1.6), SR, target_lufs=-5.8, ceiling_db=-0.6)
    inst_m, _ = master_track_vst3(np.clip(inst_mix, -1.6, 1.6), SR, target_lufs=-5.8, ceiling_db=-0.6)
    orig_m, rep_o = master_track_vst3(np.clip(orig_ref, -1.6, 1.6), SR, target_lufs=-5.8, ceiling_db=-0.6)

    for arr, fname, br in [
        (rem_m, "dumbest_girl_alive_hyperpop_remix_150bpm.mp3", "320k"),
        (inst_m, "dumbest_girl_alive_remix_inst_only.mp3", "192k"),
        (orig_m, "dumbest_girl_alive_original_ref.mp3", "192k"),
    ]:
        w = os.path.join(WORK_DIR, fname.replace(".mp3", ".wav"))
        m = os.path.join(OUT_DIR, fname)
        sf.write(w, np.clip(np.nan_to_num(arr), -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-i", w, "-b:a", br, m, "-loglevel", "error"], check=True)

    print(
        f"DONE in {time.time() - t0:.1f}s | Remix: {rep_r['after']['lufs']:.2f} LUFS (crest {rep_r['after']['crest_db']:.1f} dB) | "
        f"Orig Ref: {rep_o['after']['lufs']:.2f} LUFS"
    )


if __name__ == "__main__":
    main()
