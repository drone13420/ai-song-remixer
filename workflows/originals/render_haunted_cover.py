"""
"HAUNTED" (Laura Les Style Instrumental Cover) — 169 BPM, F# Minor / A Major
============================================================================
High-voltage 169 BPM gothic-rave / electro-punk / hyperpop cover arrangement:
  - Haunting baroque harpsichord (`FluidR3_GM.sf2` Prog 6) + icy `vital_crystal_pluck` intro
  - Explosive distorted 4-on-the-floor electro-punk / hardstyle kick + blown-out 808 sub
  - Screaming wide `vital_pc_supersaw` rave chords + `vital_rave_screech` & `vital_bubblegum_donk` hooks
  - Full `glitch_fx.py` hyperpop chaos: accelerating micro-buffer ratchets, tape-stop brakes,
    breakcore slice scrambles, 5-bit bitcrush, metallic Karplus resonator, CD skips, & bouncing-ball outro
  - Mastered loud & aggressive (`-5.5 LUFS`) via 6-stage real Linux VST3 chain
  - Exports vocal-ready instrumental WAV so a DiffSinger + Hard Auto-Tune + RVC lead can be dropped right on top!

Structure (64 bars @ 169 BPM = 90.89s / 1:31):
  0-8 Gothic Harpsichord Intro -> 8-24 Chorus/Drop 1 -> 24-32 Verse/Glitch Break ->
  32-40 Pre-Chorus Build -> 40-56 Final Maximalist Drop -> 56-64 Glitch Collapse & Tape-Stop Outro
"""

import os
import subprocess
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from scipy.signal import butter, sosfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.glitch_fx import (
    bitcrush_downsample,
    bouncing_ball_delay,
    buffer_stutter_repeat,
    cd_skip_dropout,
    karplus_metallic_resonator,
    ping_pong_tempo_delay,
    reverse_slice_buildup,
    rhythmic_gate,
    stutter_slice_scramble,
    tape_stop,
    wavefold_chaos_shaper,
)
from ai_song_remixer.mastering import master_track_vst3, process_hall_fx_vst3
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
WORK_DIR = os.path.join(OUT_DIR, "scratch", "haunted_cover")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
BPM = 169.0
BEAT = 60.0 / BPM           # 0.355030 s
BAR = BEAT * 4.0            # 1.420118 s
STEP = BEAT / 4.0           # 0.088757 s (1/16th)
EIGHTH = BEAT / 2.0         # 0.177515 s (1/8th)
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 90.89 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(2021)


def to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(x.astype(np.float32))
    return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]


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


def synth_gabber_hyperpop_kick(dur: float = 0.22) -> np.ndarray:
    """Slamming overdriven electro-punk / hardstyle kick with nasty punch."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 46.0 + 230.0 * np.exp(-t / 0.010)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.072)
    click = np.sin(2.0 * np.pi * 3800.0 * t) * np.exp(-t / 0.0018) * 0.65
    return np.clip(np.tanh((body + click) * 4.2) * 1.15, -0.98, 0.98).astype(np.float32)


def synth_hyperpop_snare(dur: float = 0.20) -> np.ndarray:
    """Cracking hyperpop/electro-punk clap-snare with metallic bite."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (240.0 + 110.0 * np.exp(-t / 0.008)) * t) * np.exp(-t / 0.028)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1600.0, 12000.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.055)
    # Multi-burst clap transient
    clap = np.zeros_like(snap)
    for ms in (0, 11, 22):
        d = int(ms * 0.001 * SR)
        clap[d:] += snap[: n - d] * 0.45
    return np.tanh((0.75 * tone + 1.15 * clap) * 2.6).astype(np.float32)


def synth_blown_808(f0: float, f1: float, dur: float) -> np.ndarray:
    """Blown-out distorted hyperpop 808 sub-bass."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = f0 + (f1 - f0) * (1.0 - np.exp(-t / 0.045))
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    sub = np.sin(phase) * np.exp(-t / max(dur * 0.85, 0.08))
    grit = np.tanh(sub * 4.5) * 0.55 + sub * 0.65
    return np.clip(grit, -0.98, 0.98).astype(np.float32)


def main():
    t0 = time.time()
    print(f"=== Rendering HAUNTED (Laura Les Style Cover) — 169 BPM F# Minor / A Major ({N_BARS} bars) ===")

    # 1. DRUMS & BLOWN-OUT 808 SUB
    print("1/5 Programming 169 BPM electro-punk kicks, cracking snares, hats & blown-out 808s...")
    drums = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    sub808 = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_hits = []

    kick_h = synth_gabber_hyperpop_kick()
    snare_h = synth_hyperpop_snare()
    # F#m -> D -> A -> E (MIDI roots: 42, 38, 45, 40)
    roots = [42, 38, 45, 40]
    midi_to_hz = lambda m: 440.0 * (2.0 ** ((m - 69) / 12.0))

    for bar in range(N_BARS):
        bt = bar * BAR
        is_intro = 0 <= bar < 8
        is_drop1 = 8 <= bar < 24
        is_verse = 24 <= bar < 32
        is_build = 32 <= bar < 40
        is_drop2 = 40 <= bar < 56
        is_outro = 56 <= bar < 64

        if bar in (7, 39):
            # Frantic pre-drop snare roll on first 2 beats, dead silence on final 2 beats!
            for s in range(8):
                add_stereo(drums, snare_h, bt + s * (BEAT / 4.0), gain=0.45 + 0.08 * s, pan=-0.2 if s % 2 else 0.2)
            continue

        if is_intro:
            if bar >= 4:
                for b in range(4):
                    add_stereo(drums, kick_h, bt + b * BEAT, gain=0.72)
                    kick_hits.append(bt + b * BEAT)
            continue

        if is_verse:
            # Half-time eerie punk bounce
            add_stereo(drums, kick_h, bt, gain=0.92)
            add_stereo(drums, kick_h, bt + 2.5 * BEAT, gain=0.82)
            kick_hits.extend([bt, bt + 2.5 * BEAT])
            add_stereo(drums, snare_h, bt + 2.0 * BEAT, gain=0.95)
            for e in range(8):
                h = patch_metallic_909_hat(dur=0.032, open_hat=False)
                add_stereo(drums, h, bt + e * EIGHTH, gain=0.22, pan=0.15 if e % 2 else -0.15)
            continue

        if is_build:
            for b in range(4):
                add_stereo(drums, kick_h, bt + b * BEAT, gain=0.90)
                kick_hits.append(bt + b * BEAT)
            if bar >= 36:
                n_s = 8 if bar < 38 else 16
                for s in range(n_s):
                    add_stereo(drums, snare_h, bt + s * (BAR / n_s), gain=0.35 + 0.55 * (s / n_s))
            continue

        if is_outro:
            if bar < 60:
                for b in range(4):
                    add_stereo(drums, kick_h, bt + b * BEAT, gain=0.85)
                    kick_hits.append(bt + b * BEAT)
                add_stereo(drums, snare_h, bt + 1.0 * BEAT, gain=0.90)
                add_stereo(drums, snare_h, bt + 3.0 * BEAT, gain=0.95)
            continue

        # DROPS 1 & 2: Relentless 169 BPM Electro-Punk / Hyperpop Rave Assault!
        for b in range(4):
            tk = bt + b * BEAT
            add_stereo(drums, kick_h, tk, gain=1.12)
            kick_hits.append(tk)
        add_stereo(drums, snare_h, bt + 1.0 * BEAT, gain=1.05)
        add_stereo(drums, snare_h, bt + 3.0 * BEAT, gain=1.08)
        if bar % 2 == 1:
            add_stereo(drums, snare_h, bt + 3.5 * BEAT, gain=0.72, pan=0.18)

        for s in range(16):
            is_open = (s in (2, 10)) and is_drop2
            h = patch_metallic_909_hat(dur=0.09 if is_open else 0.025, open_hat=is_open)
            add_stereo(drums, h, bt + s * STEP, gain=0.34 if (s % 2 == 0) else 0.20, pan=-0.22 if s % 2 else 0.22)

        r_hz = midi_to_hz(roots[bar % 4] - 12)
        nxt_hz = midi_to_hz(roots[(bar + 1) % 4] - 12)
        add_stereo(sub808, synth_blown_808(r_hz, r_hz, BEAT * 1.6), bt, gain=0.82)
        add_stereo(sub808, synth_blown_808(r_hz, nxt_hz if (bar % 2 == 1) else r_hz * 1.5, BEAT * 1.5), bt + 2.0 * BEAT, gain=0.78)

    drums_bus = norm_rms(drums, -8.8)
    sub_bus = norm_rms(sub808, -10.8)

    # 2. GOTHIC HARPSICHORD (FluidSynth Prog 6) + REAL VITAL VST3 SUPERSAWS, SCREECH & DONK!
    print("2/5 Rendering gothic harpsichord & 4 Real Vital VST3 synths (F#m -> D -> A -> E)...")
    # Gothic baroque arpeggios (F#m, D, A, E)
    harp_arps = [
        [66, 69, 73, 78, 73, 69, 66, 69],  # F#m
        [62, 66, 69, 74, 69, 66, 62, 66],  # D
        [69, 73, 76, 81, 76, 73, 69, 73],  # A
        [64, 68, 71, 76, 71, 68, 64, 68],  # E
    ]
    chords = [
        [54, 57, 61, 66],  # F#m
        [50, 54, 57, 62],  # D
        [57, 61, 64, 69],  # A
        [52, 56, 59, 64],  # E
    ]
    # Haunting manic rave hook melody (F# Minor / A Major)
    lead_4bar = [
        [(0, 78, 2.0), (2, 76, 1.5), (4, 73, 2.0), (6, 76, 2.0), (8, 78, 2.0), (10, 81, 2.0), (12, 78, 3.5)],
        [(0, 74, 2.0), (2, 73, 1.5), (4, 69, 2.0), (6, 73, 2.0), (8, 74, 2.0), (10, 78, 2.0), (12, 76, 3.5)],
        [(0, 81, 2.0), (2, 78, 1.5), (4, 76, 2.0), (6, 73, 2.0), (8, 81, 2.0), (10, 80, 2.0), (12, 76, 3.5)],
        [(0, 76, 2.0), (2, 74, 1.5), (4, 71, 2.0), (6, 74, 2.0), (8, 76, 2.0), (10, 78, 2.0), (12, 73, 3.5)],
    ]

    harp_events = []
    pluck_notes, saw_notes, donk_notes, lead_notes = [], [], [], []

    for bar in range(N_BARS):
        bt = bar * BAR
        is_drop = (8 <= bar < 24) or (40 <= bar < 56)
        is_drop2 = 40 <= bar < 56
        is_intro = 0 <= bar < 8
        is_verse = 24 <= bar < 32
        is_build = 32 <= bar < 40
        is_outro = 56 <= bar < 64
        ch = chords[bar % 4]
        rm = roots[bar % 4]

        if bar in (7, 39):
            continue

        # Gothic Harpsichord + Crystal Pluck in Intro, Verse, Build, and Drop 2 top layer!
        if is_intro or is_verse or is_build or is_drop2:
            for e, nm in enumerate(harp_arps[bar % 4]):
                harp_events.append((0, 6, bt + e * EIGHTH, EIGHTH * 0.92, nm, 98 if is_intro else 84))
                if is_intro or is_verse:
                    pluck_notes.append((bt + e * EIGHTH, EIGHTH * 0.85, nm, 90))

        # Massive Screaming Supersaw Chords in Drops, Build & Outro!
        if is_drop or is_build or is_outro:
            for nm in ch:
                saw_notes.append((bt, BAR * 0.95, nm + 12, 102 if is_drop else 80))

        # Driving Offbeat Donk / Electro-Punk Saw Bass in Drops & Outro
        if is_drop or is_outro:
            for b in range(4):
                donk_notes.append((bt + (b + 0.5) * BEAT, EIGHTH * 0.85, rm + 12, 112))

        # Screeching Hyperpop Rave Lead Hook in Drops!
        if is_drop:
            for st, nm, d_st in lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.90, nm, 96 if is_drop2 else 88))

    harp_raw = render_fluidsynth_events(harp_events, TOTAL_DUR, bpm=BPM, sr=SR)
    harp_fx = process_hall_fx_vst3(
        pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=260.0),
            pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=3.5, q=0.9),
            pb.Distortion(drive_db=4.5),
        ])(harp_raw.T, SR).T.astype(np.float32),
        SR,
        wet_pct=36.0,
    )
    harp_bus = norm_rms(ping_pong_tempo_delay(harp_fx, SR, delay_sec=BEAT * 0.75, feedback=0.45, wet=0.35), -13.0)
    pluck_bus = norm_rms(render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, sr=SR), -14.2)
    saw_bus = norm_rms(render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, sr=SR), -10.4)
    donk_bus = norm_rms(render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, sr=SR), -10.5)
    lead_bus = norm_rms(render_vital_track("vital_rave_screech", lead_notes, TOTAL_DUR, sr=SR), -13.4)

    # 3. INDUSTRIAL SIDECHAIN PUMPING + WALL-OF-SOUND MIX
    print("3/5 Mixing with 85% industrial sidechain pumping...")
    sc = np.ones(TOTAL_LEN, dtype=np.float32)
    dn = int(0.105 * SR)
    curve = 1.0 - np.exp(-np.linspace(0.0, 5.4, dn, dtype=np.float32))
    for tk in kick_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + dn)
        if i1 > i0:
            sc[i0:i1] = np.minimum(sc[i0:i1], curve[: i1 - i0])
    pump_heavy = (0.15 + 0.85 * sc)[:, np.newaxis]
    pump_med = (0.42 + 0.58 * sc)[:, np.newaxis]

    mix = (
        drums_bus * 1.08
        + sub_bus * pump_med * 0.98
        + donk_bus * pump_med * 0.96
        + saw_bus * pump_heavy * 0.96
        + lead_bus * pump_med * 0.92
        + harp_bus * 0.88
        + pluck_bus * 0.82
    )

    # 4. SIGNATURE LAURA LES / 100 GECS GLITCH & BUFFER CHAOS (`glitch_fx.py`)!
    print("4/5 Injecting glitch_fx.py ratchets, tape-stops, breakcore scrambles & wavefold chaos...")
    # Pre-drop 1 accelerating buffer ratchet + tape-stop into Bar 8!
    mix = buffer_stutter_repeat(mix, SR, t_start=6.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.0, ping_pong=True, accelerate=True)
    # Mid-Drop 1 breakcore scramble + 5-bit crush at Bar 15.5 & Bar 23.5
    mix = stutter_slice_scramble(mix, SR, t_start=15.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP / 2.0, reverse_prob=0.45, pitch_jump_prob=0.4, seed=11)
    mix = bitcrush_downsample(mix, SR, t_start=23.25 * BAR, t_dur=0.75 * BAR, bits=5, hold=14, wet=0.90)
    # Verse metallic Karplus resonator + reverse swell into Build
    mix = karplus_metallic_resonator(mix, SR, t_start=28.0 * BAR, t_dur=2.0 * BAR, midi_chord=(54, 61, 66, 73), feedback=0.78, wet=0.52)
    mix = reverse_slice_buildup(mix, SR, t_start=31.0 * BAR, t_dur=1.0 * BAR, swell_exp=1.8)
    # Build 2 manic rhythmic gate + pre-drop ratchet + tape stop!
    mix = rhythmic_gate(mix, SR, t_start=36.0 * BAR, t_dur=2.0 * BAR, step_sec=STEP / 2.0, pattern=(1, 0, 1, 1, 0, 1, 0, 1))
    mix = buffer_stutter_repeat(mix, SR, t_start=38.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.2, ping_pong=True, accelerate=True)
    # Drop 2 wavefold plastic tear + breakcore fill!
    mix = wavefold_chaos_shaper(mix, SR, t_start=47.5 * BAR, t_dur=0.5 * BAR, drive=3.6, wet=0.78)
    mix = stutter_slice_scramble(mix, SR, t_start=55.0 * BAR, t_dur=1.0 * BAR, slice_sec=STEP / 2.0, reverse_prob=0.5, pitch_jump_prob=0.5, seed=22)
    # Outro: CD laser skip + bouncing-ball gravity echo -> hard tape-stop power-down!
    mix = cd_skip_dropout(mix, SR, t_start=59.5 * BAR, t_dur=1.5 * BAR, skip_ms=22.0, dropout_prob=0.32, seed=33)
    mix = bouncing_ball_delay(mix, SR, t_start=61.0 * BAR, t_dur=1.5 * BAR, initial_delay_sec=0.22, shrink_ratio=0.70, n_bounces=14, decay=0.88, wet=0.88)
    mix = tape_stop(mix, SR, t_start=62.5 * BAR, t_dur=1.5 * BAR, curve_exp=2.1, min_speed=0.02)

    # 5. LOUD HYPERPOP 6-STAGE VST3 MASTER (-5.5 LUFS)
    print("5/5 Running loud 6-Stage Real Linux VST3 Master (-5.5 LUFS)...")
    mastered, report = master_track_vst3(np.clip(mix, -1.6, 1.6), SR, target_lufs=-5.5, ceiling_db=-0.6)
    mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)

    inst_wav = os.path.join(WORK_DIR, "haunted_cover_169bpm_inst.wav")
    out_mp3 = os.path.join(OUT_DIR, "haunted_laura_les_cover_169bpm.mp3")
    sf.write(inst_wav, mastered, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", inst_wav, "-b:a", "320k", out_mp3, "-loglevel", "error"], check=True)

    print(
        f"DONE in {time.time() - t0:.1f}s -> {out_mp3} | "
        f"LUFS={report['after']['lufs']:.2f} | Crest={report['after']['crest_db']:.2f} dB"
    )


if __name__ == "__main__":
    main()
