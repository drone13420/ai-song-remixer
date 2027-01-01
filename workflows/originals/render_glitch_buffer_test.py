"""
"BUFFER OVERRIDE 0xFF" — 144 BPM, F# Minor (Glitch / Tempo-Delay / Micro-Buffer Test Track)
===========================================================================================
32-bar (53.3s) structured showcase demonstrating all 8 processors in `ai_song_remixer.glitch_fx`:
  - Bars  0- 4 (0:00-0:06.7): Synced 3/16 & 1/16 Stereo Ping-Pong Tempo Delay
  - Bars  4- 8 (0:06.7-0:13.3): Micro-Buffer Stutter Repeat & Accelerating Ratchets (+pitch climb)
  - Bars  8-12 (0:13.3-0:20.0): Vari-Speed Tape-Stop Brake + Reverse Buffer Sucker
  - Bars 12-16 (0:20.0-0:26.7): Granular Micro-Buffer Freeze Cloud (+12 st shimmer) + Metallic Comb Flange
  - Bars 16-20 (0:26.7-0:33.3): 5-Bit Sample-Rate Hold Bitcrush + 1/32nd Rhythmic Buffer Gate
  - Bars 20-28 (0:33.3-0:46.7): Full Glitch Collision Drop (all 8 effects combined live!)
  - Bars 28-32 (0:46.7-0:53.3): Granular Freeze Cloud -> Tape-Stop Power-Down

Exports 3 loudness-aligned tracks for instant A/B/C comparison:
  A) Full Wet Glitch Master (-7.0 LUFS)
  B) Dry Unprocessed Backing (-7.0 LUFS)
  C) Glitch / Delay FX Delta (Wet - Dry residual)
"""

import os
import subprocess
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.glitch_fx import (
    bitcrush_downsample,
    buffer_stutter_repeat,
    comb_flange_buffer,
    granular_freeze_cloud,
    ping_pong_tempo_delay,
    reverse_slice_buildup,
    rhythmic_gate,
    tape_stop,
)
from ai_song_remixer.mastering import master_track_vst3
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
WORK_DIR = os.path.join(OUT_DIR, "scratch", "glitch_test")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
BPM = 144.0
BEAT = 60.0 / BPM           # 0.416667 s
BAR = BEAT * 4.0            # 1.666667 s
STEP = BEAT / 4.0           # 0.104167 s (1/16th)
EIGHTH = BEAT / 2.0         # 0.208333 s (1/8th)
N_BARS = 32
TOTAL_DUR = N_BARS * BAR    # 53.333 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(0xFF)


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


def synth_kick(dur: float = 0.22) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 46.0 + 190.0 * np.exp(-t / 0.011)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.075)
    click = np.sin(2.0 * np.pi * 3200.0 * t) * np.exp(-t / 0.002) * 0.45
    return np.tanh((body + click) * 2.6).astype(np.float32)


def synth_snare(dur: float = 0.18) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * 235.0 * t) * np.exp(-t / 0.025)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1800.0, 10500.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.048)
    return np.tanh((0.55 * tone + 1.15 * snap) * 2.0).astype(np.float32)


def main():
    t0 = time.time()
    print(f"=== Rendering BUFFER OVERRIDE 0xFF — 144 BPM Glitch/Delay/Buffer Test Track ({N_BARS} bars) ===")

    # 1. Clean Dry Groove (Drums + Real Vital VST3 Pluck, Supersaw & Donk Bass in F# Minor)
    print("1/4 Rendering dry backing (144 BPM drums + Real Vital VST3 synths)...")
    drums = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_h = synth_kick()
    snare_h = synth_snare()
    kick_hits = []

    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 2:
            # Sparse intro pulse so Ping-Pong Delay shines!
            add_stereo(drums, kick_h, bt, gain=0.85)
            kick_hits.append(bt)
            continue
        for b in range(4):
            tk = bt + b * BEAT
            add_stereo(drums, kick_h, tk, gain=1.02)
            kick_hits.append(tk)
        add_stereo(drums, snare_h, bt + 1.0 * BEAT, gain=0.95)
        add_stereo(drums, snare_h, bt + 3.0 * BEAT, gain=1.00)
        for s in range(16):
            h = patch_metallic_909_hat(dur=0.030, open_hat=(s == 14))
            add_stereo(drums, h, bt + s * STEP, gain=0.28 if (s % 2 == 0) else 0.15, pan=-0.18 if (s % 2) else 0.18)

    drums_bus = norm_rms(drums, -9.8)

    # F# Minor progression: F#m9 -> DMaj9 -> Bm9 -> C#m7 (roots: 42, 38, 35, 37)
    roots = [42, 38, 35, 37]
    chords = [
        [54, 57, 61, 64, 68],  # F#m9
        [50, 54, 57, 61, 64],  # DMaj9
        [47, 50, 54, 57, 61],  # Bm9
        [49, 52, 56, 59, 61],  # C#m7
    ]
    pluck_riff = [
        [(0, 66), (3, 69), (6, 73), (10, 76), (12, 73)],
        [(0, 62), (3, 66), (6, 69), (10, 73), (12, 69)],
        [(0, 59), (3, 62), (6, 66), (10, 69), (12, 66)],
        [(0, 61), (3, 64), (6, 68), (10, 71), (12, 68)],
    ]

    pluck_notes, saw_notes, donk_notes = [], [], []
    for bar in range(N_BARS):
        bt = bar * BAR
        ch = chords[bar % 4]
        rm = roots[bar % 4]
        for st, nm in pluck_riff[bar % 4]:
            pluck_notes.append((bt + st * STEP, STEP * 1.4, nm, 98))
        if bar >= 4:
            for nm in ch:
                saw_notes.append((bt, BAR * 0.92, nm + 12, 92 if bar >= 20 else 78))
            for b in range(4):
                donk_notes.append((bt + (b + 0.5) * BEAT, EIGHTH * 0.85, rm + 12, 106))

    pluck_dry = norm_rms(render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, sr=SR), -12.0)
    saw_dry = norm_rms(render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, sr=SR), -12.0)
    donk_dry = norm_rms(render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, sr=SR), -11.4)

    # Gentle kick sidechain on chords
    sc = np.ones(TOTAL_LEN, dtype=np.float32)
    dn = int(0.11 * SR)
    curve = 1.0 - np.exp(-np.linspace(0.0, 5.0, dn, dtype=np.float32))
    for tk in kick_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + dn)
        if i1 > i0:
            sc[i0:i1] = np.minimum(sc[i0:i1], curve[: i1 - i0])
    pump = (0.30 + 0.70 * sc)[:, np.newaxis]

    dry_mix = drums_bus + donk_dry * 0.95 + saw_dry * pump * 0.88 + pluck_dry * 0.92

    # 2. APPLY ALL 8 GLITCH / DELAY / BUFFER EFFECTS SECTION-BY-SECTION!
    print("2/4 Applying 8 glitch/delay/buffer DSP effects across all 7 showcase sections...")

    # Effect 1: Tempo-Synced Stereo Ping-Pong Delay on Pluck (heavy in Bars 0-4, musical throughout!)
    pluck_del = ping_pong_tempo_delay(
        pluck_dry, SR, delay_sec=BEAT * 0.75, feedback=0.58, wet=0.65, lp_hz=6400.0, hp_hz=320.0, n_taps=9
    )
    # Extra 1/16th rapid ping-pong slap on Drop synths
    saw_del = ping_pong_tempo_delay(
        saw_dry * pump, SR, delay_sec=STEP, feedback=0.45, wet=0.35, lp_hz=7200.0, hp_hz=450.0, n_taps=6
    )

    wet_mix = drums_bus + donk_dry * 0.95 + saw_del * 0.88 + pluck_del * 0.92

    # Section 2 (Bars 4-8): Micro-Buffer Stutter Repeat & Accelerating Ratchets (+pitch climb!)
    wet_mix = buffer_stutter_repeat(
        wet_mix, SR, t_start=4.75 * BAR, t_dur=0.25 * BAR, slice_sec=STEP / 2.0, pitch_step_st=0.0, ping_pong=True
    )
    wet_mix = buffer_stutter_repeat(
        wet_mix, SR, t_start=5.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.0, ping_pong=True
    )
    wet_mix = buffer_stutter_repeat(
        wet_mix, SR, t_start=7.0 * BAR, t_dur=1.0 * BAR, slice_sec=EIGHTH, pitch_step_st=0.5, ping_pong=True, accelerate=True
    )

    # Section 3 (Bars 8-12): Vari-Speed Tape-Stop Brake + Reverse Buffer Sucker
    wet_mix = tape_stop(wet_mix, SR, t_start=9.25 * BAR, t_dur=0.75 * BAR, curve_exp=2.1, min_speed=0.03)
    wet_mix = reverse_slice_buildup(wet_mix, SR, t_start=11.0 * BAR, t_dur=1.0 * BAR, swell_exp=1.7)

    # Section 4 (Bars 12-16): Granular Micro-Buffer Freeze Cloud (+12 st shimmer) + Metallic Comb Flange
    wet_mix = granular_freeze_cloud(
        wet_mix, SR, t_start=12.5 * BAR, t_dur=1.5 * BAR, grain_ms=52.0, density=5, shimmer_oct_prob=0.45, wet=0.88, seed=101
    )
    wet_mix = comb_flange_buffer(
        wet_mix, SR, t_start=14.0 * BAR, t_dur=2.0 * BAR, delay_ms=4.8, lfo_hz=1.5, depth_ms=2.8, feedback=0.68, wet=0.65
    )

    # Section 5 (Bars 16-20): 5-Bit Sample-Rate Hold Bitcrush + 1/32nd Rhythmic Buffer Gate
    wet_mix = bitcrush_downsample(
        wet_mix, SR, t_start=16.0 * BAR, t_dur=2.0 * BAR, bits=5, hold=14, wet=0.92
    )
    wet_mix = rhythmic_gate(
        wet_mix, SR, t_start=18.0 * BAR, t_dur=1.75 * BAR, step_sec=STEP / 2.0,
        pattern=(1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0), floor=0.03
    )
    # Split-second pre-drop tape-stop!
    wet_mix = tape_stop(wet_mix, SR, t_start=19.75 * BAR, t_dur=0.25 * BAR, curve_exp=2.4)

    # Section 6 (Bars 20-28): FULL GLITCH COLLISION DROP (all 8 effects firing rhythmically!)
    wet_mix = buffer_stutter_repeat(
        wet_mix, SR, t_start=21.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.0, ping_pong=True, accelerate=True
    )
    wet_mix = bitcrush_downsample(wet_mix, SR, t_start=22.75 * BAR, t_dur=0.25 * BAR, bits=4, hold=16, wet=0.95)
    wet_mix = reverse_slice_buildup(wet_mix, SR, t_start=23.5 * BAR, t_dur=0.5 * BAR, swell_exp=1.8)
    wet_mix = comb_flange_buffer(wet_mix, SR, t_start=24.0 * BAR, t_dur=1.5 * BAR, delay_ms=3.8, lfo_hz=2.4, depth_ms=2.2, feedback=0.65, wet=0.55)
    wet_mix = rhythmic_gate(
        wet_mix, SR, t_start=25.5 * BAR, t_dur=0.5 * BAR, step_sec=STEP / 2.0, pattern=(1, 0, 1, 0, 1, 1, 0, 1)
    )
    wet_mix = granular_freeze_cloud(
        wet_mix, SR, t_start=26.5 * BAR, t_dur=0.75 * BAR, grain_ms=42.0, density=5, shimmer_oct_prob=0.5, wet=0.85, seed=202
    )
    wet_mix = buffer_stutter_repeat(
        wet_mix, SR, t_start=27.25 * BAR, t_dur=0.75 * BAR, slice_sec=STEP, pitch_step_st=-0.75, ping_pong=True, accelerate=True
    )

    # Section 7 (Bars 28-32): Granular Freeze Tail -> Tape-Stop Power-Down!
    wet_mix = granular_freeze_cloud(
        wet_mix, SR, t_start=28.0 * BAR, t_dur=2.5 * BAR, grain_ms=65.0, density=4, shimmer_oct_prob=0.5, wet=0.92, seed=303
    )
    wet_mix = tape_stop(wet_mix, SR, t_start=30.5 * BAR, t_dur=1.5 * BAR, curve_exp=2.0, min_speed=0.02)

    # 3. Master Wet & Dry to identical -7.0 LUFS + export FX-Delta residual!
    print("3/4 Mastering Wet & Dry to matched -7.0 LUFS and exporting FX-Delta...")
    wet_m, rep_w = master_track_vst3(np.clip(wet_mix, -1.5, 1.5), SR, target_lufs=-7.0, ceiling_db=-0.8)
    dry_m, rep_d = master_track_vst3(np.clip(dry_mix, -1.5, 1.5), SR, target_lufs=-7.0, ceiling_db=-0.8)
    delta_fx = np.clip((wet_mix - dry_mix) * 0.85, -0.98, 0.98).astype(np.float32)

    files = [
        (wet_m, "glitch_buffer_test_wet.mp3", "320k"),
        (dry_m, "glitch_buffer_test_dry.mp3", "256k"),
        (delta_fx, "glitch_buffer_test_fx_delta.mp3", "192k"),
    ]
    for arr, fname, br in files:
        w = os.path.join(WORK_DIR, fname.replace(".mp3", ".wav"))
        m = os.path.join(OUT_DIR, fname)
        sf.write(w, np.clip(np.nan_to_num(arr), -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-i", w, "-b:a", br, m, "-loglevel", "error"], check=True)

    print(
        f"4/4 DONE in {time.time() - t0:.1f}s | Wet: {rep_w['after']['lufs']:.2f} LUFS (crest {rep_w['after']['crest_db']:.1f} dB) | "
        f"Dry: {rep_d['after']['lufs']:.2f} LUFS"
    )


if __name__ == "__main__":
    main()
