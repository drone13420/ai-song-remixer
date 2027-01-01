"""
"BUFFER OVERRIDE 0xFF VOL. 2 — EXTREME GLITCH LAB" (144 BPM, F# Minor, 32 bars / 53.3s)
=======================================================================================
Dedicated showcase for the 8 Vol. 2 advanced glitch processors in `ai_song_remixer.glitch_fx`:
  1. 0:00 (Bars  0- 4): `stutter_slice_scramble`    (Breakcore micro-slice shuffler + reverse + pitch jump)
  2. 0:07 (Bars  4- 8): `spectral_fft_freeze_smear` (FFT phase-vocoder freeze & bin-scrambled cyber shimmer)
  3. 0:13 (Bars  8-12): `vinyl_scratch_wobble`      (DJ turntable forward/backward scrub)
  4. 0:20 (Bars 12-16): `ring_mod_chirp`            (Exponential stereo carrier-sweep ring modulator)
  5. 0:27 (Bars 16-20): `karplus_metallic_resonator`(Tuned F#m9 liquid-metal chord resonator)
  6. 0:33 (Bars 20-24): `cd_skip_dropout`           (Scratched CD laser micro-skip + digital mute dropouts)
  7. 0:40 (Bars 24-28): `bouncing_ball_delay`       (Accelerating gravity bounce delay fusing into a buzz)
  8. 0:47 (Bars 28-32): `wavefold_chaos_shaper`     (Buchla West-Coast asymmetric wavefolder + finale!)
"""

import os
import subprocess
import sys
import time
import numpy as np
import soundfile as sf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.glitch_fx import (
    bouncing_ball_delay,
    cd_skip_dropout,
    karplus_metallic_resonator,
    ring_mod_chirp,
    spectral_fft_freeze_smear,
    stutter_slice_scramble,
    tape_stop,
    vinyl_scratch_wobble,
    wavefold_chaos_shaper,
)
from ai_song_remixer.mastering import master_track_vst3

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
DRY_WAV = os.environ.get(
    "AI_REMIXER_GLITCH_DRY_WAV",
    os.path.join(OUT_DIR, "scratch", "glitch_test", "glitch_buffer_test_dry.wav"),
)
WORK_DIR = os.path.join(OUT_DIR, "scratch", "glitch_vol2")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
BPM = 144.0
BEAT = 60.0 / BPM           # 0.416667 s
BAR = BEAT * 4.0            # 1.666667 s
STEP = BEAT / 4.0           # 0.104167 s


def main():
    t0 = time.time()
    print("=== Rendering BUFFER OVERRIDE 0xFF VOL. 2 — 8 New Extreme Glitch Effects ===")

    if not os.path.exists(DRY_WAV):
        raise FileNotFoundError(
            f"Dry backing WAV not found at {DRY_WAV}. Run render_glitch_buffer_test.py first."
        )

    dry, sr = sf.read(DRY_WAV, dtype="float32")
    assert sr == SR
    if dry.ndim == 1:
        dry = np.stack([dry, dry], axis=1)

    wet = dry.copy()

    # 1. Bars 0-4 (0:00-0:06.7): Breakcore Beat-Slicer Matrix Shuffler
    wet = stutter_slice_scramble(
        wet, SR, t_start=1.5 * BAR, t_dur=2.5 * BAR, slice_sec=STEP, reverse_prob=0.40, pitch_jump_prob=0.35, seed=77
    )

    # 2. Bars 4-8 (0:06.7-0:13.3): Phase-Vocoder FFT Spectral Freeze & Bin-Scrambled Cyber Shimmer
    wet = spectral_fft_freeze_smear(
        wet, SR, t_start=4.5 * BAR, t_dur=1.75 * BAR, n_fft=2048, hop=512, bin_scramble=0, wet=0.88, seed=88
    )
    wet = spectral_fft_freeze_smear(
        wet, SR, t_start=6.25 * BAR, t_dur=1.75 * BAR, n_fft=2048, hop=512, bin_scramble=10, wet=0.88, seed=89
    )

    # 3. Bars 8-12 (0:13.3-0:20.0): DJ Turntable Vinyl Scratch Wobble
    wet = vinyl_scratch_wobble(wet, SR, t_start=8.5 * BAR, t_dur=1.5 * BAR, cycles=3.5, depth_sec=0.14)
    wet = vinyl_scratch_wobble(wet, SR, t_start=10.5 * BAR, t_dur=1.5 * BAR, cycles=5.5, depth_sec=0.09)

    # 4. Bars 12-16 (0:20.0-0:26.7): Exponential Stereo Ring-Mod Chirp (Up-sweep then Down-sweep!)
    wet = ring_mod_chirp(wet, SR, t_start=12.5 * BAR, t_dur=1.75 * BAR, f_start=90.0, f_end=2600.0, stereo_detune_hz=11.0, wet=0.85)
    wet = ring_mod_chirp(wet, SR, t_start=14.25 * BAR, t_dur=1.75 * BAR, f_start=2600.0, f_end=110.0, stereo_detune_hz=14.0, wet=0.85)

    # 5. Bars 16-20 (0:26.7-0:33.3): Tuned F#m9 -> DMaj9 Liquid-Metal Karplus Chord Resonator!
    wet = karplus_metallic_resonator(wet, SR, t_start=16.0 * BAR, t_dur=2.0 * BAR, midi_chord=(54, 61, 69, 76), feedback=0.82, wet=0.72)
    wet = karplus_metallic_resonator(wet, SR, t_start=18.0 * BAR, t_dur=2.0 * BAR, midi_chord=(50, 57, 66, 73), feedback=0.82, wet=0.72)

    # 6. Bars 20-24 (0:33.3-0:40.0): Scratched CD Optical Laser Skip + Digital Mute Dropouts!
    wet = cd_skip_dropout(wet, SR, t_start=20.5 * BAR, t_dur=1.5 * BAR, skip_ms=26.0, dropout_prob=0.28, seed=99)
    wet = cd_skip_dropout(wet, SR, t_start=22.25 * BAR, t_dur=1.75 * BAR, skip_ms=19.0, dropout_prob=0.36, seed=100)

    # 7. Bars 24-28 (0:40.0-0:46.7): Accelerating Bouncing-Ball Gravity Echo!
    wet = bouncing_ball_delay(wet, SR, t_start=24.0 * BAR, t_dur=2.0 * BAR, initial_delay_sec=0.26, shrink_ratio=0.72, n_bounces=16, decay=0.88, wet=0.90)
    wet = bouncing_ball_delay(wet, SR, t_start=26.0 * BAR, t_dur=2.0 * BAR, initial_delay_sec=0.20, shrink_ratio=0.68, n_bounces=18, decay=0.88, wet=0.92)

    # 8. Bars 28-32 (0:46.7-0:53.3): Buchla Wavefolder Chaos -> Scramble + Power-Down Finale!
    wet = wavefold_chaos_shaper(wet, SR, t_start=28.0 * BAR, t_dur=2.5 * BAR, drive=4.2, wet=0.86)
    wet = stutter_slice_scramble(wet, SR, t_start=29.5 * BAR, t_dur=1.0 * BAR, slice_sec=STEP / 2.0, reverse_prob=0.5, pitch_jump_prob=0.5, seed=202)
    wet = tape_stop(wet, SR, t_start=30.5 * BAR, t_dur=1.5 * BAR, curve_exp=2.2, min_speed=0.02)

    # Master Wet to -7.0 LUFS + export FX Delta
    wet_m, rep_w = master_track_vst3(np.clip(wet, -1.5, 1.5), SR, target_lufs=-7.0, ceiling_db=-0.8)
    delta_fx = np.clip((wet - dry) * 0.85, -0.98, 0.98).astype(np.float32)

    for arr, fname, br in [
        (wet_m, "glitch_lab_vol2_wet.mp3", "320k"),
        (delta_fx, "glitch_lab_vol2_fx_delta.mp3", "192k"),
    ]:
        w = os.path.join(WORK_DIR, fname.replace(".mp3", ".wav"))
        m = os.path.join(OUT_DIR, fname)
        sf.write(w, np.clip(np.nan_to_num(arr), -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-i", w, "-b:a", br, m, "-loglevel", "error"], check=True)

    print(f"DONE in {time.time() - t0:.1f}s | Vol. 2 Wet: {rep_w['after']['lufs']:.2f} LUFS (crest {rep_w['after']['crest_db']:.1f} dB)")


if __name__ == "__main__":
    main()
