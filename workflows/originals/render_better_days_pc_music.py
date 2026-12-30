"""
"BETTER DAYS (PC Music / Hyperpop Edit)" — 157.14 BPM, Eb Major
===============================================================
Original PC Music / Hyperpop / Bubblegum Bass production featuring real sung vocal
samples from Internet Archive (`femaleacapellavocals / Better Days 140bpm`):
  - Exact +2.00 st varispeed (`140 * 2^(2/12) = 157.143 BPM`, 0 ms drift!)
  - WORLD 100% Hard `Eb Major` Auto-Tune + `+1.24x` bright PC Music Formant Shift
    so every sung phrase locks 0.0 cents into our `Cm9 -> Abmaj7 -> Ebmaj9 -> Bb6/9` harmony!
  - Rapid staccato vocal chop stutters sliced from "Better days!" & "Oh!"
  - 4× Real Vital (`vitalium.vst3`) PC Music patches:
      * `vital_sparkle_bells`  — +24 st toy-box arpeggios
      * `vital_pc_supersaw`    — 20-voice OTT "wall of plastic" chords
      * `vital_bubblegum_donk` — High-resonance rubbery latex-snap bass
      * `vital_rave_screech`   — Portamento hyperpop rave lead
  - Real VST3 Vocal FX (`ZamDelay.vst3` + `DragonflyPlateReverb.vst3`) & 6-stage VST3 Master

Structure (68 bars @ 157.14 BPM = 103.85s / 1:44):
  0-8 Intro (Vox Verse + Bells) -> 8-16 Build 1 (Vox + Snare Roll + Tape-Stop) ->
  16-32 Drop 1 ("Better Days!" Hook + Bubblegum Donk) -> 32-40 Glossy Break ->
  40-48 Build 2 -> 48-64 Final Drop (Full Wall-of-Plastic + Rave Screech) -> 64-68 Bitcrushed Outro
"""

import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import pyworld
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import (
    master_track_vst3,
    process_vocal_fx_vst3,
)
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb
import render_maximalist_remix as rmr

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "sugar_glitch_samples")
PC_SAMP = os.path.join(ART_DIR, "scratch", "pc_music_samples")

SR = 44100
SRC_BPM = 140.0
SPEED = 2.0 ** (2.0 / 12.0)        # Exact +2.00 st varispeed = 1.12246205x
BPM = SRC_BPM * SPEED              # 157.144687 BPM
BEAT = 60.0 / BPM                  # 0.381814 s
BAR = BEAT * 4.0                   # 1.527255 s
STEP = BEAT / 4.0                  # 0.095453 s
N_BARS = 68
TOTAL_DUR = N_BARS * BAR           # 103.85 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

# Eb Major / C Minor pitch classes: C(0), D(2), Eb(3), F(5), G(7), Ab(8), Bb(10)
EB_MAJOR_PCS = {0, 2, 3, 5, 7, 8, 10}

rng = np.random.default_rng(157)


def varispeed_clip(wav_path: str, t0_src: float, dur_src: float) -> np.ndarray:
    """Exact +2.00 st varispeed resample (140 -> 157.14 BPM, 0 ms WSOLA latency/drift)."""
    new_rate = int(round(SR * SPEED))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp = tf.name
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{t0_src:.4f}", "-i", wav_path, "-t", f"{dur_src:.4f}",
                "-af", f"asetrate={new_rate},aresample={SR}", tmp,
            ],
            check=True,
        )
        audio, _ = sf.read(tmp, dtype="float32")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


def pc_music_autotune_formant(mono: np.ndarray, formant_ratio: float = 1.24) -> np.ndarray:
    """
    WORLD Hard 100% Eb Major Auto-Tune + bright PC Music Formant Shift (`formant_ratio > 1.0`).
    Locks every voiced frame 0.0 cents to Eb Major while adding glossy hyperpop vocal sheen!
    """
    x = mono.astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=5.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    sp = pyworld.cheaptrick(x, f0, t, SR)
    ap = pyworld.d4c(x, f0, t, SR)

    f0_snap = np.zeros_like(f0)
    for i, hz in enumerate(f0):
        if hz > 80.0:
            m = 69.0 + 12.0 * np.log2(hz / 440.0)
            best_m = min((round(m) + d for d in range(-2, 3) if (round(m) + d) % 12 in EB_MAJOR_PCS), key=lambda c: abs(c - m))
            f0_snap[i] = 440.0 * (2.0 ** ((best_m - 69.0) / 12.0))

    n_bins = sp.shape[1]
    old_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(old_idx / formant_ratio, 0, n_bins - 1)
    sp_new = np.empty_like(sp)
    for i in range(sp.shape[0]):
        sp_new[i] = np.interp(src_idx, old_idx, sp[i])

    y = pyworld.synthesize(f0_snap, sp_new, ap, SR, frame_period=5.0).astype(np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    hp = butter(2, 180.0, btype="highpass", fs=SR, output="sos")
    y = sosfiltfilt(hp, y).astype(np.float32)
    fade = min(len(y) // 8, int(0.015 * SR))
    if fade > 0:
        y[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return mb.norm_rms(y, -11.5)


def main():
    t0 = time.time()
    print(f'Building "BETTER DAYS (PC Music Edit)" ({BPM:.2f} BPM, Eb Major, {N_BARS} bars)...')

    # 1. Slice ALL vocal phrases on exact integer 140 BPM bar boundaries (1 bar = 1.7142857s)
    # so 100% of sections lock strictly to the 157.14 BPM grid!
    print("1. Processing real Better Days vocal samples on exact 140 BPM bar boundaries...")
    bd_wav = os.path.join(SAMP_DIR, "better_days.wav")
    src_bar = (60.0 / SRC_BPM) * 4.0  # 1.7142857 s

    vox_verse1 = pc_music_autotune_formant(varispeed_clip(bd_wav, 1 * src_bar,  8 * src_bar), formant_ratio=1.24)
    vox_chorus = pc_music_autotune_formant(varispeed_clip(bd_wav, 22 * src_bar, 8 * src_bar), formant_ratio=1.26)
    vox_hook2  = pc_music_autotune_formant(varispeed_clip(bd_wav, 46 * src_bar, 8 * src_bar), formant_ratio=1.28)
    vox_break  = pc_music_autotune_formant(varispeed_clip(bd_wav, 62 * src_bar, 8 * src_bar), formant_ratio=1.24)

    # Slice 4 crisp staccato vocal stutter hits from "Better days!" for hyperpop glitch chops!
    chop_src = vox_hook2
    chop_len = int(0.14 * SR)
    stutter_chops = []
    for offset_s in (0.15, 0.55, 1.05, 1.55):
        s0 = int(offset_s * SR)
        seg = chop_src[s0 : s0 + chop_len].copy()
        f = int(0.01 * SR)
        seg[:f] *= np.linspace(0.0, 1.0, f)
        seg[-int(0.03 * SR):] *= np.linspace(1.0, 0.0, int(0.03 * SR))
        stutter_chops.append(mb.norm_rms(seg, -11.0))

    # Glossy WindChimeCellPhoneAlert transition sample
    chime_raw, _ = sf.read(os.path.join(PC_SAMP, "WindChimeCellPhoneAlert.wav"), dtype="float32")
    chime_pk = int(np.argmax(np.abs(chime_raw.mean(axis=1)) > 0.05))
    chime_fx = mb.norm_rms(chime_raw[chime_pk : chime_pk + int(1.3 * SR)].copy(), -14.0)
    chime_fx[-int(0.15 * SR):] *= np.linspace(1.0, 0.0, int(0.15 * SR), dtype=np.float32)[:, None]

    print(f"   Vocal samples bar-locked, tuned & formant-shifted in {time.time() - t0:.1f}s")

    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick_pop = rmr.synth_clipped_kick(0.26, punch_hz=220, sub_hz=48.99, drive=4.5, hardcore=False)
    kick_hc = rmr.synth_clipped_kick(0.30, punch_hz=255, sub_hz=48.99, drive=5.8, hardcore=True)
    snare_met = rmr.synth_metallic_snare(0.18, comb_hz=430.0, snap=1.3)
    snare_tight = rmr.synth_metallic_snare(0.11, comb_hz=680.0, snap=1.5)
    pipe_hi = rmr.synth_pipe_clang(75, 0.28)
    pipe_lo = rmr.synth_pipe_clang(63, 0.30)
    hat_c = patch_metallic_909_hat(0.036, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.13, open_hat=True, rng=rng)

    # Euphoric Eb Major / C Minor PC Music 4-bar chord progression:
    # Bar 0: Cm9 | Bar 1: Abmaj7 | Bar 2: Ebmaj9 | Bar 3: Bb6/9
    bass_roots = [36, 44, 39, 46]  # C2, Ab2, Eb2, Bb2
    saw_chords = [
        [48, 51, 55, 58, 62],      # Cm9
        [44, 48, 51, 55, 58],      # Abmaj7/9
        [51, 55, 58, 62, 65],      # Ebmaj9
        [46, 50, 53, 55, 60],      # Bb6/9
    ]
    bell_arps = [
        [72, 75, 79, 82, 79, 75, 72, 79],
        [68, 72, 75, 79, 75, 72, 68, 75],
        [75, 79, 82, 86, 82, 79, 75, 82],
        [70, 74, 77, 82, 84, 82, 77, 74],
    ]
    screech_hooks = [
        [(0, 72, 1.5), (3, 75, 1.5), (6, 79, 1.8), (10, 82, 1.8), (14, 79, 1.5)],
        [(0, 80, 1.5), (3, 79, 1.5), (6, 75, 1.8), (10, 72, 1.5), (14, 75, 1.5)],
        [(0, 75, 1.5), (3, 79, 1.5), (6, 82, 1.8), (10, 87, 1.8), (14, 82, 1.5)],
        [(0, 82, 1.5), (3, 84, 1.5), (6, 87, 1.6), (10, 84, 1.5), (13, 82, 1.2), (15, 79, 1.0)],
    ]

    # Place EVERY vocal phrase on exact integer 8-bar boundaries!
    mb.add_stereo(vox_bus, vox_verse1, int(round(0.0 * BAR * SR)),  gain=0.95)  # Bars 0-8 (exact bar-locked!)
    mb.add_stereo(vox_bus, vox_chorus, int(round(16.0 * BAR * SR)), gain=1.05)  # Bars 16-24 (Drop 1a)
    mb.add_stereo(vox_bus, vox_hook2,  int(round(24.0 * BAR * SR)), gain=1.05)  # Bars 24-32 (Drop 1b)
    mb.add_stereo(vox_bus, vox_break,  int(round(32.0 * BAR * SR)), gain=0.95)  # Bars 32-40 (Glossy Break)
    mb.add_stereo(vox_bus, vox_chorus, int(round(48.0 * BAR * SR)), gain=1.08)  # Bars 48-56 (Final Drop a)
    mb.add_stereo(vox_bus, vox_hook2,  int(round(56.0 * BAR * SR)), gain=1.10)  # Bars 56-64 (Final Drop b)

    mb.add_stereo(fx_bus, chime_fx, int(0.05 * SR), gain=0.80)
    mb.add_stereo(fx_bus, chime_fx, int(round(32.0 * BAR * SR)), gain=0.75)
    mb.add_stereo(fx_bus, chime_fx, int(round(66.2 * BAR * SR)), gain=0.85)

    bell_notes, saw_notes, donk_notes, screech_notes = [], [], [], []

    print("2. Arranging 68 bars with 4 Vital VST3 patches + vocal stutters...")
    for bar in range(N_BARS):
        t_bar = bar * BAR
        b0 = int(round(t_bar * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        # 0-8: Intro
        if bar < 8:
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.2, bell_arps[c_idx][k], 90))
            if bar >= 4:
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.90, m, 76 + (bar - 4) * 6))
                mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(12 * STEP * SR)), gain=0.45, pan=0.45)

        # 8-16: Build 1
        elif bar < 16:
            prog = (bar - 8) / 8.0
            is_last = bar == 15
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * (0.55 if is_last else 0.92), m, int(86 + 28 * prog)))
            for s in (0, 4, 8, 12):
                if is_last and s >= 8:
                    continue
                donk_notes.append((t_bar + s * STEP, STEP * 1.4, root + (12 if s == 12 else 0), int(96 + 22 * prog)))
            div = 4 if bar < 11 else (8 if bar < 14 else 16)
            for k in range(div):
                if is_last and k >= int(div * 0.62):
                    continue
                mb.add_stereo(drums_bus, snare_met if k % 2 == 0 else snare_tight, b0 + int(round((k / div) * BAR * SR)), gain=0.42 + 0.50 * prog)
            # Rhythmic "Better days" stutter pops during Build 1!
            if bar >= 12 and not is_last:
                for s in (0, 4, 8, 12):
                    mb.add_stereo(vox_bus, stutter_chops[(s // 4) % 4], b0 + int(round(s * STEP * SR)), gain=0.72, pan=-0.5 if s % 8 == 0 else 0.5)
            if bar == 8:
                n_r = int(round(7.4 * BAR * SR))
                t_r = np.linspace(0.0, 1.0, n_r)
                f_sw = 250.0 * (2.0 ** (t_r * 3.4))
                mb.add_stereo(fx_bus, (np.sin(2 * np.pi * np.cumsum(f_sw) / SR) * (t_r ** 1.8) * 0.30).astype(np.float32), b0, gain=0.75)

        # 16-32: Drop 1
        elif bar < 32:
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.94, m, 114))
            for k in (0, 4, 8, 12):
                bell_notes.append((t_bar + k * STEP, STEP * 1.1, bell_arps[c_idx][(k // 2) % 8], 94))
            k_steps = (0, 4, 8, 12) if bar >= 24 else (0, 6, 10)
            for s in k_steps:
                mb.add_stereo(drums_bus, kick_pop, b0 + int(round(s * STEP * SR)), gain=1.05)
            for beat in (1, 3):
                mb.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.96)
            mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(6 * STEP * SR)), gain=0.58, pan=0.55)
            if c_idx == 3:
                mb.add_stereo(drums_bus, pipe_lo, b0 + int(round(14 * STEP * SR)), gain=0.66, pan=-0.55)
            for s in range(16):
                if s % 2 == 0:
                    mb.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.40, pan=0.4 if s % 4 == 0 else -0.4)
                if s == 14:
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round(s * STEP * SR)), gain=0.48, pan=-0.5)
            for s, oct_a in [(0, 0), (2, 12), (6, 0), (8, 0), (10, 12), (14, 7 if c_idx == 3 else 0)]:
                donk_notes.append((t_bar + s * STEP, STEP * 1.6, root + oct_a, 114))
            # Off-beat vocal stutter accents panned wide behind the main sung hook!
            if bar % 2 == 1:
                mb.add_stereo(vox_bus, stutter_chops[c_idx % 4], b0 + int(round(12 * STEP * SR)), gain=0.65, pan=0.65)
                mb.add_stereo(vox_bus, stutter_chops[(c_idx + 1) % 4], b0 + int(round(14 * STEP * SR)), gain=0.65, pan=-0.65)

        # 32-40: Glossy Break
        elif bar < 40:
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BEAT * 1.8, m, 86))
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, bell_arps[c_idx][k], 96))
            mb.add_stereo(drums_bus, kick_pop, b0, gain=0.90)
            mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(2 * BEAT * SR)), gain=0.68, pan=0.45)
            for s, oct_a in [(0, 0), (3, 12), (6, 7), (10, 0), (13, 12)]:
                donk_notes.append((t_bar + s * STEP, STEP * 1.8, root + oct_a, 100))

        # 40-48: Build 2
        elif bar < 48:
            prog = (bar - 40) / 8.0
            is_last = bar == 47
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * (0.50 if is_last else 0.94), m, int(92 + 30 * prog)))
            div = 8 if bar < 43 else (16 if bar < 46 else 32)
            for k in range(div):
                if is_last and k >= int(div * 0.55):
                    continue
                st = b0 + int(round((k / div) * BAR * SR))
                mb.add_stereo(drums_bus, snare_tight, st, gain=0.45 + 0.50 * prog)
                if k % 2 == 0:
                    mb.add_stereo(vox_bus, stutter_chops[k % 4][: int(0.065 * SR)], st, gain=0.72, pan=-0.5 if k % 4 == 0 else 0.5)
            if bar == 40:
                n_r = int(round(7.3 * BAR * SR))
                t_r = np.linspace(0.0, 1.0, n_r)
                f_sw = 240.0 * (2.0 ** (t_r * 3.8))
                mb.add_stereo(fx_bus, (np.sin(2 * np.pi * np.cumsum(f_sw) / SR) * (t_r ** 1.7) * 0.34).astype(np.float32), b0, gain=0.80)

        # 48-64: Final Drop
        elif bar < 64:
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.94, m, 122))
            for k in (0, 2, 4, 6, 8, 10, 12, 14):
                bell_notes.append((t_bar + k * STEP, STEP * 1.0, bell_arps[c_idx][(k // 2) % 8], 96))
            for s in (0, 4, 8, 12):
                mb.add_stereo(drums_bus, kick_hc if s in (0, 8) else kick_pop, b0 + int(round(s * STEP * SR)), gain=1.10)
            for beat in (1, 3):
                mb.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=1.0)
            mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(6 * STEP * SR)), gain=0.65, pan=0.55)
            mb.add_stereo(drums_bus, pipe_lo, b0 + int(round(14 * STEP * SR)), gain=0.65, pan=-0.55)
            for s in range(16):
                st = b0 + int(round(s * STEP * SR))
                mb.add_stereo(drums_bus, hat_c, st, gain=0.42, pan=0.45 if s % 2 == 0 else -0.45)
                if s in (6, 7, 13, 14, 15):
                    mb.add_stereo(drums_bus, hat_c, st + int(round(STEP * 0.5 * SR)), gain=0.38, pan=-0.5 if s % 2 == 0 else 0.5)
            for s, oct_a in [(0, 0), (2, 12), (6, 0), (8, 0), (10, 12), (14, 12 if c_idx == 3 else 7)]:
                donk_notes.append((t_bar + s * STEP, STEP * 1.5, root + oct_a, 122))
            for st_idx, m_note, d_steps in screech_hooks[c_idx]:
                screech_notes.append((t_bar + st_idx * STEP, d_steps * STEP, m_note, 110))

        # 64-68: Outro
        else:
            if bar == 66:
                bell_notes.append((t_bar + 0.5 * BEAT, 1.2, 87, 95))

    print("3. Rendering 4 real Vital (vitalium.vst3) PC Music layers...")
    t_v = time.time()
    v_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_saw = render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_donk = render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_screech = render_vital_track("vital_rave_screech", screech_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    print(f"   All 4 Vital VST3 layers rendered in {time.time() - t_v:.1f}s!")

    hp_syn = butter(2, 220, btype="highpass", fs=SR, output="sos")
    for bus in (v_saw, v_bells, v_screech):
        bus[:, 0] = sosfiltfilt(hp_syn, bus[:, 0])
        bus[:, 1] = sosfiltfilt(hp_syn, bus[:, 1])

    # Tape-stops + dead-air pre-drop silences at Bar 15 & Bar 47
    for pb_bar in (15, 47):
        ts0 = int(round((pb_bar + 0.45) * BAR * SR))
        ts1 = int(round((pb_bar + 0.78) * BAR * SR))
        sil_end = int(round((pb_bar + 1.0) * BAR * SR))
        for bus in (drums_bus, v_saw, v_donk, v_bells, v_screech, vox_bus):
            bus[ts0:ts1] = rmr.apply_tape_stop(bus[ts0:ts1])
            bus[ts1:sil_end] = 0.0

    # Bitcrushed buffer-override stutters every 4th bar in drops
    for bar in [19, 23, 27, 31, 51, 55, 59, 63]:
        b0 = int(round(bar * BAR * SR))
        gs = b0 + int(round(13 * STEP * SR))
        sl_len = int(round(STEP * 0.5 * SR))
        sl_v = vox_bus[gs : gs + sl_len].copy()
        sl_s = v_saw[gs : gs + sl_len].copy()
        for rep in range(5):
            p = gs + rep * sl_len
            if p + sl_len < TOTAL_LEN:
                vox_bus[p : p + sl_len] = rmr.apply_bitcrush(sl_v, bits=5, downsample=8)
                v_saw[p : p + sl_len] = rmr.apply_bitcrush(sl_s, bits=5, downsample=7)

    # Outro bitcrushed decay & abrupt digital cut
    o0 = int(round(64.0 * BAR * SR))
    o_cut = int(round(66.0 * BAR * SR))
    b63_0 = int(round(63.0 * BAR * SR))
    for bus in (drums_bus, v_donk, v_saw, v_screech, vox_bus):
        src_bar = bus[b63_0:o0].copy()
        decay_len = o_cut - o0
        tiled = np.tile(src_bar, (3, 1))[:decay_len]
        n_seg = 10
        seg_sz = decay_len // n_seg
        for i in range(n_seg):
            a, b = i * seg_sz, (i + 1) * seg_sz if i < n_seg - 1 else decay_len
            tiled[a:b] = rmr.apply_bitcrush(tiled[a:b], bits=max(2, 7 - i // 2), downsample=4 + i * 2) * max(0.08, 1.0 - i / n_seg * 0.88)
        bus[o0:o_cut] = tiled
        bus[o_cut:] = 0.0

    # Sidechain pumping on supersaws, screech & gentle 24% pump on vocals so everything breathes together!
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in list(range(16, 32)) + list(range(48, 64)):
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
            sc_env[s0:s1] = 1.0 - 0.80 * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 6.0)

    v_saw *= (0.18 + 0.82 * sc_env)[:, None]
    v_screech *= (0.26 + 0.74 * sc_env)[:, None]

    # Dynamic vocal-pocket ducking: smoothly carve 600 Hz - 4.2 kHz in v_saw & v_screech whenever vocal is active!
    vox_abs = np.abs(vox_bus.mean(axis=1))
    lp_env = butter(2, 6.0, btype="lowpass", fs=SR, output="sos")
    vox_env = np.clip(sosfiltfilt(lp_env, vox_abs) * 5.0, 0.0, 1.0).astype(np.float32)
    bp_pkt = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    for bus, depth in [(v_saw, 0.75), (v_screech, 0.80)]:
        for ch in (0, 1):
            pkt = sosfiltfilt(bp_pkt, bus[:, ch]).astype(np.float32)
            bus[:, ch] -= (depth * vox_env) * pkt

    # 4. Real VST3 Vocal FX + Crisp Presence Lift + Shared Music+Vocal Glue + 6-Stage VST3 Master!
    print("4. Applying VST3 Vocal FX (ZamDelay + DragonflyPlate), +4 dB Upfront Vocal Balance & 6-Stage Master...")
    import pedalboard as pb
    vox_fx = process_vocal_fx_vst3(vox_bus, sr=SR, bpm=BPM)
    vox_polish = pb.Pedalboard([
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=2.8, q=1.1),
        pb.HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=2.0),
    ])
    vox_fx = vox_polish(vox_fx.T.astype(np.float32), SR).T.astype(np.float32)
    # Subtle 12% kick sidechain on vox_fx during drops so consonants stay razor clear
    vox_fx *= (0.88 + 0.12 * sc_env)[:, None]
    for pb_bar in (15, 47):
        vox_fx[int(round((pb_bar + 0.78) * BAR * SR)) : int(round((pb_bar + 1.0) * BAR * SR))] = 0.0
    vox_fx[o_cut:] = 0.0

    # Glue synths + upfront vocals together through a gentle bus compressor
    music_vox_bus = (
        mb.norm_rms(v_saw, -17.6)
        + mb.norm_rms(vox_fx, -10.2)   # +4.0 dB upfront lead vocal!
        + mb.norm_rms(v_screech, -19.2)
        + mb.norm_rms(v_bells, -18.8)
    )
    glue = pb.Pedalboard([pb.Compressor(threshold_db=-14.0, ratio=2.0, attack_ms=18.0, release_ms=85.0)])
    music_vox_bus = glue(music_vox_bus.T.astype(np.float32), SR).T.astype(np.float32)

    mix_sum = (
        mb.norm_rms(drums_bus, -15.0)
        + mb.norm_rms(v_donk, -15.2)
        + music_vox_bus
        + mb.norm_rms(fx_bus, -21.2)
    )

    mastered, report = master_track_vst3(mix_sum, sr=SR, target_lufs=-7.5, ceiling_db=-1.0)
    mastered[-int(0.15 * SR):] *= np.linspace(1.0, 0.0, int(0.15 * SR), dtype=np.float32)[:, None]

    out_mp3 = os.path.join(ART_DIR, "better_days_pc_music_v3.mp3")
    sf.write(out_mp3, mastered, SR, format="MP3", compression_level=0.8)
    print(f'\nSaved "BETTER DAYS v3 (Upfront Vocals)": {out_mp3} ({TOTAL_DUR:.1f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time() - t0:.1f}s')
    print("Master metrics:", report["after"])


if __name__ == "__main__":
    main()
