"""
"PLASTIC CANDY" — 100% Original PC Music / Hyperpop / Bubblegum Bass (158 BPM, F# Major)
========================================================================================
Combines real audio samples with 4 dedicated PC Music real **Vital (`vitalium.vst3`)** patches:
  - Real Audio Samples:
      * Internet Archive `WindChimeCellPhoneAlert.wav` (glossy notification/chime transitions)
      * Crystalline WORLD formant-shifted (+1.36x, 0.0-cent F# Major tuned) soprano vocal chops
        sliced from dry vocal stems into wordless staccato melodic hooks & rapid stutters
  - 4× Real Vital (`vitalium.vst3`) Patches:
      * `vital_sparkle_bells`  — +24 st toy-box crystal bell arpeggios
      * `vital_pc_supersaw`    — 20-voice OTT "wall of plastic" supersaw chord stacks
      * `vital_bubblegum_donk` — Resonant, rubbery latex-snap bubblegum bass
      * `vital_rave_screech`   — High-resonance portamento hyperpop rave lead
  - SOPHIE / PC Music Production:
      * Hollow metallic pipe clangs, clipped kicks, metallic snares, frantic trap hats
      * Bitcrushed buffer-override stutters, tape-stops, dead-air pre-drops, abrupt digital cut
      * Real VST3 FX (`ZamDelay`, `DragonflyPlate`) + 6-stage VST3 Studio Mastering Chain

Structure (68 bars @ 158 BPM = 103.3s / 1:43):
  0-8 Intro -> 8-16 Build 1 -> 16-32 Drop 1 -> 32-40 Glossy Break ->
  40-48 Build 2 -> 48-64 Final Drop -> 64-68 Bitcrushed Outro & Digital Cut
"""

import os
import sys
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
from ai_song_remixer.synth import midi_hz, patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb
import render_maximalist_remix as rmr

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
MAY_DIR = os.path.join(ART_DIR, "scratch", "mayday_stems")
PC_SAMP = os.path.join(ART_DIR, "scratch", "pc_music_samples")

SR = 44100
BPM = 158.0
BEAT = 60.0 / BPM          # 0.379747 s
BAR = BEAT * 4.0           # 1.518987 s
STEP = BEAT / 4.0          # 0.094937 s
N_BARS = 68
TOTAL_DUR = N_BARS * BAR   # 103.29 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(158)


def hard_tune_soprano_chop(mono: np.ndarray, target_midi: float, formant_ratio: float = 1.36) -> np.ndarray:
    """0.0-cent WORLD hard-tuned & bright formant-shifted crystalline PC Music soprano vocal chop."""
    x = mono.astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=5.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    sp = pyworld.cheaptrick(x, f0, t, SR)
    ap = pyworld.d4c(x, f0, t, SR)
    target_hz = midi_hz(target_midi)
    f0_new = np.where(f0 > 60.0, target_hz, 0.0)
    n_bins = sp.shape[1]
    old_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(old_idx / formant_ratio, 0, n_bins - 1)
    sp_new = np.empty_like(sp)
    for i in range(sp.shape[0]):
        sp_new[i] = np.interp(src_idx, old_idx, sp[i])
    y = pyworld.synthesize(f0_new, sp_new, ap, SR, frame_period=5.0).astype(np.float32)
    y = y[: int(0.155 * SR)]
    fade_in = int(0.008 * SR)
    fade_out = int(0.032 * SR)
    y[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    y[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    return mb.norm_rms(y, -11.5)


def build_pc_soprano_chops() -> dict[str, np.ndarray]:
    adlib, _ = sf.read(os.path.join(MAY_DIR, "VOX_ADLIB_STEM_PM.wav"), dtype="float32")
    hook, _ = sf.read(os.path.join(MAY_DIR, "VOX_HOOK_LEAD_STEM_PM.wav"), dtype="float32")
    a_mono = adlib.mean(axis=1)
    h_mono = hook.mean(axis=1)

    def peak_slice(mono, t_lo, t_hi, dur_s=0.22):
        seg = mono[int(t_lo * SR) : int(t_hi * SR)]
        win = int(dur_s * SR)
        idx = int(np.argmax(np.convolve(seg ** 2, np.ones(win), mode="valid")))
        return seg[idx : idx + win].copy()

    v1 = peak_slice(a_mono, 76.0, 78.5)
    v2 = peak_slice(a_mono, 204.0, 206.5)
    v3 = peak_slice(h_mono, 128.0, 130.5)

    # Pure F# Major pentatonic/diatonic soprano palette (0.0 cents exact!)
    chops = {}
    for name, src_v, m, fr in [
        ("F#5", v3, 78, 1.33),
        ("G#5", v1, 80, 1.34),
        ("A#5", v2, 82, 1.35),
        ("B5",  v3, 83, 1.35),
        ("C#6", v1, 85, 1.36),
        ("D#6", v2, 87, 1.37),
        ("F#6", v3, 90, 1.38),
        ("G#6", v1, 92, 1.40),
    ]:
        chops[name] = hard_tune_soprano_chop(src_v, m, formant_ratio=fr)
    return chops


def main():
    t0 = time.time()
    print('Building Original PC Music / Hyperpop Track: "PLASTIC CANDY" (158 BPM, F# Major, 68 bars)...')

    print("1. Extracting real audio samples (WindChimeCellPhoneAlert + WORLD formant-shifted soprano chops)...")
    chops = build_pc_soprano_chops()

    chime_raw, _ = sf.read(os.path.join(PC_SAMP, "WindChimeCellPhoneAlert.wav"), dtype="float32")
    chime_peak = int(np.argmax(np.abs(chime_raw.mean(axis=1)) > 0.05))
    chime_fx = chime_raw[chime_peak : chime_peak + int(1.4 * SR)].copy()
    chime_fx = mb.norm_rms(chime_fx, -13.5)
    chime_fx[-int(0.15 * SR):] *= np.linspace(1.0, 0.0, int(0.15 * SR), dtype=np.float32)[:, None]

    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick_pop = rmr.synth_clipped_kick(0.26, punch_hz=220, sub_hz=46.25, drive=4.5, hardcore=False)
    kick_hc = rmr.synth_clipped_kick(0.30, punch_hz=255, sub_hz=46.25, drive=5.8, hardcore=True)
    snare_met = rmr.synth_metallic_snare(0.18, comb_hz=410.0, snap=1.3)
    snare_tight = rmr.synth_metallic_snare(0.11, comb_hz=660.0, snap=1.5)
    pipe_hi = rmr.synth_pipe_clang(78, 0.28)
    pipe_lo = rmr.synth_pipe_clang(66, 0.30)
    hat_c = patch_metallic_909_hat(0.036, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.13, open_hat=True, rng=rng)

    # Euphoric F# Major PC Music 4-bar chord progression:
    # Bar 0: D#m9 | Bar 1: Bmaj7 | Bar 2: F#maj9 | Bar 3: C#6/9
    bass_roots = [39, 35, 42, 37]  # D#2, B1, F#2, C#2
    saw_chords = [
        [51, 54, 58, 61, 65],      # D#m9
        [47, 51, 54, 58, 61],      # Bmaj7/9
        [54, 58, 61, 65, 68],      # F#maj9
        [49, 53, 56, 58, 63],      # C#6/9
    ]
    bell_arps = [
        [75, 78, 82, 85, 82, 78, 75, 82],
        [71, 75, 78, 82, 78, 75, 71, 78],
        [78, 82, 85, 90, 85, 82, 80, 85],
        [73, 77, 80, 85, 87, 85, 80, 77],
    ]
    chop_hooks = [
        ["D#6", "F#6", "C#6", "A#5", "D#6", "F#6", "G#6", "F#6"],
        ["B5",  "D#6", "F#6", "D#6", "C#6", "B5",  "D#6", "F#6"],
        ["F#5", "A#5", "C#6", "F#6", "C#6", "A#5", "G#5", "C#6"],
        ["C#6", "D#6", "F#6", "G#6", "F#6", "D#6", "C#6", "A#5"],
    ]
    screech_hooks = [
        [(0, 75, 1.5), (3, 78, 1.5), (6, 82, 1.8), (10, 85, 1.8), (14, 82, 1.5)],
        [(0, 83, 1.5), (3, 82, 1.5), (6, 78, 1.8), (10, 75, 1.5), (14, 78, 1.5)],
        [(0, 78, 1.5), (3, 82, 1.5), (6, 85, 1.8), (10, 90, 1.8), (14, 85, 1.5)],
        [(0, 85, 1.5), (3, 87, 1.5), (6, 90, 1.6), (10, 87, 1.5), (13, 85, 1.2), (15, 82, 1.0)],
    ]

    bell_notes, saw_notes, donk_notes, screech_notes = [], [], [], []

    # Place real WindChimeCellPhoneAlert sample at glossy transition moments!
    mb.add_stereo(fx_bus, chime_fx, int(0.05 * SR), gain=0.85)
    mb.add_stereo(fx_bus, chime_fx, int(round(32.0 * BAR * SR)), gain=0.80)
    mb.add_stereo(fx_bus, chime_fx, int(round(66.2 * BAR * SR)), gain=0.90)

    print("2. Arranging 68 bars of PC Music / Bubblegum Bass...")
    for bar in range(N_BARS):
        t_bar = bar * BAR
        b0 = int(round(t_bar * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        # 0-8: Intro
        if bar < 8:
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.2, bell_arps[c_idx][k], 92))
            if bar >= 2:
                for s in (0, 3, 6, 8, 11, 14):
                    ck = chop_hooks[c_idx][(s // 2) % 8]
                    mb.add_stereo(vox_bus, chops[ck], b0 + int(round(s * STEP * SR)), gain=0.75, pan=np.sin(s * 1.3) * 0.6)
            if bar >= 4:
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.90, m, 74 + (bar - 4) * 6))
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
            for s in (0, 3, 6, 9, 12, 14):
                if is_last and s >= 10:
                    continue
                ck = chop_hooks[c_idx][(s // 2) % 8]
                mb.add_stereo(vox_bus, chops[ck], b0 + int(round(s * STEP * SR)), gain=0.78, pan=-0.45 if s % 2 == 0 else 0.45)
            if bar == 8:
                n_r = int(round(7.4 * BAR * SR))
                t_r = np.linspace(0.0, 1.0, n_r)
                f_sw = 260.0 * (2.0 ** (t_r * 3.4))
                mb.add_stereo(fx_bus, (np.sin(2 * np.pi * np.cumsum(f_sw) / SR) * (t_r ** 1.8) * 0.32).astype(np.float32), b0, gain=0.75)

        # 16-32: Drop 1 (Bubblegum Bass / PC Music)
        elif bar < 32:
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.94, m, 114))
            for k in (0, 4, 8, 12):
                bell_notes.append((t_bar + k * STEP, STEP * 1.1, bell_arps[c_idx][(k // 2) % 8], 96))

            # Bouncy 2-step / 4-on-the-floor hybrid kick + metallic snare + SOPHIE pipe clangs!
            k_steps = (0, 4, 8, 12) if bar >= 24 else (0, 6, 10)
            for s in k_steps:
                mb.add_stereo(drums_bus, kick_pop, b0 + int(round(s * STEP * SR)), gain=1.05)
            for beat in (1, 3):
                mb.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.96)
            mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(6 * STEP * SR)), gain=0.60, pan=0.55)
            if c_idx == 3:
                mb.add_stereo(drums_bus, pipe_lo, b0 + int(round(14 * STEP * SR)), gain=0.68, pan=-0.55)
            for s in range(16):
                if s % 2 == 0:
                    mb.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.40, pan=0.4 if s % 4 == 0 else -0.4)
                if s == 14:
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round(s * STEP * SR)), gain=0.48, pan=-0.5)

            # Rubbery Vital Bubblegum Donk bassline (off-beat bounces + octave hops!)
            for s, oct_a in [(0, 0), (2, 12), (6, 0), (8, 0), (10, 12), (14, 7 if c_idx == 3 else 0)]:
                donk_notes.append((t_bar + s * STEP, STEP * 1.6, root + oct_a, 114))

            # Frantic staccato soprano vocal chop hook!
            for s in (0, 2, 3, 6, 8, 10, 11, 14, 15):
                ck = chop_hooks[c_idx][(s // 2) % 8]
                seg = chops[ck][: int(0.10 * SR)] if s in (2, 11, 15) else chops[ck]
                mb.add_stereo(vox_bus, seg, b0 + int(round(s * STEP * SR)), gain=0.88, pan=np.sin(s * 1.3) * 0.5)

        # 32-40: Glossy Break (PC Music whiplash!)
        elif bar < 40:
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BEAT * 1.8, m, 88))
            for k in range(8):
                bell_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, bell_arps[c_idx][k], 98))
            # Half-time rubbery donk + sparse metallic snap
            mb.add_stereo(drums_bus, kick_pop, b0, gain=0.92)
            mb.add_stereo(drums_bus, pipe_hi, b0 + int(round(2 * BEAT * SR)), gain=0.70, pan=0.45)
            for s, oct_a in [(0, 0), (3, 12), (6, 7), (10, 0), (13, 12)]:
                donk_notes.append((t_bar + s * STEP, STEP * 1.8, root + oct_a, 102))
            for s in (0, 3, 6, 10, 12, 14):
                ck = chop_hooks[c_idx][(s // 2) % 8]
                mb.add_stereo(vox_bus, chops[ck], b0 + int(round(s * STEP * SR)), gain=0.85, pan=-0.55 if s % 4 == 0 else 0.55)

        # 40-48: Build 2 (Manic double-time risers + tape-stop!)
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
                    mb.add_stereo(vox_bus, chops["F#6" if bar >= 45 else "C#6"][: int(0.065 * SR)], st, gain=0.72)
            if bar == 40:
                n_r = int(round(7.3 * BAR * SR))
                t_r = np.linspace(0.0, 1.0, n_r)
                f_sw = 240.0 * (2.0 ** (t_r * 3.8))
                mb.add_stereo(fx_bus, (np.sin(2 * np.pi * np.cumsum(f_sw) / SR) * (t_r ** 1.7) * 0.35).astype(np.float32), b0, gain=0.80)

        # 48-64: Final Drop (Full Wall-of-Plastic Euphoria + Rave Screech Lead!)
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
                screech_notes.append((t_bar + st_idx * STEP, d_steps * STEP, m_note, 114))

            for s in (0, 2, 3, 5, 6, 8, 10, 11, 13, 14, 15):
                ck = chop_hooks[c_idx][(s // 2) % 8]
                seg = chops[ck][: int(0.09 * SR)] if s in (2, 5, 11, 13, 15) else chops[ck]
                mb.add_stereo(vox_bus, seg, b0 + int(round(s * STEP * SR)), gain=0.92, pan=np.cos(s * 1.4) * 0.55)

        # 64-68: Outro (populated below with bitcrushed decay + abrupt cut + final chime!)
        else:
            if bar == 66:
                bell_notes.append((t_bar + 0.5 * BEAT, 1.2, 90, 95))

    print("3. Rendering 4 real Vital (vitalium.vst3) PC Music patches...")
    t_v = time.time()
    v_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_saw = render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_donk = render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_screech = render_vital_track("vital_rave_screech", screech_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    print(f"   All 4 PC Music Vital VST3 layers rendered in {time.time() - t_v:.1f}s!")

    # HPF supersaws/bells/screech at 220 Hz so Vital bubblegum donk + kick hit razor clean
    hp_syn = butter(2, 220, btype="highpass", fs=SR, output="sos")
    for bus in (v_saw, v_bells, v_screech):
        bus[:, 0] = sosfiltfilt(hp_syn, bus[:, 0])
        bus[:, 1] = sosfiltfilt(hp_syn, bus[:, 1])

    # Apply signature PC Music / Hyperpop micro-edits:
    # A. Tape-stops + dead-air pre-drop silences at Bar 15 & Bar 47!
    for pb_bar in (15, 47):
        ts0 = int(round((pb_bar + 0.45) * BAR * SR))
        ts1 = int(round((pb_bar + 0.78) * BAR * SR))
        sil_end = int(round((pb_bar + 1.0) * BAR * SR))
        for bus in (drums_bus, v_saw, v_donk, v_bells, v_screech, vox_bus):
            bus[ts0:ts1] = rmr.apply_tape_stop(bus[ts0:ts1])
            bus[ts1:sil_end] = 0.0

    # B. Bitcrushed buffer-override stutters every 4th bar in Drop 1 & every 2nd bar in Final Drop!
    for bar in [19, 23, 27, 31, 49, 51, 53, 55, 57, 59, 61, 63]:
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

    # C. Outro (Bars 64-66): Bitcrushed decay & abrupt digital cut -> sparkling chime!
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

    # Industrial-strength PC Music sidechain pumping during drops!
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in list(range(16, 32)) + list(range(48, 64)):
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
            sc_env[s0:s1] = 1.0 - 0.82 * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 6.0)

    v_saw *= (0.16 + 0.84 * sc_env)[:, None]
    v_screech *= (0.25 + 0.75 * sc_env)[:, None]
    vox_bus *= (0.38 + 0.62 * sc_env)[:, None]

    # 4. Real VST3 Vocal FX + 6-Stage VST3 Studio Mastering!
    print("4. Applying VST3 Vocal FX (ZamDelay + DragonflyPlate) & 6-Stage VST3 Club Mastering...")
    vox_fx = process_vocal_fx_vst3(vox_bus, sr=SR, bpm=BPM)
    for pb_bar in (15, 47):
        vox_fx[int(round((pb_bar + 0.78) * BAR * SR)) : int(round((pb_bar + 1.0) * BAR * SR))] = 0.0
    vox_fx[o_cut:] = 0.0

    mix_sum = (
        mb.norm_rms(drums_bus, -14.4)
        + mb.norm_rms(v_donk, -14.6)
        + mb.norm_rms(v_saw, -15.6)
        + mb.norm_rms(vox_fx, -14.6)
        + mb.norm_rms(v_screech, -16.2)
        + mb.norm_rms(v_bells, -17.4)
        + mb.norm_rms(fx_bus, -20.5)
    )

    mastered, report = master_track_vst3(mix_sum, sr=SR, target_lufs=-7.5, ceiling_db=-1.0)
    # Clean digital tail fade at very end
    mastered[-int(0.15 * SR):] *= np.linspace(1.0, 0.0, int(0.15 * SR), dtype=np.float32)[:, None]

    out_mp3 = os.path.join(ART_DIR, "plastic_candy_pc_music_158bpm.mp3")
    sf.write(out_mp3, mastered, SR, format="MP3", compression_level=0.8)
    print(f'\nSaved "PLASTIC CANDY" (PC Music / Bubblegum Bass): {out_mp3} ({TOTAL_DUR:.1f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time() - t0:.1f}s')
    print("Master metrics:", report["after"])


if __name__ == "__main__":
    main()
