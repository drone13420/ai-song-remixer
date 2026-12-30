"""
TheFatRat — MAYDAY (Custom Synth Patch Future/Melbourne Bounce, 128 BPM)
========================================================================
Showcases our handcrafted instrument patches from `ai_song_remixer.synth`:
  1. `karplus_glass_harp`    — Physical-modeling fractional-delay plucked harp
  2. `dx7_electric_ep`       — 4-Op FM glassy Rhodes / tine EP with stereo tremolo
  3. `analog_juno_pad`       — PolyBLEP saw + LFO PWM + dual-LFO stereo BBD chorus
  4. `melbourne_reese_donk`  — 3-Op FM donk + stereo PolyBLEP SVF rubber bounce bass
  5. `serum_brass_horn`      — 7-voice unison PolyBLEP brass drop lead with formant lift
  6. `metallic_909_hat`      — 6-oscillator inharmonic TR-808/909 metallic hi-hat bank

Outputs:
  - custom_patches_showcase.mp3   (solo audition of all 5 melodic patches)
  - mayday_custom_synth_bounce.mp3 (full 72-bar 128 BPM remix with WSOLA-synced MAYDAY stems)
"""

import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve

REPO_SRC = "/home/antigravity/drone13420/ai-song-remixer/src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.sync import measure_grid_error_ms
from ai_song_remixer.synth import (
    patch_analog_juno_pad,
    patch_dx7_electric_ep,
    patch_karplus_glass_harp,
    patch_melbourne_reese_donk,
    patch_metallic_909_hat,
    patch_serum_brass_horn,
)

# Reuse calibrated stem stretcher & drum primitives from Melbourne Bounce workflow
sys.path.insert(0, "/home/antigravity/drone13420/ai-song-remixer/workflows/remixes")
import render_mayday_melbourne_bounce as mb

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM          # 0.46875 s
BAR = BEAT * 4.0           # 1.875 s
STEP = BEAT / 4.0          # 0.1171875 s
N_BARS = 72
TOTAL_LEN = int(round(N_BARS * BAR * SR))

rng = np.random.default_rng(2026)


def render_patch_showcase() -> str:
    """Render a crisp 15-second solo audition of all 5 custom melodic instrument patches."""
    slot = 3.0  # 3.0s per patch -> 15.0s total
    total = int(round(5 * slot * SR))
    out = np.zeros((total, 2), dtype=np.float32)

    # 1. Karplus-Strong Glass Harp (0.0s - 3.0s): Dmaj7 -> F#maj arpeggio
    harp_notes = [62, 66, 69, 73, 74, 78, 81, 85]
    for i, m in enumerate(harp_notes):
        sig = patch_karplus_glass_harp(m, dur=0.75, brightness=0.78, rng=rng)
        mb.add_stereo(out, sig, int((0.10 + i * 0.28) * SR), gain=0.95)

    # 2. DX7 4-Op FM Electric EP (3.0s - 6.0s): Dmaj7 -> Bm7 -> F#maj chords
    for i, ch in enumerate([[62, 66, 69, 73], [59, 62, 66, 69], [61, 66, 70, 73]]):
        sig = patch_dx7_electric_ep(ch, dur=0.92)
        mb.add_stereo(out, sig, int((3.10 + i * 0.90) * SR), gain=1.0)

    # 3. Analog Juno-106 BBD Chorus Pad (6.0s - 9.0s): lush Dmaj7 -> F#maj swell
    p1 = patch_analog_juno_pad([50, 57, 61, 66], dur=1.45, rng=rng)
    p2 = patch_analog_juno_pad([54, 58, 61, 66], dur=1.45, rng=rng)
    mb.add_stereo(out, p1, int(6.05 * SR), gain=1.05)
    mb.add_stereo(out, p2, int(7.50 * SR), gain=1.05)

    # 4. Melbourne Reese Donk Bass (9.0s - 12.0s): bouncy off-beat groove
    bass_seq = [(0.15, 38, 1.0), (0.60, 38, 1.15), (1.05, 50, 1.2), (1.50, 35, 1.0), (1.95, 42, 1.15), (2.40, 54, 1.25)]
    for dt, m, acc in bass_seq:
        sig = patch_melbourne_reese_donk(m, dur=0.28, accent=acc, rng=rng)
        mb.add_stereo(out, sig, int((9.0 + dt) * SR), gain=1.0)

    # 5. Serum 7-Voice Brass Horn Lead (12.0s - 15.0s): catchy glide hook
    brass_seq = [(0.10, 74, 0.28, None), (0.45, 78, 0.28, 74), (0.85, 81, 0.42, 78), (1.40, 78, 0.25, None), (1.75, 82, 0.35, 78), (2.18, 85, 0.55, 82)]
    for dt, m, dur, gf in brass_seq:
        sig = patch_serum_brass_horn(m, dur=dur, glide_from=gf, rng=rng)
        mb.add_stereo(out, sig, int((12.0 + dt) * SR), gain=0.95)

    # Gentle stereo hall sheen
    ir_l, ir_r = mb.make_reverb_ir(rt60=1.1, predelay_ms=14.0)
    rev = np.stack([
        fftconvolve(out[:, 0], ir_l, mode="full")[:total],
        fftconvolve(out[:, 1], ir_r, mode="full")[:total],
    ], axis=1).astype(np.float32)
    mix = out + rev * 0.22
    mix = mb.norm_rms(mix, -11.5)
    mix = np.clip(np.tanh(mix * 1.05) * 0.96, -0.96, 0.96).astype(np.float32)

    out_path = os.path.join(mb.ART_DIR, "custom_patches_showcase.mp3")
    sf.write(out_path, mix, SR, format="MP3", compression_level=0.8)
    print(f"Saved Custom Patch Showcase: {out_path} ({total/SR:.1f}s)")
    return out_path


def main():
    t0 = time.time()
    print("0. Rendering solo Custom Instrument Patch Showcase...")
    render_patch_showcase()

    print(f"\n1. Calibrating & stretching real MAYDAY stems to {BPM:.1f} BPM...")
    wsola_ms = mb.calibrate_wsola_latency_ms()

    stems_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    lead_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    keys_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)   # Juno Pad + DX7 EP + Karplus Harp!
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    for dst_b, src_b, nb, sec in mb.ARRANGEMENT:
        pos = int(round(dst_b * BAR * SR))
        for fname, g in [("KEY_1_STEM_PM.wav", 0.95), ("KEY_2_STEM_PM.wav", 0.80), ("KEY_3_STEM_PM.wav", 0.85), ("KEY_4_STEM_PM.wav", 0.90)]:
            mb.add_stereo(stems_bus, mb.stretch_stem_section(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)
        for fname, g in [("VOX_HOOK_LEAD_STEM_PM.wav", 1.15), ("VOX_ADLIB_STEM_PM.wav", 0.95)]:
            mb.add_stereo(vox_bus, mb.stretch_stem_section(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)

    res_err = measure_grid_error_ms(stems_bus[: int(8 * BAR * SR)], SR, BPM, subdiv=2, max_seconds=8.0)
    print(f"   Stems ready in {time.time() - t0:.1f}s (WSOLA trim={wsola_ms:+.2f} ms -> residual={res_err:+.2f} ms)")

    hp_keys = butter(2, 210, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])

    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    air_vox = butter(2, 4200, btype="highpass", fs=SR, output="sos")
    for ch in (0, 1):
        vox_bus[:, ch] = sosfiltfilt(hp_vox, vox_bus[:, ch])
        vox_bus[:, ch] += 0.22 * sosfiltfilt(air_vox, vox_bus[:, ch])

    # 2. Pre-render & cache our custom instrument patches (ultra-fast rendering!)
    print("2. Synthesizing & caching custom instrument patches (PolyBLEP, Karplus-Strong, Juno BBD, DX7 FM)...")
    kick = mb.synth_melbourne_kick(0.30)
    clap = mb.synth_club_clap(0.19)
    snare_b = mb.synth_snare_build(0.14)
    hat_c = patch_metallic_909_hat(0.048, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.16, open_hat=True, rng=rng)

    # Chord voicings locked to MAYDAY (Dmaj7 -> Bm7 -> F# Major -> F# Major)
    bass_roots = [38, 35, 42, 42]
    juno_chords = [
        [50, 57, 61, 66],  # Dmaj7
        [47, 54, 57, 62],  # Bm7
        [54, 58, 61, 66],  # F# Major
        [54, 58, 61, 66],  # F# Major
    ]
    ep_chords = [
        [62, 66, 69, 73],  # Dmaj7
        [59, 62, 66, 69],  # Bm7
        [61, 66, 70, 73],  # F# Major
        [61, 66, 70, 73],  # F# Major
    ]
    harp_arps = [
        [74, 78, 81, 85, 81, 78, 74, 81],  # Dmaj7
        [71, 74, 78, 83, 78, 74, 71, 78],  # Bm7
        [73, 78, 82, 85, 82, 78, 73, 82],  # F# Major
        [73, 78, 82, 85, 87, 85, 82, 78],  # F# Major turnaround
    ]
    lead_patterns = [
        [(2, 74, 1.6, None), (6, 78, 1.6, 74), (10, 81, 1.9, 78), (14, 78, 1.5, None)],
        [(2, 71, 1.6, None), (6, 74, 1.6, 71), (10, 78, 1.9, 74), (14, 74, 1.5, None)],
        [(2, 73, 1.6, None), (6, 78, 1.6, 73), (10, 82, 1.9, 78), (14, 85, 1.6, 82)],
        [(2, 85, 1.6, None), (6, 82, 1.6, 85), (10, 78, 1.6, 82), (13, 80, 1.3, None), (15, 78, 1.1, None)],
    ]

    # Caches
    juno_cache = [patch_analog_juno_pad(ch, dur=BAR * 0.96, rng=rng) for ch in juno_chords]
    ep_cache = [patch_dx7_electric_ep(ch, dur=BEAT * 1.85) for ch in ep_chords]
    harp_cache = {}
    for row in harp_arps:
        for m in row:
            if m not in harp_cache:
                harp_cache[m] = patch_karplus_glass_harp(m, dur=0.52, brightness=0.76, rng=rng)

    bass_cache = {}
    def get_bass(note: int, dur_s: float, accent: float):
        key = (note, round(dur_s, 3), round(accent, 2))
        if key not in bass_cache:
            bass_cache[key] = patch_melbourne_reese_donk(note, dur=dur_s, accent=accent, rng=rng)
        return bass_cache[key]

    lead_cache = {}
    def get_lead(note: int, dur_s: float, gf: int | None):
        key = (note, round(dur_s, 3), gf)
        if key not in lead_cache:
            lead_cache[key] = patch_serum_brass_horn(note, dur=dur_s, glide_from=gf, rng=rng)
        return lead_cache[key]

    pre_drop_bars = [23, 55]

    print("3. Arranging 72 bars with custom patches...")
    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        for local_b in range(nb):
            bar = dst_b + local_b
            b0 = int(round(bar * BAR * SR))
            c_idx = bar % 4
            root = bass_roots[c_idx]

            if sec == "intro":
                # Karplus-Strong glass harp arpeggios + DX7 electric EP shimmer!
                for k in range(8):
                    m = harp_arps[c_idx][k]
                    mb.add_stereo(keys_bus, harp_cache[m], b0 + int(round(k * 2 * STEP * SR)), gain=0.45)
                mb.add_stereo(keys_bus, ep_cache[c_idx], b0, gain=0.48)
                if local_b >= 4:
                    for beat in range(4):
                        bt = b0 + int(round(beat * BEAT * SR))
                        off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                        mb.add_stereo(drums_bus, kick, bt, gain=0.80)
                        mb.add_stereo(drums_bus, hat_o, off_t, gain=0.38)
                        mb.add_stereo(bass_bus, get_bass(root, BEAT * 0.45, 0.70), off_t, gain=0.58)

            elif sec in ("hook_1", "hook_2"):
                is_build = (sec == "hook_1" and local_b >= 12) or (sec == "hook_2" and local_b >= 4)
                is_last = (bar in pre_drop_bars)
                # Lush Roland Juno-106 BBD chorus pad + DX7 EP chord stabs
                mb.add_stereo(keys_bus, juno_cache[c_idx], b0, gain=0.68)
                mb.add_stereo(keys_bus, ep_cache[c_idx], b0, gain=0.42)
                mb.add_stereo(keys_bus, ep_cache[c_idx], b0 + int(round(2 * BEAT * SR)), gain=0.34)

                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    if not is_build:
                        mb.add_stereo(drums_bus, kick, bt, gain=0.88)
                        if beat in (1, 3):
                            mb.add_stereo(drums_bus, clap, bt, gain=0.66)
                        mb.add_stereo(drums_bus, hat_c, off_t, gain=0.42)
                        mb.add_stereo(bass_bus, get_bass(root, BEAT * 0.46, 0.80), off_t, gain=0.72)

                if is_build:
                    b_idx = (local_b - 12) if sec == "hook_1" else (local_b - 4)
                    prog = b_idx / 4.0
                    div = 4 if b_idx == 0 else (8 if b_idx == 1 else (16 if b_idx == 2 else 32))
                    for k in range(div):
                        if is_last and k >= int(div * 0.75):
                            continue
                        st = b0 + int(round((k / div) * BAR * SR))
                        mb.add_stereo(drums_bus, snare_b, st, gain=0.36 + 0.52 * prog)
                    if b_idx == 0:
                        n_r = int(round(3.75 * BAR * SR))
                        t_r = np.linspace(0.0, 1.0, n_r)
                        f_sw = 185.0 * (2.0 ** (t_r * 3.0))
                        saw_r = 2.0 * ((np.cumsum(f_sw) / SR) % 1.0) - 1.0
                        wn = sosfiltfilt(butter(2, [1100, 9500], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                        mb.add_stereo(fx_bus, ((saw_r * 0.16 + wn * 0.24) * (t_r ** 1.8)).astype(np.float32), b0, gain=0.85)

                if is_last:
                    sil0 = b0 + int(round(3.0 * BEAT * SR))
                    sil1 = b0 + int(round(4.0 * BEAT * SR))
                    for bus in (drums_bus, bass_bus, stems_bus, vox_bus, lead_bus, keys_bus):
                        bus[sil0:sil1] = 0.0
                    stab_t = b0 + int(round(3.25 * BEAT * SR))
                    mb.add_stereo(lead_bus, get_lead(78, STEP * 1.7, 73), stab_t, gain=1.0)
                    mb.add_stereo(drums_bus, clap, stab_t, gain=0.85)

            elif sec in ("drop_1", "final_drop"):
                energy = 1.05 if sec == "final_drop" else 0.96
                # Warm Juno-106 pad glue underneath the drop
                mb.add_stereo(keys_bus, juno_cache[c_idx], b0, gain=0.45 * energy)
                # Sparkling Karplus-Strong glass harp counter-plucks on off-beats!
                for k in (1, 3, 5, 7):
                    m = harp_arps[c_idx][k]
                    mb.add_stereo(keys_bus, harp_cache[m], b0 + int(round(k * 2 * STEP * SR)), gain=0.32 * energy)

                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    mb.add_stereo(drums_bus, kick, bt, gain=1.05 * energy)
                    if beat in (1, 3):
                        mb.add_stereo(drums_bus, clap, bt, gain=0.88 * energy)
                    mb.add_stereo(drums_bus, hat_o, off_t, gain=0.58 * energy, pan=0.25 if beat % 2 == 0 else -0.25)
                    mb.add_stereo(drums_bus, hat_c, bt + int(round(STEP * SR)), gain=0.24 * energy, pan=-0.35)
                    mb.add_stereo(drums_bus, hat_c, bt + int(round(3 * STEP * SR)), gain=0.28 * energy, pan=0.35)

                    # Custom 3-Op FM + PolyBLEP SVF Melbourne Reese Donk bass!
                    note_b = root + (12 if (sec == "final_drop" and beat == 3) else (7 if (c_idx == 3 and beat == 3) else 0))
                    mb.add_stereo(bass_bus, get_bass(note_b, BEAT * 0.48, 1.15 * energy), off_t, gain=1.05 * energy)

                if c_idx == 3:
                    pop_t = b0 + int(round(15 * STEP * SR))
                    mb.add_stereo(bass_bus, get_bass(root + 12, STEP * 0.95, 1.25), pop_t, gain=0.90 * energy)

                # Custom 7-Voice Serum Brass Horn Drop Lead!
                for st_idx, m_note, d_steps, g_from in lead_patterns[c_idx]:
                    lt = b0 + int(round(st_idx * STEP * SR))
                    mb.add_stereo(lead_bus, get_lead(m_note, d_steps * STEP, g_from), lt, gain=0.78 * energy)

            elif sec == "breakdown":
                # Lush custom-instrument showcase breakdown: Juno Pad + DX7 EP + Karplus Glass Harp!
                mb.add_stereo(keys_bus, juno_cache[c_idx], b0, gain=0.85)
                mb.add_stereo(keys_bus, ep_cache[c_idx], b0, gain=0.58)
                for k in range(8):
                    m = harp_arps[c_idx][k]
                    mb.add_stereo(keys_bus, harp_cache[m], b0 + int(round(k * 2 * STEP * SR)), gain=0.46)
                if local_b >= 4:
                    prog = (local_b - 4) / 4.0
                    div = 4 if local_b < 6 else 8
                    for k in range(div):
                        st = b0 + int(round((k / div) * BAR * SR))
                        mb.add_stereo(drums_bus, snare_b, st, gain=0.22 + 0.36 * prog)

            elif sec == "outro":
                fade_o = max(0.0, 1.0 - (local_b / 4.0))
                mb.add_stereo(keys_bus, juno_cache[c_idx], b0, gain=0.60 * fade_o)
                for k in (0, 2, 4, 6):
                    mb.add_stereo(keys_bus, harp_cache[harp_arps[c_idx][k]], b0 + int(round(k * 2 * STEP * SR)), gain=0.42 * fade_o)
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    mb.add_stereo(drums_bus, kick, bt, gain=0.75 * fade_o)
                    mb.add_stereo(drums_bus, hat_o, off_t, gain=0.38 * fade_o)
                    mb.add_stereo(bass_bus, get_bass(root, BEAT * 0.44, 0.80), off_t, gain=0.65 * fade_o)

    # 4. Sidechain pumping on stems, keys & lead during kick sections
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        if sec in ("drop_1", "final_drop", "hook_1", "hook_2"):
            for local_b in range(nb):
                bar = dst_b + local_b
                if bar in pre_drop_bars:
                    continue
                depth = 0.78 if sec in ("drop_1", "final_drop") else 0.48
                for beat in range(4):
                    s0 = int(round((bar * BAR + beat * BEAT) * SR))
                    s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
                    sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.8)

    stems_bus *= (0.35 + 0.65 * sc_env)[:, None]
    keys_bus *= (0.28 + 0.72 * sc_env)[:, None]
    lead_bus *= (0.25 + 0.75 * sc_env)[:, None]

    # 5. Lush stereo reverb
    ir_l, ir_r = mb.make_reverb_ir(rt60=1.30, predelay_ms=15.0)
    rev_in = vox_bus * 0.25 + lead_bus * 0.26 + keys_bus * 0.24 + stems_bus * 0.12
    reverb_bus = np.stack([
        fftconvolve(rev_in[:, 0], ir_l, mode="full")[:TOTAL_LEN],
        fftconvolve(rev_in[:, 1], ir_r, mode="full")[:TOTAL_LEN],
    ], axis=1).astype(np.float32)
    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil1 = int(round((pb + 1) * BAR * SR))
        reverb_bus[sil0:sil1] = 0.0

    # 6. Master mix
    mix = (
        mb.norm_rms(drums_bus, -11.4)
        + mb.norm_rms(bass_bus, -11.6)
        + mb.norm_rms(stems_bus, -13.2)
        + mb.norm_rms(vox_bus, -12.0)
        + mb.norm_rms(keys_bus, -14.0)
        + mb.norm_rms(lead_bus, -13.8)
        + mb.norm_rms(fx_bus, -19.5)
        + mb.norm_rms(reverb_bus, -20.0)
    )

    fade_start = int(round(70.0 * BAR * SR))
    mix[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    air_sos = butter(2, 8500, btype="highpass", fs=SR, output="sos")
    mix[:, 0] += 0.12 * sosfiltfilt(air_sos, mix[:, 0])
    mix[:, 1] += 0.12 * sosfiltfilt(air_sos, mix[:, 1])

    mix = mb.norm_rms(mix, -9.8)
    mix = np.clip(np.tanh(mix * 1.10) * 0.96, -0.96, 0.96).astype(np.float32)

    out_mp3 = os.path.join(mb.ART_DIR, "mayday_custom_synth_bounce.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    mono = mix[:fade_start].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved Custom-Synth MAYDAY Bounce: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance:")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
