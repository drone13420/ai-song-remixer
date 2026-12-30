"""
TheFatRat — MAYDAY (Nightcore Remix)
====================================
Clean, euphoric Hands-Up / Eurodance Nightcore remix using the real MAYDAY stems:
- True varispeed +18.92% (exact 2^(3/12) = +3.00 semitones -> 178.38 BPM, zero WSOLA smear/drift!)
- Exact +3 st transposed harmony: Dmaj7->Bm7->F#  ==>  Fmaj7 -> Dm7 -> A Major -> A Major
- Sample-locked from raw stem downbeat t0 = 0.090s
- Clean punchy Eurodance four-on-the-floor kick, 909 claps, off-beat open hats,
  bouncy off-beat octave trance bass, and airy supersaw pads tucked behind the real stems & vocals.
"""

import os
import subprocess
import tempfile
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve

MAY_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/mayday_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"

SR = 44100
SRC_BPM = 150.0
SRC_T0 = 0.090                          # Verified Bar 1 Beat 1 pre-roll in MAYDAY WAVs
SRC_BAR = (60.0 / SRC_BPM) * 4.0        # 1.600000 s

# Exact +3.00 semitones varispeed (12-TET locked: 0.0 cents detuning!)
SPEED = 2.0 ** (3.0 / 12.0)             # 1.189207115002721
BPM = SRC_BPM * SPEED                   # 178.381067 BPM
BEAT = 60.0 / BPM                       # 0.336359 s
BAR = BEAT * 4.0                        # 1.345434 s
STEP = BEAT / 4.0                       # 1/16th = 0.084090 s

# 96-bar radio-edit arrangement (~2:09)
# Each tuple: (dest_bar_start, src_bar_start, n_bars, section_name)
ARRANGEMENT = [
    (0,  0,   8,  "intro"),        # Iconic MAYDAY intro
    (8,  24,  16, "hook_1"),       # Laura Brehm Hook 1 + build
    (24, 40,  16, "drop_1"),       # Hands-Up Nightcore Drop 1
    (40, 104, 16, "breakdown"),    # Dreamy breakdown + trance build
    (56, 72,  16, "hook_2"),       # Laura Brehm Hook 2
    (72, 120, 16, "final_drop"),   # Euphoric Final Drop
    (88, 136, 8,  "outro"),        # Clean fade-out outro
]
N_BARS = 96
TOTAL_LEN = int(round(N_BARS * BAR * SR))

rng = np.random.default_rng(178)


def midi_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def norm_rms(sig: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = np.sqrt(np.mean(sig.astype(np.float64) ** 2)) + 1e-12
    gain = (10.0 ** (target_dbfs / 20.0)) / rms
    return (sig * gain).astype(np.float32)


def add_stereo(bus: np.ndarray, sig: np.ndarray, pos: int, gain: float = 1.0, pan: float = 0.0):
    if pos >= len(bus) or pos + len(sig) <= 0:
        return
    start_b = max(0, pos)
    start_s = max(0, -pos)
    n = min(len(bus) - start_b, len(sig) - start_s)
    if n <= 0:
        return
    seg = sig[start_s : start_s + n]
    if seg.ndim == 1:
        ang = (pan + 1.0) * (np.pi / 4.0)
        bus[start_b : start_b + n, 0] += seg * (gain * np.cos(ang))
        bus[start_b : start_b + n, 1] += seg * (gain * np.sin(ang))
    else:
        bus[start_b : start_b + n] += seg * gain


def varispeed_stem_section(wav_path: str, src_bar: int, n_bars: int) -> np.ndarray:
    """
    Extract exact [src_bar, src_bar + n_bars] from raw 150 BPM stem (starting at SRC_T0)
    and apply true high-quality varispeed resampling via FFmpeg asetrate + aresample.
    Zero WSOLA latency, zero phase smear, exact sample length!
    """
    ss = SRC_T0 + src_bar * SRC_BAR
    dur = n_bars * SRC_BAR + 0.05
    target_n = int(round(n_bars * BAR * SR))
    new_rate = int(round(SR * SPEED))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = tf.name
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{ss:.6f}",
            "-i", wav_path,
            "-t", f"{dur:.6f}",
            "-af", f"asetrate={new_rate},aresample={SR}",
            tmp_path,
        ]
        subprocess.run(cmd, check=True)
        audio, _ = sf.read(tmp_path, dtype="float32")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    if len(audio) < target_n:
        audio = np.pad(audio, ((0, target_n - len(audio)), (0, 0)))
    else:
        audio = audio[:target_n].copy()

    # Smooth 6ms boundary fades to prevent any seam clicks between arrangement blocks
    fade = min(len(audio) // 8, int(0.006 * SR))
    audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return audio


def synth_eurodance_kick(dur: float = 0.24) -> np.ndarray:
    """Clean, punchy Hands-Up / Eurodance four-on-the-floor kick (tight, non-distorted)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 54.0 + 175.0 * np.exp(-t / 0.014) + 35.0 * np.exp(-t / 0.055)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.095)
    click = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.0025) * 0.28
    sig = np.tanh((body + click) * 1.45) * 0.92
    sig[-int(0.015 * SR):] *= np.linspace(1.0, 0.0, int(0.015 * SR))
    return sig.astype(np.float32)


def synth_909_clap(dur: float = 0.16) -> np.ndarray:
    """Crisp, bright 909-style Eurodance clap."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [950, 6200], btype="bandpass", fs=SR, output="sos")
    n_filt = sosfiltfilt(bp, noise)
    env = (
        np.exp(-t / 0.007)
        + 0.75 * np.exp(-np.maximum(0.0, t - 0.011) / 0.008) * (t >= 0.011)
        + 0.65 * np.exp(-np.maximum(0.0, t - 0.022) / 0.045) * (t >= 0.022)
    )
    sig = n_filt * env
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.85).astype(np.float32)


def synth_snare_roll(dur: float = 0.12) -> np.ndarray:
    """Tight trance snare for build-up rolls."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    tone = np.sin(2.0 * np.pi * (220.0 * np.exp(-t / 0.025) + 170.0) * t) * np.exp(-t / 0.035)
    noise = sosfiltfilt(butter(2, 1800, btype="highpass", fs=SR, output="sos"), rng.standard_normal(n))
    sig = tone * 0.45 + noise * np.exp(-t / 0.055) * 0.65
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.8).astype(np.float32)


def synth_hat(dur: float = 0.045, open_hat: bool = False) -> np.ndarray:
    """Crisp Nightcore closed / off-beat open hi-hat."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    hp = butter(2, 7200 if not open_hat else 6400, btype="highpass", fs=SR, output="sos")
    sig = sosfiltfilt(hp, noise) * np.exp(-t / (0.055 if open_hat else 0.014))
    sig[: int(0.002 * SR)] *= np.linspace(0.0, 1.0, int(0.002 * SR))
    return (sig / (np.max(np.abs(sig)) + 1e-9) * (0.65 if open_hat else 0.45)).astype(np.float32)


def synth_trance_bass(midi_note: float, dur: float) -> np.ndarray:
    """Clean, bouncy Hands-Up / Nightcore off-beat saw+sub bass."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi_hz(midi_note)
    ph = (f * t) % 1.0
    saw = 2.0 * ph - 1.0
    sub = np.sin(2.0 * np.pi * f * t)
    # Warm low-pass filter so it stays clean and punchy without mud
    lp = butter(3, 1450, btype="lowpass", fs=SR, output="sos")
    sig = sosfiltfilt(lp, saw * 0.55 + sub * 0.65)
    env = np.exp(-t / (dur * 0.72))
    env[: int(0.004 * SR)] *= np.linspace(0.0, 1.0, int(0.004 * SR))
    env[-int(0.012 * SR):] *= np.linspace(1.0, 0.0, int(0.012 * SR))
    return (sig * env * 0.85).astype(np.float32)


def synth_airy_pad(midi_notes: list[int], dur: float) -> np.ndarray:
    """Smooth, wide Eurodance supersaw pad tucked behind the real stems."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    detunes = [-10.0, -4.0, 0.0, 4.0, 10.0]
    for m in midi_notes:
        f0 = midi_hz(m)
        for idx, cents in enumerate(detunes):
            f = f0 * (2.0 ** (cents / 1200.0))
            ph = (f * t + rng.random()) % 1.0
            s = (2.0 * ph - 1.0) / (len(midi_notes) * len(detunes))
            if idx % 2 == 0:
                left += s * 0.75
                right += s * 0.45
            else:
                left += s * 0.45
                right += s * 0.75
    bp = butter(2, [320, 6800], btype="bandpass", fs=SR, output="sos")
    left = sosfiltfilt(bp, left)
    right = sosfiltfilt(bp, right)
    env = np.ones(n, dtype=np.float64)
    a = min(n // 4, int(0.04 * SR))
    r = min(n // 4, int(0.08 * SR))
    env[:a] = np.linspace(0.0, 1.0, a)
    env[-r:] = np.linspace(1.0, 0.0, r)
    return np.stack([left * env, right * env], axis=1).astype(np.float32)


def synth_sparkle_pluck(midi_note: float, dur: float = 0.28) -> np.ndarray:
    """Delicate crystal bell pluck for Nightcore shimmer."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi_hz(midi_note)
    sig = (
        np.sin(2.0 * np.pi * f * t) * np.exp(-t / 0.11)
        + 0.35 * np.sin(2.0 * np.pi * 2.0 * f * t) * np.exp(-t / 0.055)
        + 0.15 * np.sin(2.0 * np.pi * 3.0 * f * t) * np.exp(-t / 0.025)
    )
    sig[: int(0.002 * SR)] *= np.linspace(0.0, 1.0, int(0.002 * SR))
    return (sig * 0.5).astype(np.float32)


def make_reverb_ir(rt60: float = 1.4, predelay_ms: float = 18.0) -> tuple[np.ndarray, np.ndarray]:
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    decay = np.exp(-6.9 * t / rt60)
    bp = butter(2, [420, 9500], btype="bandpass", fs=SR, output="sos")
    ir_l = sosfiltfilt(bp, rng.standard_normal(n)) * decay
    ir_r = sosfiltfilt(bp, rng.standard_normal(n)) * decay
    pd = int((predelay_ms / 1000.0) * SR)
    ir_l = np.pad(ir_l, (pd, 0))[:n]
    ir_r = np.pad(ir_r, (pd, 0))[:n]
    norm = np.sqrt(np.sum(ir_l ** 2)) + 1e-9
    return (ir_l / norm * 0.28).astype(np.float32), (ir_r / norm * 0.28).astype(np.float32)


def main():
    t0 = time.time()
    print(f"Building MAYDAY Nightcore Remix ({BPM:.2f} BPM, exact +3.00 st varispeed, {N_BARS} bars)...")

    stems_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    pad_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # 1. Assemble varispeed-shifted real MAYDAY stems (100% phase-locked, 0 ms drift!)
    print("1. Varispeed resampling real MAYDAY stems (+18.92% / +3.00 semitones)...")
    inst_stems = [
        ("KEY_1_STEM_PM.wav", 1.00),
        ("KEY_2_STEM_PM.wav", 0.90),
        ("KEY_3_STEM_PM.wav", 0.95),
        ("KEY_4_STEM_PM.wav", 1.00),
    ]
    vox_stems = [
        ("VOX_HOOK_LEAD_STEM_PM.wav", 1.15),
        ("VOX_ADLIB_STEM_PM.wav", 0.95),
    ]

    for dst_b, src_b, nb, sec in ARRANGEMENT:
        pos = int(round(dst_b * BAR * SR))
        for fname, g in inst_stems:
            seg = varispeed_stem_section(os.path.join(MAY_DIR, fname), src_b, nb)
            add_stereo(stems_bus, seg, pos, gain=g)
        for fname, g in vox_stems:
            seg = varispeed_stem_section(os.path.join(MAY_DIR, fname), src_b, nb)
            add_stereo(vox_bus, seg, pos, gain=g)

    # Clean high-pass on original keys stems at 145 Hz so our Nightcore kick & bass sit cleanly underneath
    hp_keys = butter(2, 145, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])

    # Clean vocal presence air & sub cleanup (HPF 180 Hz + gentle 4.5 kHz Nightcore air)
    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    air_vox = butter(2, 4200, btype="highpass", fs=SR, output="sos")
    for ch in (0, 1):
        vox_bus[:, ch] = sosfiltfilt(hp_vox, vox_bus[:, ch])
        vox_bus[:, ch] += 0.22 * sosfiltfilt(air_vox, vox_bus[:, ch])

    print(f"   Stems assembled in {time.time() - t0:.1f}s")

    # 2. Synthesize clean, tame Nightcore / Hands-Up drums, off-beat bass & airy pads
    print("2. Adding clean Nightcore drums, off-beat octave bass, and shimmer pads...")
    kick = synth_eurodance_kick(0.24)
    clap = synth_909_clap(0.16)
    snare_r = synth_snare_roll(0.12)
    hat_c = synth_hat(0.04, open_hat=False)
    hat_o = synth_hat(0.12, open_hat=True)

    # Exact +3.00 semitone transposed MAYDAY harmony:
    # Bar 0: Fmaj7 (F-A-C-E) | Bar 1: Dm7 (D-F-A-C) | Bar 2: A Major (A-C#-E) | Bar 3: A Major (A-C#-E)
    bass_roots = [41, 38, 45, 45]   # F2, D2, A2, A2
    pad_chords = [
        [53, 57, 60, 64],           # Fmaj7
        [50, 53, 57, 60],           # Dm7
        [57, 61, 64, 69],           # A Major
        [57, 61, 64, 69],           # A Major
    ]
    arp_notes = [
        [77, 81, 84, 88],           # F5, A5, C6, E6
        [74, 77, 81, 84],           # D5, F5, A5, C6
        [81, 85, 88, 93],           # A5, C#6, E6, A6
        [81, 85, 88, 91],           # A5, C#6, E6, G6 (smooth turnaround)
    ]

    for dst_b, _, nb, sec in ARRANGEMENT:
        for local_b in range(nb):
            bar = dst_b + local_b
            b0 = int(round(bar * BAR * SR))
            c_idx = bar % 4
            root = bass_roots[c_idx]

            if sec == "intro":
                # Light Nightcore sparkle & soft tick in second half of intro
                for s in (0, 4, 8, 12):
                    m = arp_notes[c_idx][(s // 4) % 4]
                    add_stereo(pad_bus, synth_sparkle_pluck(m, 0.25), b0 + int(round(s * STEP * SR)), gain=0.22, pan=0.45 if s % 8 == 0 else -0.45)
                if local_b >= 4:
                    for beat in range(4):
                        add_stereo(drums_bus, hat_c, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.35)

            elif sec in ("hook_1", "hook_2"):
                # Driving Hands-Up four-on-the-floor kick + clap + off-beat bass
                is_build = local_b >= 12
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    if not (is_build and local_b == 15 and beat >= 2):
                        add_stereo(drums_bus, kick, bt, gain=0.88 if sec == "hook_1" else 0.94)
                    if beat in (1, 3):
                        add_stereo(drums_bus, clap, bt, gain=0.68)
                    # Classic off-beat hat & octave bass
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    add_stereo(drums_bus, hat_o if sec == "hook_2" else hat_c, off_t, gain=0.42)
                    add_stereo(bass_bus, synth_trance_bass(root, BEAT * 0.48), off_t, gain=0.78)

                # Smooth airy trance pad
                add_stereo(pad_bus, synth_airy_pad(pad_chords[c_idx], BAR * 0.96), b0, gain=0.38)

                # Clean Nightcore build-up snare roll on last 4 bars of hook
                if is_build:
                    prog = (local_b - 12) / 4.0
                    div = 4 if local_b < 14 else (8 if local_b == 14 else 16)
                    for k in range(div):
                        st = b0 + int(round((k / div) * BAR * SR))
                        add_stereo(drums_bus, snare_r, st, gain=0.28 + 0.45 * prog)

            elif sec in ("drop_1", "final_drop"):
                # Full euphoric Nightcore / Hands-Up drop!
                energy = 1.0 if sec == "final_drop" else 0.92
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    add_stereo(drums_bus, kick, bt, gain=1.02 * energy)
                    if beat in (1, 3):
                        add_stereo(drums_bus, clap, bt, gain=0.82 * energy)
                    # Crisp closed hat on 16ths + signature open hat on the "&"
                    add_stereo(drums_bus, hat_o, off_t, gain=0.55 * energy, pan=0.25 if beat % 2 == 0 else -0.25)
                    add_stereo(drums_bus, hat_c, bt + int(round(STEP * SR)), gain=0.24 * energy, pan=-0.3)
                    add_stereo(drums_bus, hat_c, bt + int(round(3 * STEP * SR)), gain=0.28 * energy, pan=0.3)

                    # Signature bouncy Hands-Up off-beat octave bass (root + octave hop!)
                    b_note = root + (12 if beat % 2 == 1 else 0)
                    add_stereo(bass_bus, synth_trance_bass(root, BEAT * 0.46), off_t, gain=0.92 * energy)
                    add_stereo(bass_bus, synth_trance_bass(b_note, BEAT * 0.32), off_t, gain=0.32 * energy)

                # Wide airy trance supersaw pad + subtle sparkle arpeggio
                add_stereo(pad_bus, synth_airy_pad(pad_chords[c_idx], BAR * 0.96), b0, gain=0.52 * energy)
                for s in (0, 2, 4, 6, 8, 10, 12, 14):
                    m = arp_notes[c_idx][(s // 2) % 4]
                    add_stereo(pad_bus, synth_sparkle_pluck(m, 0.22), b0 + int(round(s * STEP * SR)), gain=0.20 * energy, pan=np.sin(s) * 0.55)

            elif sec == "breakdown":
                # Dreamy half-energy breakdown with rising snare roll on bars 12-15
                add_stereo(pad_bus, synth_airy_pad(pad_chords[c_idx], BAR * 0.96), b0, gain=0.45)
                for s in (0, 4, 8, 12):
                    m = arp_notes[c_idx][(s // 4) % 4]
                    add_stereo(pad_bus, synth_sparkle_pluck(m, 0.30), b0 + int(round(s * STEP * SR)), gain=0.25, pan=-0.5 if s % 8 == 0 else 0.5)
                if local_b >= 8:
                    prog = (local_b - 8) / 8.0
                    div = 4 if local_b < 12 else (8 if local_b < 14 else 16)
                    for k in range(div):
                        st = b0 + int(round((k / div) * BAR * SR))
                        add_stereo(drums_bus, snare_r, st, gain=0.22 + 0.50 * prog)
                if local_b == 8:
                    # Smooth airy white-noise sweep riser into Hook 2
                    n_r = int(round(7.5 * BAR * SR))
                    t_r = np.linspace(0.0, 1.0, n_r)
                    wn = sosfiltfilt(butter(2, [1200, 9000], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                    add_stereo(fx_bus, (wn * (t_r ** 2.2) * 0.25).astype(np.float32), b0, gain=0.8)

            elif sec == "outro":
                # Gentle fade-out on original MAYDAY outro + soft sparkle
                for s in (0, 4, 8, 12):
                    m = arp_notes[c_idx][(s // 4) % 4]
                    fade_out = max(0.0, 1.0 - (local_b / 8.0))
                    add_stereo(pad_bus, synth_sparkle_pluck(m, 0.30), b0 + int(round(s * STEP * SR)), gain=0.20 * fade_out, pan=0.4 if s % 8 == 0 else -0.4)

    # 3. Gentle Nightcore sidechain ducking on pads & stems during active kick sections
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for dst_b, _, nb, sec in ARRANGEMENT:
        if sec in ("hook_1", "drop_1", "hook_2", "final_drop"):
            for local_b in range(nb):
                bar = dst_b + local_b
                for beat in range(4):
                    s0 = int(round((bar * BAR + beat * BEAT) * SR))
                    s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
                    sc_env[s0:s1] = 1.0 - 0.52 * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.2)

    pad_bus *= sc_env[:, None]
    stems_bus *= (0.55 + 0.45 * sc_env)[:, None]

    # 4. Lush, clean stereo reverb on vocals & pads
    ir_l, ir_r = make_reverb_ir(rt60=1.35, predelay_ms=16.0)
    rev_in = vox_bus * 0.28 + pad_bus * 0.24 + stems_bus * 0.14
    reverb_bus = np.stack([
        fftconvolve(rev_in[:, 0], ir_l, mode="full")[:TOTAL_LEN],
        fftconvolve(rev_in[:, 1], ir_r, mode="full")[:TOTAL_LEN],
    ], axis=1).astype(np.float32)

    # 5. Balanced, clean master mix (real MAYDAY stems & vocals front and center!)
    mix = (
        norm_rms(stems_bus, -12.0)
        + norm_rms(vox_bus, -11.5)
        + norm_rms(drums_bus, -13.0)
        + norm_rms(bass_bus, -13.8)
        + norm_rms(pad_bus, -16.8)
        + norm_rms(fx_bus, -22.0)
        + norm_rms(reverb_bus, -20.0)
    )

    # Smooth 4-bar outro fade at the end
    fade_start = int(round(92.0 * BAR * SR))
    mix[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    # Clean, glossy Nightcore air shelf (8 kHz+) and gentle transparent limiting
    air_sos = butter(2, 8500, btype="highpass", fs=SR, output="sos")
    mix[:, 0] += 0.12 * sosfiltfilt(air_sos, mix[:, 0])
    mix[:, 1] += 0.12 * sosfiltfilt(air_sos, mix[:, 1])

    mix = norm_rms(mix, -10.5)
    mix = np.clip(np.tanh(mix * 1.05) * 0.96, -0.96, 0.96).astype(np.float32)

    out_mp3 = os.path.join(ART_DIR, "mayday_nightcore_178bpm.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    mono = mix[:fade_start].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved MAYDAY Nightcore Remix: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance:")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
