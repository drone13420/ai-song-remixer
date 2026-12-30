import os
import time
import numpy as np
import pyworld
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, sosfilt, fftconvolve, resample_poly

STEM_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/gotye_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"

SR = 44100
BPM = 144.0
BEAT = 60.0 / BPM          # 0.4166667 s
BAR = BEAT * 4.0           # 1.6666667 s
STEP = BEAT / 4.0          # 1/16th note = 0.1041667 s
N_BARS = 80                # 133.33 seconds (2:13)
TOTAL_LEN = int(round(N_BARS * BAR * SR))

rng = np.random.default_rng(144)


def midi_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def active_rms(x: np.ndarray, thresh_db=-45.0) -> float:
    mono = x.mean(axis=1) if x.ndim == 2 else x
    win = 2048
    n = len(mono) // win
    if n == 0:
        return float(np.sqrt(np.mean(mono**2)) + 1e-12)
    e = np.sqrt(np.mean(mono[: n * win].reshape(n, win) ** 2, axis=1))
    m = e > (10 ** (thresh_db / 20.0))
    return float(np.sqrt(np.mean(e[m] ** 2)) + 1e-12) if np.any(m) else float(np.sqrt(np.mean(mono**2)) + 1e-12)


def norm_rms(x: np.ndarray, db: float) -> np.ndarray:
    return (x * ((10 ** (db / 20.0)) / active_rms(x))).astype(np.float32)


def add_stereo(bus: np.ndarray, sig: np.ndarray, start_s: int, gain: float = 1.0, pan: float = 0.0):
    if start_s >= len(bus) or start_s + len(sig) <= 0:
        return
    src0 = max(0, -start_s)
    dst0 = max(0, start_s)
    n = min(len(bus) - dst0, len(sig) - src0)
    if n <= 0:
        return
    if sig.ndim == 1:
        g_l = gain * np.cos((pan + 1.0) * np.pi / 4.0) * np.sqrt(2.0)
        g_r = gain * np.sin((pan + 1.0) * np.pi / 4.0) * np.sqrt(2.0)
        s = sig[src0 : src0 + n]
        bus[dst0 : dst0 + n, 0] += s * g_l
        bus[dst0 : dst0 + n, 1] += s * g_r
    else:
        bus[dst0 : dst0 + n] += sig[src0 : src0 + n] * gain


def make_reverb_ir(rt60=1.6, predelay_ms=18.0, hp=300.0, lp=9500.0):
    n = int(SR * rt60)
    t = np.arange(n) / SR
    ir_l = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir_r = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    sos = butter(2, [hp, lp], btype="bandpass", fs=SR, output="sos")
    ir_l = sosfiltfilt(sos, ir_l)
    ir_r = sosfiltfilt(sos, ir_r)
    pd = int(predelay_ms * 0.001 * SR)
    ir_l = np.concatenate([np.zeros(pd), ir_l])
    ir_r = np.concatenate([np.zeros(pd), ir_r])
    ir_l /= np.sqrt(np.sum(ir_l**2)) + 1e-12
    ir_r /= np.sqrt(np.sum(ir_r**2)) + 1e-12
    return ir_l.astype(np.float32), ir_r.astype(np.float32)


# ===================== VOCAL CHOP & STEM EXTRACTION =====================

def formant_pitch_shift_world(mono: np.ndarray, pitch_st: float, formant_ratio: float) -> np.ndarray:
    """Clean WORLD formant + pitch shifter for crystalline PC Music soprano chops & soulful R&B chops."""
    x = mono.astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=5.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    sp = pyworld.cheaptrick(x, f0, t, SR)
    ap = pyworld.d4c(x, f0, t, SR)
    f0_new = f0 * (2.0 ** (pitch_st / 12.0))
    # Warp spectral envelope for bright synthetic formant shift (formant_ratio > 1 = brighter/smaller vocal tract)
    n_bins = sp.shape[1]
    old_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(old_idx / formant_ratio, 0, n_bins - 1)
    sp_new = np.empty_like(sp)
    for i in range(sp.shape[0]):
        sp_new[i] = np.interp(src_idx, old_idx, sp[i])
    y = pyworld.synthesize(f0_new, sp_new, ap, SR, frame_period=5.0)
    return y.astype(np.float32)


def extract_wordless_chops():
    """
    Extract strictly wordless pure vowel chops and raw scream from Kimbra-VocalStem-Dry_01.flac,
    plus pitched xylophone & flute motifs from Xylo_01.flac & Flutes_01.flac!
    """
    kimbra, sr = sf.read(os.path.join(STEM_DIR, "Kimbra-VocalStem-Dry_01.flac"), dtype="float32")
    k_mono = kimbra.mean(axis=1) if kimbra.ndim == 2 else kimbra

    # Pure sustained vowel slices (140-260ms, strictly wordless — no consonants/words!):
    # 1. Bright sustained vowel from "know" tail (~185.65-186.00) & "go" tail (~180.55-180.85) & "way" (~174.1-174.45)
    # 2. Raw wordless scream "AHHHHHHHHHHH!!!" at 186.30-187.85s (A4 = MIDI 69 -> +4 st = C#5 = MIDI 73 in F# minor!)
    v_a = k_mono[int(186.35 * SR) : int(186.65 * SR)]  # pure "AH" vowel
    v_o = k_mono[int(180.60 * SR) : int(180.86 * SR)]  # pure "OH" vowel
    v_e = k_mono[int(174.18 * SR) : int(174.46 * SR)]  # pure "AY" vowel
    scream_raw = k_mono[int(186.25 * SR) : int(187.85 * SR)]  # iconic wordless scream!

    # Create crystalline pitched-up synthetic soprano vocal chops tuned to F# minor scale notes!
    # v_a is ~A4 (69). Shift to F#5 (+9), A5 (+12), B5 (+14), C#6 (+16), E5 (+7) with bright 1.28x formant shift!
    soprano_chops = {}
    for name, base_v, p_st, f_rat in [
        ("E5",  v_a, 7.0,  1.26),
        ("F#5", v_a, 9.0,  1.28),
        ("A5",  v_a, 12.0, 1.30),
        ("B5",  v_o, 14.0, 1.28),
        ("C#6", v_e, 16.0, 1.32),
    ]:
        c = formant_pitch_shift_world(base_v, pitch_st=p_st, formant_ratio=f_rat)
        # Crisp staccato envelope
        c = c[: int(0.18 * SR)]
        fade = int(0.012 * SR)
        c[:fade] *= np.linspace(0, 1, fade)
        c[-int(0.04 * SR) :] *= np.linspace(1, 0, int(0.04 * SR))
        soprano_chops[name] = norm_rms(c, -12.0)

    # Smooth soulful R&B vocal chops (warm formant 1.08x, longer silky envelope) for Bridge/Break!
    soul_chops = {}
    for name, base_v, p_st in [("F#4", v_o, -3.0), ("A4", v_a, 0.0), ("B4", v_e, 2.0), ("C#5", v_a, 4.0), ("E5", v_o, 7.0)]:
        c = formant_pitch_shift_world(base_v, pitch_st=p_st, formant_ratio=1.08)
        fade = int(0.025 * SR)
        c[:fade] *= np.linspace(0, 1, fade)
        c[-int(0.06 * SR) :] *= np.linspace(1, 0, int(0.06 * SR))
        soul_chops[name] = norm_rms(c, -13.0)

    # Raw heavily distorted wordless scream (pitch +4 st -> C#5 in F# minor, waveshaped + bandpass grit!)
    sc = formant_pitch_shift_world(scream_raw, pitch_st=4.0, formant_ratio=1.12)
    sc = norm_rms(sc, -10.0)
    sc_dist = np.tanh(sc * 5.5) * 0.85
    bp = butter(2, [700, 6500], btype="bandpass", fs=SR, output="sos")
    sc_dist = norm_rms(sosfiltfilt(bp, sc_dist).astype(np.float32), -11.0)
    sc_dist[: int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))
    sc_dist[-int(0.08 * SR) :] *= np.linspace(1, 0, int(0.08 * SR))

    # Extract pitched-up (+4 st -> F# minor!) Gotye xylophone & flute sparkle one-shots!
    xylo, _ = sf.read(os.path.join(STEM_DIR, "Xylo_01.flac"), dtype="float32")
    x_mono = xylo.mean(axis=1) if xylo.ndim == 2 else xylo
    # Grab a clean xylo phrase around 142-150s and resample by 2^(4/12) -> +4 st pitch!
    x_seg = x_mono[int(142.2 * SR) : int(146.5 * SR)]
    x_up = resample_poly(x_seg.astype(np.float64), 1000, int(round(1000 * (2.0 ** (4.0 / 12.0))))).astype(np.float32)
    x_up = norm_rms(x_up, -14.0)

    flute, _ = sf.read(os.path.join(STEM_DIR, "Flutes_01.flac"), dtype="float32")
    f_mono = flute.mean(axis=1) if flute.ndim == 2 else flute
    f_seg = f_mono[int(142.0 * SR) : int(148.0 * SR)]
    f_up = resample_poly(f_seg.astype(np.float64), 1000, int(round(1000 * (2.0 ** (4.0 / 12.0))))).astype(np.float32)
    f_up = norm_rms(f_up, -15.0)

    return soprano_chops, soul_chops, sc_dist, x_up, f_up


# ===================== MAXIMALIST SYNTH & DRUM ENGINE =====================

def synth_clipped_kick(dur=0.34, punch_hz=190.0, sub_hz=46.25, drive=3.8, hardcore=False):
    """Slamming heavily clipped electro-house / hardcore-tinged kick (tuned to F#1 = 46.25 Hz!)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = sub_hz + (punch_hz - sub_hz) * np.exp(-t / (0.018 if hardcore else 0.024))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / (0.22 if hardcore else 0.13))
    click = rng.standard_normal(n) * np.exp(-t / 0.004) * 0.45
    sig = body + click
    if hardcore:
        sig = np.clip(np.tanh(sig * drive * 1.8) * 1.4, -0.95, 0.95)
    else:
        sig = np.clip(np.tanh(sig * drive) * 1.25, -0.95, 0.95)
    sig[-int(0.015 * SR) :] *= np.linspace(1, 0, int(0.015 * SR))
    return sig.astype(np.float32)


def synth_metallic_snare(dur=0.22, comb_hz=310.0, snap=1.0):
    """Hollow Karplus-Strong comb-filtered metallic snare / pipe clang."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n) * np.exp(-t / 0.045)
    # Comb-filter resonant delay line (metallic hollow clang!)
    delay = max(10, int(SR / comb_hz))
    comb = np.zeros(n, dtype=np.float32)
    comb[:delay] = noise[:delay]
    fb = 0.78
    for i in range(delay, n):
        comb[i] = noise[i] * 0.45 + fb * comb[i - delay]
    body = np.sin(2 * np.pi * (185.0 * np.exp(-t / 0.03) + 120.0) * t) * np.exp(-t / 0.04)
    sig = 0.65 * comb + 0.55 * body + 0.45 * snap * rng.standard_normal(n) * np.exp(-t / 0.012)
    sig = np.tanh(sig * 2.4)
    return sig.astype(np.float32)


def synth_pipe_clang(midi_note=66, dur=0.45):
    """Hollow Karplus-Strong PC Music / SOPHIE metallic pipe clang."""
    n = int(dur * SR)
    f = midi_hz(midi_note)
    delay = max(12, int(SR / f))
    buf = np.zeros(n, dtype=np.float32)
    exc = rng.standard_normal(delay) * np.hanning(delay)
    buf[:delay] = exc
    fb = 0.965
    for i in range(delay, n):
        # Slight allpass/lowpass metallic damping
        buf[i] = fb * (0.72 * buf[i - delay] + 0.28 * buf[i - delay - 1])
    t = np.arange(n) / SR
    # Add inharmonic metallic ring partials
    ring = (np.sin(2 * np.pi * f * 2.76 * t) * 0.3 + np.sin(2 * np.pi * f * 5.4 * t) * 0.15) * np.exp(-t / 0.16)
    sig = np.tanh((buf * 2.2 + ring) * 1.8) * np.exp(-t / 0.32)
    return sig.astype(np.float32)


def synth_plastic_perc(dur=0.055, freq=1400.0):
    """Snapping plastic PC Music / UKG percussion click."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = freq * np.exp(-t / 0.008) + 280.0
    sig = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.012)
    sig += rng.standard_normal(n) * np.exp(-t / 0.004) * 0.35
    return np.tanh(sig * 2.5).astype(np.float32)


def synth_hat(dur=0.06, open_hat=False):
    n = int((0.18 if open_hat else dur) * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n)
    hp = butter(2, 7500, btype="highpass", fs=SR, output="sos")
    sig = sosfilt(hp, noise) * np.exp(-t / (0.08 if open_hat else 0.018))
    return (sig * 0.55).astype(np.float32)


def synth_fm_donk(midi_note, dur=0.22, latex=True):
    """Rubbery, elastic FM 'donk' & latex-snap pluck bass (SOPHIE / bubblegum bass!)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = midi_hz(midi_note)
    # Pitch snap on attack for elastic latex bounce
    f_env = f0 * (1.0 + (0.65 if latex else 0.25) * np.exp(-t / 0.012))
    ph_c = 2 * np.pi * np.cumsum(f_env) / SR
    ph_m = 2 * np.pi * np.cumsum(f_env * 2.0) / SR
    idx = (6.5 if latex else 4.2) * np.exp(-t / 0.045) + 0.6
    sig = np.sin(ph_c + idx * np.sin(ph_m)) * np.exp(-t / (dur * 0.55))
    sig = np.tanh(sig * 2.2)
    sig[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    return sig.astype(np.float32)


def synth_french_electro_stab(midi_note, dur=0.24, drive=4.5):
    """Massive overdriven French-electro / Justice sawtooth & slap-bass stab."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = midi_hz(midi_note)
    sig = np.zeros(n, dtype=np.float32)
    for det in (-0.12, 0.0, 0.14):
        f = f0 * (2.0 ** (det / 12.0))
        sig += 2.0 * ((t * f) % 1.0) - 1.0
    # Add octave-up slap grit
    sig += 0.55 * (2.0 * ((t * f0 * 2.0) % 1.0) - 1.0) * np.exp(-t / 0.05)
    sig *= np.exp(-t / (dur * 0.7))
    # Heavy waveshaping distortion + resonant mid-bite
    sig = np.tanh(sig * drive)
    sig[: int(0.004 * SR)] *= np.linspace(0, 1, int(0.004 * SR))
    sig[-int(0.015 * SR) :] *= np.linspace(1, 0, int(0.015 * SR))
    return sig.astype(np.float32)


def synth_midtempo_growl(midi_note, dur=0.45):
    """Heavy metallic midtempo bass growl (FM + formant bandpass + waveshaper)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = midi_hz(midi_note)
    lfo = 0.5 + 0.5 * np.sin(2 * np.pi * 6.0 * t)
    mod = np.sin(2 * np.pi * f0 * 3.0 * t) * (3.0 + 4.5 * lfo)
    sig = np.sin(2 * np.pi * f0 * t + mod) + 0.5 * (2 * ((t * f0) % 1.0) - 1)
    sig = np.tanh(sig * 4.2) * (1.0 - np.exp(-t / 0.015)) * np.exp(-t / (dur * 0.85))
    return sig.astype(np.float32)


def synth_gliding_808(m1, m2, dur=0.42):
    """Cartoonish gliding 808 sub-bass."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    m_curve = m1 + (m2 - m1) * (1.0 / (1.0 + np.exp(-14.0 * (t / dur - 0.35))))
    f = 440.0 * (2.0 ** ((m_curve - 69.0) / 12.0))
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = np.tanh(np.sin(ph) * 2.2) * np.exp(-t / (dur * 0.9))
    sig[: int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))
    sig[-int(0.02 * SR) :] *= np.linspace(1, 0, int(0.02 * SR))
    return sig.astype(np.float32)


def synth_supersaw_chord(midi_notes, dur, bright=True):
    """Blindingly bright, sugary stereo supersaw chord stack."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), dtype=np.float32)
    detunes = [-0.18, -0.10, -0.04, 0.0, 0.05, 0.11, 0.19]
    pans = [-0.85, -0.55, -0.25, 0.0, 0.25, 0.55, 0.85]
    for m in midi_notes:
        f_base = midi_hz(m)
        for det, pan in zip(detunes, pans):
            f = f_base * (2.0 ** (det / 12.0))
            ph0 = rng.uniform(0, 1)
            saw = 2.0 * ((t * f + ph0) % 1.0) - 1.0
            out[:, 0] += saw * (0.5 - 0.5 * pan)
            out[:, 1] += saw * (0.5 + 0.5 * pan)
    out /= (len(midi_notes) * len(detunes) * 0.45)
    if bright:
        hp = butter(2, 240, btype="highpass", fs=SR, output="sos")
        out[:, 0] = sosfilt(hp, out[:, 0])
        out[:, 1] = sosfilt(hp, out[:, 1])
    att = min(int(0.015 * SR), n // 4)
    rel = min(int(0.04 * SR), n // 3)
    out[:att] *= np.linspace(0, 1, att)[:, None]
    out[-rel:] *= np.linspace(1, 0, rel)[:, None]
    return out.astype(np.float32)


def synth_epiano_chord(midi_notes, dur):
    """Warm nocturnal R&B electric piano (Rhodes FM tine + bell warmth)."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2), dtype=np.float32)
    for idx, m in enumerate(midi_notes):
        f = midi_hz(m)
        tine = np.sin(2 * np.pi * f * t + 1.8 * np.exp(-t / 0.12) * np.sin(2 * np.pi * f * 7.0 * t))
        warm = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(2 * np.pi * f * 2.0 * t)
        note = (0.35 * tine * np.exp(-t / 0.35) + 0.65 * warm * np.exp(-t / 1.4))
        pan = -0.35 + 0.7 * (idx / max(1, len(midi_notes) - 1))
        out[:, 0] += note * (0.5 - 0.35 * pan)
        out[:, 1] += note * (0.5 + 0.35 * pan)
    # Gentle stereo tremolo
    trem = 0.88 + 0.12 * np.sin(2 * np.pi * 3.8 * t)
    out[:, 0] *= trem
    out[:, 1] *= (0.88 + 0.12 * np.cos(2 * np.pi * 3.8 * t))
    out /= max(1, len(midi_notes) * 0.6)
    return out.astype(np.float32)


def synth_bell_pluck(midi_note, dur=0.55, aquatic=False):
    """Sparkling synthetic bell / dreamy aquatic synth pluck."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi_hz(midi_note)
    if aquatic:
        # Dreamy aquatic sine + pitch shimmer + resonant plink
        wob = 1.0 + 0.008 * np.sin(2 * np.pi * 7.0 * t)
        sig = np.sin(2 * np.pi * np.cumsum(f * wob) / SR + 2.2 * np.exp(-t / 0.04) * np.sin(2 * np.pi * f * 2.0 * t))
        sig *= np.exp(-t / 0.22)
    else:
        # Sparkling FM crystal bell
        sig = np.sin(2 * np.pi * f * t + 3.0 * np.exp(-t / 0.08) * np.sin(2 * np.pi * f * 3.5 * t))
        sig += 0.35 * np.sin(2 * np.pi * f * 2.0 * t) * np.exp(-t / 0.18)
        sig *= np.exp(-t / 0.35)
    sig[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    return sig.astype(np.float32)


def synth_8bit_arp(midi_note, dur=0.095):
    """Playful 8-bit chiptune square/pulse arpeggio."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi_hz(midi_note)
    sq = np.where(((t * f) % 1.0) < 0.25, 1.0, -1.0)  # 25% NES duty cycle!
    env = np.exp(-t / (dur * 0.85))
    return (sq * env * 0.45).astype(np.float32)


def synth_rave_lead(midi_note, dur=0.22, screech=True):
    """Screeching high-resonance hyperpop rave lead / dreamy arcade lead."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = midi_hz(midi_note)
    if screech:
        # Detuned saw + FM shriek + hard clip
        s1 = 2 * ((t * f) % 1.0) - 1
        s2 = 2 * ((t * f * 1.008) % 1.0) - 1
        fm = np.sin(2 * np.pi * f * 2.0 * t + 4.0 * np.sin(2 * np.pi * f * 3.0 * t))
        sig = np.tanh((s1 + s2 + 0.7 * fm) * 2.6)
        hp = butter(2, 1100, btype="highpass", fs=SR, output="sos")
        sig = sosfilt(hp, sig) * np.exp(-t / (dur * 0.9))
    else:
        # Dreamy arcade pulse + triangle lead
        s1 = np.where(((t * f) % 1.0) < 0.35, 1.0, -1.0)
        s2 = 2 * np.abs(2 * ((t * f * 1.003) % 1.0) - 1) - 1
        sig = (0.55 * s1 + 0.45 * s2) * np.exp(-t / (dur * 1.1))
    sig[: int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))
    return sig.astype(np.float32)


def synth_laser_zap(f_start=3600.0, f_end=180.0, dur=0.14):
    """Laser-like pitch-bent FM zap."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f_start * ((f_end / f_start) ** (t / dur))
    ph = 2 * np.pi * np.cumsum(f) / SR
    sig = np.sin(ph + 2.5 * np.sin(ph * 1.5)) * np.exp(-t / (dur * 0.6))
    return np.tanh(sig * 2.0).astype(np.float32)


def apply_bitcrush(sig: np.ndarray, bits=5, downsample=8) -> np.ndarray:
    """Bitcrushed buffer-override / pitch-glitch effect."""
    y = sig.copy()
    if downsample > 1:
        idx = (np.arange(len(y)) // downsample) * downsample
        y = y[idx]
    levels = 2 ** bits
    y = np.round(y * levels) / levels
    return y.astype(np.float32)


def apply_tape_stop(sig: np.ndarray) -> np.ndarray:
    """Classic DJ vinyl/tape-stop deceleration curve."""
    n = len(sig)
    # Integral of speed(t) = (1 - t/T)^1.7 -> cumulative read pointer
    t = np.linspace(0, 1, n)
    speed = (1.0 - t) ** 1.8
    pos = np.cumsum(speed)
    pos = pos / (pos[-1] + 1e-9) * (n * 0.45)
    idx = np.clip(pos, 0, n - 1)
    if sig.ndim == 2:
        out = np.stack([np.interp(idx, np.arange(n), sig[:, 0]), np.interp(idx, np.arange(n), sig[:, 1])], axis=1)
    else:
        out = np.interp(idx, np.arange(n), sig)
    out *= (1.0 - t**2)[:, None] if sig.ndim == 2 else (1.0 - t**2)
    return out.astype(np.float32)


def main():
    t0 = time.time()
    print("1. Extracting wordless Kimbra vocal chops, distorted scream, and pitched Gotye motifs...")
    sop_chops, soul_chops, scream_dist, xylo_up, flute_up = extract_wordless_chops()
    print(f"   Extracted chops in {time.time()-t0:.1f}s")

    # Separate buses for crisp sidechain pumping, micro-edits, and mastering!
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    synths_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # Pre-build drum one-shots
    kick_house = synth_clipped_kick(0.32, punch_hz=185, sub_hz=46.25, drive=3.6, hardcore=False)
    kick_hc = synth_clipped_kick(0.36, punch_hz=230, sub_hz=46.25, drive=5.2, hardcore=True)
    snare_met = synth_metallic_snare(0.22, comb_hz=310.0)
    snare_tight = synth_metallic_snare(0.14, comb_hz=520.0, snap=1.3)
    perc_p1 = synth_plastic_perc(0.05, 1600.0)
    perc_p2 = synth_plastic_perc(0.06, 980.0)
    hat_c = synth_hat(0.05, False)
    hat_o = synth_hat(0.16, True)
    pipe_f = synth_pipe_clang(66, 0.42)  # F#4
    pipe_c = synth_pipe_clang(73, 0.38)  # C#5

    # F# minor chord progression (re-harmonizing Gotye's Dm-C-Bb-C -> F#m - E - D - C#m/E!)
    # Roots: F# (42 / 54), E (40 / 52), D (38 / 50), C# (37 / 49)
    chords_rnb = [
        [54, 57, 61, 64, 68],  # F#m9
        [52, 56, 59, 61, 64],  # E6
        [50, 54, 57, 61, 64],  # Dmaj9
        [49, 52, 56, 59, 64],  # C#m7
    ]
    chords_saw = [
        [54, 61, 66, 69, 73],  # F#m bright stack
        [52, 59, 64, 68, 71],  # E major bright
        [50, 57, 62, 66, 69],  # D major bright
        [49, 56, 61, 64, 68],  # C#m bright
    ]
    bass_roots = [42, 40, 38, 37]  # F#2, E2, D2, C#2

    # Iconic "Somebody That I Used To Know" hook intervals transposed +4 st to F# minor!
    # Hook melody notes in F# minor: A4(69), G#4(68), F#4(66), E4(64), C#5(73), B4(71)
    hook_8bit = [66, 69, 73, 76, 73, 69, 68, 71, 76, 73, 71, 68, 66, 69, 73, 78]
    sop_keys = ["F#5", "A5", "C#6", "B5", "A5", "F#5", "E5", "A5"]
    soul_keys = ["F#4", "A4", "C#5", "B4", "E5", "C#5", "A4", "F#4"]

    print("2. Synthesizing 80 bars @ 144 BPM in F# minor...")

    # ==================== SECTION 1: INTRO (Bars 0-12) ====================
    for bar in range(0, 12):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        fade_in = min(1.0, (bar + 1) / 4.0)

        # Warm nocturnal R&B electric piano chords
        ep = synth_epiano_chord(chords_rnb[c_idx], BAR * 0.96)
        add_stereo(synths_bus, ep, b0, gain=0.65 * fade_in)

        # Sparkling synthetic bells + dreamy aquatic synth plucks
        for step in range(16):
            st = b0 + int(round(step * STEP * SR))
            if step in (0, 3, 6, 10, 14):
                m = hook_8bit[(bar * 4 + step) % len(hook_8bit)]
                plk = synth_bell_pluck(m, dur=0.45, aquatic=(step % 2 == 0))
                add_stereo(synths_bus, plk, st, gain=0.32 * fade_in, pan=np.sin(step * 0.8) * 0.65)
            # Playful 8-bit chiptune arpeggios enter bar 4
            if bar >= 4:
                arp_m = chords_saw[c_idx][step % len(chords_saw[c_idx])] + (12 if step % 4 == 3 else 0)
                add_stereo(synths_bus, synth_8bit_arp(arp_m, STEP * 0.85), st, gain=0.18, pan=-0.55 if step % 2 == 0 else 0.55)

        # Pitched Gotye xylophone sparkle motif in Intro (bars 4 & 8)
        if bar in (4, 8):
            add_stereo(synths_bus, xylo_up, b0, gain=0.35, pan=-0.3)

        # Crystalline pitched-up soprano vocal chop arpeggios (enter bar 6)
        if bar >= 6:
            for step in (0, 3, 6, 8, 11, 14):
                st = b0 + int(round(step * STEP * SR))
                ch_k = sop_keys[(bar * 3 + step) % len(sop_keys)]
                add_stereo(vox_bus, sop_chops[ch_k], st, gain=0.48, pan=np.cos(step) * 0.5)

    # ==================== SECTION 2: VERSE / BUILD (Bars 12-28) ====================
    for bar in range(12, 28):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        prog = (bar - 12) / 16.0  # 0 -> 1 build intensity

        # Dead 1-beat pre-drop silence at bar 27 beat 3 -> 4!
        if bar == 27:
            # Accelerating snare + stutter for first 2.5 beats, then tape-stop, then DEAD SILENCE on beat 3.5-4!
            for k in range(10):
                st = b0 + int(round(k * STEP * 0.75 * SR))
                add_stereo(drums_bus, snare_tight, st, gain=0.55 + 0.04 * k)
                add_stereo(vox_bus, sop_chops["C#6"], st, gain=0.45)
            continue

        # Bouncy 2-step UK garage percussion (bars 12-19) -> tight 4-on-the-floor kicks (bars 20-26)
        if bar < 20:
            # 2-step UKG kick pattern: step 0, 10 (syncopated!)
            for s in (0, 10):
                add_stereo(drums_bus, kick_house, b0 + int(round(s * STEP * SR)), gain=0.82)
            # Snapping plastic clicks & UKG shuffle hats
            for s in (4, 12):
                add_stereo(drums_bus, snare_tight, b0 + int(round(s * STEP * SR)), gain=0.68)
            for s in (2, 5, 7, 9, 11, 14, 15):
                add_stereo(drums_bus, perc_p1 if s % 2 == 0 else perc_p2, b0 + int(round(s * STEP * SR)), gain=0.42, pan=(0.4 if s % 3 == 0 else -0.4))
                add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.35, pan=0.35)
        else:
            # Tight 4-on-the-floor kicks + accelerating metallic snare build rolls!
            for beat in range(4):
                add_stereo(drums_bus, kick_house, b0 + int(round(beat * BEAT * SR)), gain=0.90)
            roll_div = 4 if bar < 24 else (8 if bar < 26 else 16)
            for k in range(roll_div):
                st = b0 + int(round((k / roll_div) * BAR * SR))
                add_stereo(drums_bus, snare_met if k % 2 == 0 else snare_tight, st, gain=0.35 + 0.45 * prog)

        # Elastic FM "donk" & latex-snap pluck bass bounce
        root = bass_roots[c_idx]
        for s in (0, 3, 6, 8, 11, 14):
            m = root + (12 if s in (6, 14) else (7 if s == 11 else 0))
            add_stereo(bass_bus, synth_fm_donk(m, STEP * 1.4, latex=True), b0 + int(round(s * STEP * SR)), gain=0.72)

        # Rising sugary supersaw chords
        saw = synth_supersaw_chord(chords_saw[c_idx], BAR * 0.92, bright=True)
        add_stereo(synths_bus, saw, b0, gain=0.25 + 0.48 * prog)

        # Staccato crystalline soprano vocal chops
        for s in (0, 6, 10, 14):
            ch_k = sop_keys[(bar * 2 + s) % len(sop_keys)]
            add_stereo(vox_bus, sop_chops[ch_k], b0 + int(round(s * STEP * SR)), gain=0.52, pan=-0.35 if s % 4 == 0 else 0.35)

        # Breathy exhale riser on bars 24-26
        if bar == 24:
            n_r = int(3.0 * BAR * SR)
            t_r = np.linspace(0, 1, n_r)
            noise_r = rng.standard_normal(n_r) * (t_r ** 2.2) * 0.45
            bp_r = butter(2, [900, 7500], btype="bandpass", fs=SR, output="sos")
            riser = sosfilt(bp_r, noise_r).astype(np.float32)
            add_stereo(fx_bus, riser, b0, gain=0.65)

    # Apply bitcrushed buffer-override stutter at bar 26.5 -> tape-stop on bar 27.0-27.6!
    stut_s = int(round(26.5 * BAR * SR))
    stut_len = int(round(0.5 * BAR * SR))
    slice_16 = synths_bus[stut_s : stut_s + int(STEP * SR)].copy()
    for rep in range(8):
        p = stut_s + rep * int(STEP * SR)
        if p + len(slice_16) < TOTAL_LEN:
            synths_bus[p : p + len(slice_16)] = apply_bitcrush(slice_16, bits=5, downsample=6)

    ts0 = int(round(26.95 * BAR * SR))
    ts1 = int(round(27.55 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, vox_bus):
        bus[ts0:ts1] = apply_tape_stop(bus[ts0:ts1])
        # Dead silence pre-drop! (27.55 -> 28.0)
        bus[ts1 : int(round(28.0 * BAR * SR))] = 0.0

    # ==================== SECTION 3: CHORUS / DROP (Bars 28-48) ====================
    # Explosive, blown-out bubblegum bass, French-electro, complextro & hyperpop rave wall!
    for bar in range(28, 48):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]
        is_second_half = bar >= 38

        # Slamming heavily clipped 4-on-the-floor & hardcore-tinged kicks
        for beat in range(4):
            k_sig = kick_hc if (is_second_half or beat == 0) else kick_house
            add_stereo(drums_bus, k_sig, b0 + int(round(beat * BEAT * SR)), gain=1.05)
        # Hollow metallic snares on 2 & 4 + crunchy open hats on offbeats
        for beat in (1, 3):
            add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.92)
        for s in range(16):
            if s % 4 == 2:
                add_stereo(drums_bus, hat_o, b0 + int(round(s * STEP * SR)), gain=0.45, pan=0.45 if s == 2 else -0.45)
            elif s % 2 == 1:
                add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.32, pan=-0.3)

        # Complextro bass collage: French-electro saw stabs + rubbery FM donks + midtempo growls + gliding 808s!
        add_stereo(bass_bus, synth_french_electro_stab(root, STEP * 2.2, drive=4.8), b0, gain=0.95)
        add_stereo(bass_bus, synth_fm_donk(root + 12, STEP * 1.5, latex=True), b0 + int(round(3 * STEP * SR)), gain=0.88, pan=-0.25)
        add_stereo(bass_bus, synth_midtempo_growl(root, STEP * 2.5), b0 + int(round(6 * STEP * SR)), gain=0.82)
        add_stereo(bass_bus, synth_gliding_808(root - 12, root - 5 if bar % 2 == 0 else root - 10, STEP * 3.5), b0 + int(round(9 * STEP * SR)), gain=0.95)
        add_stereo(bass_bus, synth_french_electro_stab(root + 7, STEP * 1.8, drive=5.2), b0 + int(round(13 * STEP * SR)), gain=0.88, pan=0.25)

        # Hollow Karplus-Strong metallic pipe clangs & laser FM zaps!
        add_stereo(drums_bus, pipe_f if bar % 2 == 0 else pipe_c, b0 + int(round(5 * STEP * SR)), gain=0.72, pan=-0.6)
        if bar % 2 == 1:
            add_stereo(fx_bus, synth_laser_zap(4200, 160, 0.14), b0 + int(round(14 * STEP * SR)), gain=0.58, pan=0.65)

        # Blindingly bright sugary supersaw chord stabs
        saw = synth_supersaw_chord(chords_saw[c_idx], BAR * 0.95, bright=True)
        add_stereo(synths_bus, saw, b0, gain=0.78)

        # Screeching high-resonance hyperpop rave lead playing the F# minor hook!
        lead_pat = [(0, 73), (2, 73), (3, 76), (6, 73), (8, 71), (10, 69), (12, 68), (14, 71)]
        for s, m in lead_pat:
            if is_second_half or s in (0, 3, 6, 10, 14):
                add_stereo(synths_bus, synth_rave_lead(m + (12 if is_second_half and s == 3 else 0), STEP * 1.6, screech=True), b0 + int(round(s * STEP * SR)), gain=0.45, pan=np.sin(s) * 0.45)

        # Staccato crystalline Kimbra soprano vocal chops + rapid stutters!
        for s in (0, 3, 6, 8, 10, 12, 14, 15):
            if s in (14, 15) and bar % 2 == 0:
                continue
            ch_k = sop_keys[(bar + s) % len(sop_keys)]
            add_stereo(vox_bus, sop_chops[ch_k], b0 + int(round(s * STEP * SR)), gain=0.65, pan=-0.4 if s % 2 == 0 else 0.4)

        # Raw heavily distorted Kimbra wordless scream hitting on Drop 1 (bar 28), Drop 1B (bar 36), and bar 44!
        if bar in (28, 36, 44):
            add_stereo(vox_bus, scream_dist, b0, gain=0.78)

    # ==================== SECTION 4: BRIDGE / BREAK (Bars 48-62) ====================
    # Abrupt genre whiplash into glossy, silky breakdown: bright sidechained supersaws,
    # dreamy arcade lead, soulful formant-shifted vocal chops, future-funk UKG groove + Gotye flutes/xylo!
    for bar in range(48, 62):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        # Glossy bright supersaws + warm R&B e-piano
        add_stereo(synths_bus, synth_supersaw_chord(chords_saw[c_idx], BAR * 0.96, bright=True), b0, gain=0.62)
        add_stereo(synths_bus, synth_epiano_chord(chords_rnb[c_idx], BAR * 0.96), b0, gain=0.52)

        # Bouncy future-funk house / UKG percussion (enter bar 50)
        if bar >= 50:
            for s in (0, 4, 8, 12) if bar >= 54 else (0, 10):
                add_stereo(drums_bus, kick_house, b0 + int(round(s * STEP * SR)), gain=0.78)
            for s in (4, 12):
                add_stereo(drums_bus, snare_tight, b0 + int(round(s * STEP * SR)), gain=0.65)
            for s in range(16):
                if s % 2 == 1:
                    add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.32, pan=0.35 if s % 4 == 1 else -0.35)
                if s in (3, 7, 11, 14):
                    add_stereo(drums_bus, perc_p1, b0 + int(round(s * STEP * SR)), gain=0.35, pan=-0.45)
            # Funky octave-bounce sub/pluck bass
            for s in (0, 3, 6, 8, 10, 14):
                add_stereo(bass_bus, synth_fm_donk(root + (12 if s in (6, 14) else 0), STEP * 1.4, latex=False), b0 + int(round(s * STEP * SR)), gain=0.65)

        # Dreamy arcade synth lead
        for s, m in [(0, 73), (3, 76), (6, 78), (10, 76), (12, 73), (14, 71)]:
            add_stereo(synths_bus, synth_rave_lead(m, STEP * 1.8, screech=False), b0 + int(round(s * STEP * SR)), gain=0.36, pan=0.35)

        # Soulful formant-shifted Kimbra vocal chop melodies!
        for s in (0, 4, 8, 11):
            sk = soul_keys[(bar * 2 + s // 4) % len(soul_keys)]
            add_stereo(vox_bus, soul_chops[sk], b0 + int(round(s * STEP * SR)), gain=0.68, pan=-0.25 if s % 8 == 0 else 0.25)

        # Re-pitched Gotye Flutes & Xylophone sparkles in the breakdown!
        if bar in (48, 56):
            add_stereo(synths_bus, flute_up, b0, gain=0.38, pan=0.4)
        if bar == 52:
            add_stereo(synths_bus, xylo_up, b0, gain=0.36, pan=-0.4)

    # ==================== SECTION 5: OUTRO / DARIACORE SURGE (Bars 62-80) ====================
    # Frantic final dariacore, hyperflip & bubblegum bass surge -> bitcrushed pitch-glitch shred (bar 75)
    # -> abrupt cut into fading shimmering pads & lo-fi radio static (bars 76-80)!
    for bar in range(62, 76):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        # Bar 68-69: crushing half-time dubstep fill!
        if bar in (68, 69):
            add_stereo(drums_bus, kick_hc, b0, gain=1.15)
            add_stereo(drums_bus, snare_met, b0 + int(round(2 * BEAT * SR)), gain=1.15)
            add_stereo(drums_bus, pipe_f, b0 + int(round(2 * BEAT * SR)), gain=0.85)
            add_stereo(bass_bus, synth_midtempo_growl(root - 12, BEAT * 2.0), b0, gain=1.05)
            add_stereo(bass_bus, synth_gliding_808(root - 5, root - 12, BEAT * 1.9), b0 + int(round(2 * BEAT * SR)), gain=1.05)
            add_stereo(vox_bus, scream_dist, b0, gain=0.82)
            continue

        # Slamming hardcore-tinged kicks + rapid metallic clangs
        for beat in range(4):
            add_stereo(drums_bus, kick_hc, b0 + int(round(beat * BEAT * SR)), gain=1.10)
        for beat in (1, 3):
            add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.95)
        for s in (2, 7, 11, 15):
            add_stereo(drums_bus, pipe_c if s % 2 == 0 else pipe_f, b0 + int(round(s * STEP * SR)), gain=0.68, pan=np.sin(s * 2) * 0.7)

        # Chaotic pitch-bent bass chops + FM donks + French-electro stabs
        for s in (0, 2, 4, 7, 9, 12, 14):
            if s % 4 == 0:
                add_stereo(bass_bus, synth_french_electro_stab(root + (7 if s == 12 else 0), STEP * 1.6, drive=5.5), b0 + int(round(s * STEP * SR)), gain=0.92)
            elif s % 3 == 0:
                add_stereo(bass_bus, synth_gliding_808(root - 12, root, STEP * 2.2), b0 + int(round(s * STEP * SR)), gain=0.90)
            else:
                add_stereo(bass_bus, synth_fm_donk(root + 12, STEP * 1.2, latex=True), b0 + int(round(s * STEP * SR)), gain=0.85, pan=-0.3 if s < 8 else 0.3)

        # Rapid-fire soprano vocal stutters & screeching rave leads + laser zaps!
        add_stereo(synths_bus, synth_supersaw_chord(chords_saw[c_idx], BAR * 0.94, bright=True), b0, gain=0.75)
        for s in range(0, 16, 2):
            ch_k = sop_keys[(bar * 5 + s) % len(sop_keys)]
            add_stereo(vox_bus, sop_chops[ch_k][: int(0.09 * SR)], b0 + int(round(s * STEP * SR)), gain=0.68, pan=np.cos(s * 1.3) * 0.65)
            add_stereo(synths_bus, synth_rave_lead(hook_8bit[(bar + s) % len(hook_8bit)] + 12, STEP * 1.1, screech=True), b0 + int(round(s * STEP * SR)), gain=0.38, pan=-np.cos(s) * 0.5)
        if bar % 2 == 0:
            add_stereo(fx_bus, synth_laser_zap(5200, 140, 0.12), b0 + int(round(13 * STEP * SR)), gain=0.62, pan=-0.65)
        if bar == 62:
            add_stereo(vox_bus, scream_dist, b0, gain=0.85)

    # Bitcrushed pitch-glitch shred on Bar 75 (final bar before abrupt cut!)
    g0 = int(round(75.0 * BAR * SR))
    g1 = int(round(76.0 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, vox_bus):
        seg = bus[g0:g1].copy()
        # Rapidly accelerating buffer-override stutter + heavy bitcrush!
        out_g = np.zeros_like(seg)
        pos = 0
        chunk_sz = int(0.11 * SR)
        while pos < len(seg):
            sl = seg[pos : pos + chunk_sz]
            sl_c = apply_bitcrush(sl, bits=4, downsample=10)
            end = min(len(seg), pos + len(sl_c))
            out_g[pos:end] = sl_c[: end - pos]
            pos += chunk_sz
            chunk_sz = max(int(0.018 * SR), int(chunk_sz * 0.84))
        bus[g0:g1] = out_g

    # Abrupt cut at Bar 76 -> Fading shimmering atmospheric pads + lo-fi radio static (Bars 76-80)!
    out_s0 = int(round(76.0 * BAR * SR))
    out_len = TOTAL_LEN - out_s0
    t_out = np.arange(out_len) / SR
    pad_out = synth_supersaw_chord([54, 61, 66, 68, 73, 76], out_len / SR, bright=False)
    lp_pad = butter(2, 1800, btype="lowpass", fs=SR, output="sos")
    pad_out[:, 0] = sosfiltfilt(lp_pad, pad_out[:, 0])
    pad_out[:, 1] = sosfiltfilt(lp_pad, pad_out[:, 1])
    pad_env = np.exp(-t_out / 2.6) * (1.0 - np.exp(-t_out / 0.15))
    pad_out *= pad_env[:, None] * 0.55

    # Lo-fi radio static texture (bandpass crackle + vinyl hiss)
    static = rng.standard_normal((out_len, 2)).astype(np.float32)
    bp_st = butter(2, [900, 4800], btype="bandpass", fs=SR, output="sos")
    static[:, 0] = sosfilt(bp_st, static[:, 0])
    static[:, 1] = sosfilt(bp_st, static[:, 1])
    crackle = (rng.random(out_len) > 0.997).astype(np.float32) * rng.uniform(-0.8, 0.8, out_len)
    static[:, 0] += crackle
    static[:, 1] += crackle * 0.7
    static *= (0.14 * np.exp(-t_out / 3.8))[:, None]
    fx_bus[out_s0:] += pad_out + static

    # ==================== SIDECHAIN PUMPING + REVERB + MASTERING ====================
    print("3. Applying industrial-strength sidechain pumping, glossy reverb & brickwall mastering...")

    # Build 4-on-the-floor pumping sidechain envelope during Drop (28-48), Bridge (50-62), & Outro (62-76)
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in range(28, 76):
        if bar in (48, 49, 68, 69):
            continue
        depth = 0.82 if (28 <= bar < 48 or bar >= 62) else 0.58  # industrial pumping in drop/outro!
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            n_b = int(round(BEAT * SR))
            s1 = min(TOTAL_LEN, s0 + n_b)
            t_b = np.linspace(0, 1, s1 - s0)
            sc_env[s0:s1] = 1.0 - depth * np.exp(-t_b * 5.2)

    synths_bus *= sc_env[:, None]
    vox_bus *= (0.35 + 0.65 * sc_env)[:, None]

    # Glossy plastic reverb send on synths + vocals
    ir_l, ir_r = make_reverb_ir(rt60=1.45, predelay_ms=16.0, hp=350.0, lp=11000.0)
    rev_in = synths_bus * 0.22 + vox_bus * 0.28
    rev_l = fftconvolve(rev_in[:, 0], ir_l, mode="full")[:TOTAL_LEN]
    rev_r = fftconvolve(rev_in[:, 1], ir_r, mode="full")[:TOTAL_LEN]
    reverb_bus = np.stack([rev_l, rev_r], axis=1).astype(np.float32)
    # Mute reverb cleanly during pre-drop dead silence (27.55-28.0) & abrupt outro cut (76.0)!
    reverb_bus[ts1 : int(round(28.0 * BAR * SR))] = 0.0
    reverb_bus[out_s0 : out_s0 + int(0.08 * SR)] *= np.linspace(1, 0, int(0.08 * SR))[:, None]

    # Balance stems with crisp maximalist contrast!
    drums_n = norm_rms(drums_bus, -11.5)
    bass_n = norm_rms(bass_bus, -12.5)
    synths_n = norm_rms(synths_bus, -14.0)
    vox_n = norm_rms(vox_bus, -13.0)
    fx_n = norm_rms(fx_bus, -17.5)
    rev_n = norm_rms(reverb_bus, -19.5)

    # Keep outro pad/static clean and audible after bar 76
    mix = drums_n + bass_n + synths_n + vox_n + fx_n + rev_n
    mix[out_s0:] = fx_bus[out_s0:] * 0.95

    # Hyper-polished wall-of-plastic master polish: subtle air shelf + hard-clipping brickwall limiter!
    air_sos = butter(2, 8500, btype="highpass", fs=SR, output="sos")
    mix[:, 0] += 0.14 * sosfiltfilt(air_sos, mix[:, 0])
    mix[:, 1] += 0.14 * sosfiltfilt(air_sos, mix[:, 1])

    mix = norm_rms(mix, -9.2)
    # Intentional blown-out brickwall limiting / hard clip sheen (hyperpop / French-electro loud!)
    mix = np.clip(np.tanh(mix * 1.15) * 0.96, -0.96, 0.96).astype(np.float32)

    out_mp3 = os.path.join(ART_DIR, "gotye_maximalist_144bpm_remix.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    # Spectral audit
    mono = mix[:out_s0].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved maximalist remix: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance (active track):")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
