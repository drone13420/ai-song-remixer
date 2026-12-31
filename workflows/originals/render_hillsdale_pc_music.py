"""
"5,000 PARKING SPACES (HILLSDALE 1957)" — 160 BPM, F# Major (PC Music / Bubblegum Bass / Hyperpop)
==================================================================================================
Maximalist glossy PC Music / Bubblegum Bass track pairing Real Vital (`vitalium.vst3`)
supersaws, elastic FM donk basses, Karplus-Strong hollow metallic pipe clangs, clipped
gliding 808s, and bitcrushed buffer-override stutters with non-singing 1957 archival
English narration from Prelinger Archives `Shopping1957` ("Shopping Can Be Fun").

Pipeline:
  - Vocals: Two-stage Demucs (`htdemucs`) -> DeepFilterNet3 denoised speech +
    formant-crisp `+2.5 st` Rubberband R3 PC Music sheen + `NoiseGate` + glossy
    dotted-8th delay + bright plate + smooth RMS vocal-pocket ducking
  - Synths: Real Vital VST3 (`vital_pc_supersaw`, `vital_bubblegum_donk`,
    `vital_crystal_pluck`, `vital_rave_screech`) + Karplus-Strong metallic pipe snare
  - Master: 6-Stage Real Linux VST3 Master (`-6.5 LUFS`)
  - QA: Built-in post-render Whisper (`vocal_qa.verify_vocal_transcript`) word check!
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import _run_vst3, master_track_vst3
from ai_song_remixer.synth import patch_karplus_glass_harp, patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track
from ai_song_remixer.vocal_qa import verify_vocal_transcript, format_qa_summary

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
VOX_SRC = os.environ.get(
    "AI_REMIXER_VOX_WAV",
    os.path.join(OUT_DIR, "scratch", "pcmusic_vox", "shopping_vox_clean.wav"),
)
STEM_DIR = os.path.join(OUT_DIR, "scratch", "hillsdale_stems")
os.makedirs(STEM_DIR, exist_ok=True)

SR = 44100
BPM = 160.0
BEAT = 60.0 / BPM           # 0.375 s
BAR = BEAT * 4.0            # 1.500 s
STEP = BEAT / 4.0           # 0.09375 s
EIGHTH = BEAT / 2.0         # 0.1875 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 96.0 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1957)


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


def synth_pc_kick(dur: float = 0.24) -> np.ndarray:
    """Slamming clipped bubblegum-bass / hyperpop four-on-the-floor kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 48.0 + 210.0 * np.exp(-t / 0.011)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.085)
    click = np.sin(2.0 * np.pi * 3600.0 * t) * np.exp(-t / 0.0022) * 0.55
    return np.clip(np.tanh((body + click) * 3.2) * 1.15, -0.98, 0.98).astype(np.float32)


def synth_sophie_pipe_snare(dur: float = 0.28, freq: float = 370.0) -> np.ndarray:
    """Hollow comb-filtered SOPHIE metallic pipe clang + plastic snap snare."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    # Inharmonic metallic pipe modes + short comb resonance
    m1 = np.sin(2.0 * np.pi * freq * t) * np.exp(-t / 0.065)
    m2 = np.sin(2.0 * np.pi * (freq * 2.41) * t) * np.exp(-t / 0.045) * 0.65
    m3 = np.sin(2.0 * np.pi * (freq * 3.92) * t) * np.exp(-t / 0.032) * 0.45
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [2200.0, 12500.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.055)
    raw = (0.85 * m1 + 0.55 * m2 + 0.45 * m3 + 0.90 * snap).astype(np.float32)
    # Short metallic comb delay (~3.4 ms)
    d = int(0.0034 * SR)
    out = raw.copy()
    for k in range(1, 5):
        if k * d < n:
            out[k * d :] += raw[: n - k * d] * (0.48 ** k)
    return np.tanh(out * 2.2).astype(np.float32)


def synth_gliding_808(f0: float, f1: float, dur: float) -> np.ndarray:
    """Cartoonish gliding clipped 808 sub-bass."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = f0 + (f1 - f0) * (1.0 - np.exp(-t / 0.055))
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    sig = np.sin(phase) * np.exp(-t / max(dur * 0.85, 0.08))
    return np.tanh(sig * 2.4).astype(np.float32)


def bitcrush_stutter(seg: np.ndarray, bits: int = 5, hold: int = 10) -> np.ndarray:
    """PC Music / hyperpop bitcrushed buffer-override texture."""
    s = seg.copy()
    s = s[::hold]
    s = np.repeat(s, hold, axis=0)[: len(seg)]
    levels = float(2 ** bits)
    return (np.round(s * levels) / levels).astype(np.float32)


def pitch_shift_r3(mono: np.ndarray, semitones: float, tempo: float = 1.0) -> np.ndarray:
    if abs(semitones) < 1e-3 and abs(tempo - 1.0) < 1e-3:
        return mono.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.wav")
        out = os.path.join(td, "out.wav")
        sf.write(inp, mono.astype(np.float32), SR, subtype="PCM_16")
        cmd = ["rubberband", "-3", "--formant", "-p", f"{semitones:.2f}"]
        if abs(tempo - 1.0) >= 1e-3:
            cmd += ["-T", f"{tempo:.4f}"]
        cmd += [inp, out]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        y, _ = sf.read(out, dtype="float32")
        return y.mean(axis=1) if y.ndim > 1 else y


def slice_phrase(vox_mono: np.ndarray, t0: float, t1: float, semitones: float = 2.5, fade_ms: float = 20.0) -> np.ndarray:
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(vox_mono), int(round(t1 * SR)))
    seg = vox_mono[i0:i1].copy()
    if len(seg) < 100:
        return np.zeros(0, dtype=np.float32)
    seg = pitch_shift_r3(seg, semitones)
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    seg = seg * (0.18 / max(rms, 1e-5))
    nf = min(int(round(fade_ms * 0.001 * SR)), len(seg) // 4)
    if nf > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, nf, dtype=np.float32)))
        seg[:nf] *= ramp
        seg[-nf:] *= ramp[::-1]
    return seg.astype(np.float32)


def main():
    t0 = time.time()
    print(f"=== Rendering 5,000 PARKING SPACES (HILLSDALE 1957) — 160 BPM F# Major PC Music ({N_BARS} bars) ===")

    # 1. DRUMS & PLASTIC PERCUSSION + GLIDING 808 SUB
    print("1/6 Synthesizing slamming hyperpop kicks, SOPHIE metallic pipe clangs & gliding 808s...")
    drums = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    sub808 = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_hits = []

    kick_h = synth_pc_kick()
    pipe_lo = synth_sophie_pipe_snare(freq=369.99)   # F#4 tuned metallic pipe!
    pipe_hi = synth_sophie_pipe_snare(freq=554.37)   # C#5 tuned metallic pipe!

    # F# Major euphoric progression: F#Maj9 -> D#m9 -> BMaj9 -> C#9 (MIDI roots: 42, 39, 35, 37)
    root_midi = [42, 39, 35, 37]
    midi_to_hz = lambda m: 440.0 * (2.0 ** ((m - 69) / 12.0))

    for bar in range(N_BARS):
        bt = bar * BAR
        is_intro = 0 <= bar < 8
        is_drop1 = 8 <= bar < 24
        is_break = 24 <= bar < 32
        is_build = 32 <= bar < 40
        is_drop2 = 40 <= bar < 56
        is_outro = 56 <= bar < 64

        # Pre-drop dead silence on final 2 beats of Bar 7 and Bar 39!
        if bar in (7, 39):
            # Accelerating metallic snare roll on beats 0..2, then dead silence!
            for s in range(8):
                add_stereo(drums, pipe_hi, bt + s * (BEAT / 4.0), gain=0.45 + 0.07 * s, pan=(-0.25 if s % 2 else 0.25))
            continue

        if is_intro:
            if bar >= 4:
                for b in range(4):
                    add_stereo(drums, kick_h, bt + b * BEAT, gain=0.72)
                    kick_hits.append(bt + b * BEAT)
            for e in range(8):
                h = patch_metallic_909_hat(dur=0.032, open_hat=False)
                add_stereo(drums, h, bt + e * EIGHTH, gain=0.20, pan=0.18 if e % 2 else -0.18)
            continue

        if is_break:
            # Half-time dreamy bubble-groove
            add_stereo(drums, kick_h, bt, gain=0.82)
            kick_hits.append(bt)
            add_stereo(drums, pipe_hi, bt + 2.0 * BEAT, gain=0.78, pan=0.0)
            continue

        if is_build:
            # Rising 4x4 kick + accelerating plastic snare roll in bars 36-38
            for b in range(4):
                add_stereo(drums, kick_h, bt + b * BEAT, gain=0.85)
                kick_hits.append(bt + b * BEAT)
            if bar >= 36:
                n_hits = 8 if bar < 38 else 16
                for s in range(n_hits):
                    add_stereo(drums, pipe_lo, bt + s * (BAR / n_hits), gain=0.35 + 0.45 * (s / n_hits))
            continue

        if is_outro:
            if bar < 60:
                for b in range(4):
                    add_stereo(drums, kick_h, bt + b * BEAT, gain=0.75 * (1.0 - (bar - 56) * 0.18))
                    kick_hits.append(bt + b * BEAT)
            continue

        # DROPS 1 & 2: Slamming 4-on-the-floor + SOPHIE metallic pipe clangs + gliding 808 + snappy hats!
        for b in range(4):
            tk = bt + b * BEAT
            add_stereo(drums, kick_h, tk, gain=1.08)
            kick_hits.append(tk)
        add_stereo(drums, pipe_lo, bt + 1.0 * BEAT, gain=0.96, pan=-0.06)
        add_stereo(drums, pipe_hi, bt + 3.0 * BEAT, gain=1.02, pan=+0.06)
        if bar % 2 == 1:
            add_stereo(drums, pipe_hi, bt + 3.5 * BEAT, gain=0.68, pan=0.22)

        for s in range(16):
            is_open = (s in (2, 10)) and is_drop2
            h = patch_metallic_909_hat(dur=0.11 if is_open else 0.028, open_hat=is_open)
            add_stereo(drums, h, bt + s * STEP, gain=0.32 if (s % 2 == 0) else 0.18, pan=-0.22 if (s % 2) else 0.22)

        # Gliding clipped 808 sub on Beats 1 & 2.5
        r_hz = midi_to_hz(root_midi[bar % 4] - 12)
        next_hz = midi_to_hz(root_midi[(bar + 1) % 4] - 12)
        add_stereo(sub808, synth_gliding_808(r_hz, r_hz, BEAT * 1.4), bt + 0.0 * BEAT, gain=0.78)
        add_stereo(sub808, synth_gliding_808(r_hz, next_hz if (bar % 2 == 1) else r_hz * 1.5, BEAT * 1.3), bt + 2.5 * BEAT, gain=0.72)

    drums_bus = norm_rms(drums, -9.2)
    sub_bus = norm_rms(sub808, -11.5)

    # 2. REAL VITAL VST3: Blindingly Bright Supersaws, Rubbery FM Donk Bass, Crystal Plucks & Rave Screech!
    print("2/6 Rendering Real Vital VST3 (supersaws, bubblegum donk, crystal plucks & screech lead)...")
    # F# Major 9th chord stacks: F#Maj9, D#m9, BMaj9, C#9
    chords = [
        [54, 58, 61, 65, 68],  # F#Maj9
        [51, 54, 58, 61, 65],  # D#m9
        [47, 51, 54, 58, 61],  # BMaj9
        [49, 53, 56, 59, 63],  # C#9
    ]
    arp_notes = [
        [66, 70, 73, 77, 80, 77, 73, 70],  # F#
        [63, 66, 70, 73, 77, 73, 70, 66],  # D#m
        [71, 75, 78, 82, 85, 82, 78, 75],  # B
        [73, 77, 80, 82, 85, 82, 80, 77],  # C#
    ]
    screech_4bar = [
        [(0, 85, 1.5), (2, 82, 1.5), (4, 80, 2.0), (8, 85, 1.5), (10, 87, 1.5), (12, 85, 3.0)],
        [(0, 82, 1.5), (2, 80, 1.5), (4, 78, 2.0), (8, 82, 1.5), (10, 85, 1.5), (12, 82, 3.0)],
        [(0, 83, 1.5), (2, 82, 1.5), (4, 78, 2.0), (8, 83, 1.5), (10, 85, 1.5), (12, 87, 3.0)],
        [(0, 85, 2.0), (4, 82, 2.0), (8, 80, 2.0), (12, 82, 3.0)],
    ]

    saw_notes, donk_notes, pluck_notes, screech_notes = [], [], [], []
    harp_buf = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    for bar in range(N_BARS):
        bt = bar * BAR
        is_drop = (8 <= bar < 24) or (40 <= bar < 56)
        is_drop2 = 40 <= bar < 56
        is_intro = 0 <= bar < 8
        is_break = 24 <= bar < 32
        is_build = 32 <= bar < 40
        is_outro = 56 <= bar < 64
        ch = chords[bar % 4]
        rm = root_midi[bar % 4]

        if bar in (7, 39):
            continue  # Dead pre-drop silence!

        # Sparkling Crystal Pluck & Karplus Glass Harp in Intro, Break, Build & Outro
        if is_intro or is_break or is_build or is_outro:
            arp = arp_notes[bar % 4]
            for e, nm in enumerate(arp):
                pluck_notes.append((bt + e * EIGHTH, EIGHTH * 0.85, nm, 92))
                if e % 2 == 0 and (is_intro or is_outro):
                    add_stereo(harp_buf, patch_karplus_glass_harp(nm, 0.35), bt + e * EIGHTH, gain=0.22, pan=-0.35 if e % 4 == 0 else 0.35)

        # Blindingly bright Vital PC Supersaw chords in Drops & Build!
        if is_drop or is_build:
            for nm in ch:
                saw_notes.append((bt, BAR * 0.94, nm + 12, 98 if is_drop else 78))

        # Elastic offbeat FM Donk bass in Drops!
        if is_drop:
            for b in range(4):
                donk_notes.append((bt + (b + 0.5) * BEAT, EIGHTH * 0.82, rm + 12, 108))

        # Screeching hyperpop rave counter-lead in Final Drop!
        if is_drop2:
            for st, nm, d_st in screech_4bar[bar % 4]:
                screech_notes.append((bt + st * STEP, d_st * STEP * 0.85, nm, 86))

    saw_bus = norm_rms(render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, sr=SR), -11.4)
    donk_bus = norm_rms(render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, sr=SR), -10.8)
    pluck_bus = norm_rms(render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, sr=SR), -13.5)
    screech_bus = norm_rms(render_vital_track("vital_rave_screech", screech_notes, TOTAL_DUR, sr=SR), -16.8)
    harp_bus = norm_rms(harp_buf, -18.0)

    # 3. NON-SINGING 1957 ARCHIVAL ENGLISH VOCALS (Shopping1957 — Demucs + DeepFilterNet3 cleaned!)
    print("3/6 Slicing & processing 1957 Hillsdale mall narration (+2.5 st PC Music sheen)...")
    vox_src, vsr = sf.read(VOX_SRC, dtype="float32")
    assert vsr == SR
    vox_mono = vox_src.mean(axis=1) if vox_src.ndim > 1 else vox_src

    # Exact word-level timestamps from shopping_words.json + generous 350-450ms consonant tails!
    cues = [
        # Intro (Bars 0-8)
        (0.5,   15.40, 18.20, 2.5, 1.00, "Yes this is Hillsdale"),
        (3.5,   22.62, 24.95, 2.5, 1.00, "some of the nation's great department stores"),
        # Drop 1 (Bars 8-24)
        (8.5,   46.30, 51.50, 2.5, 1.05, "The central mall is flanked by a well-balanced selection of retail stores in every field"),
        (12.5,  54.62, 58.15, 2.5, 1.08, "the most complete comparative shopping in the entire area"),
        (16.0,  58.60, 60.75, 2.5, 1.08, "And there is plenty of free parking"),
        (18.5,  60.82, 63.90, 2.5, 1.12, "over 5,000 individual parking spaces"),
        (21.5,  89.60, 93.15, 2.5, 1.08, "76 fine stores in all at the present time"),
        # Glossy Mall Intercom Break (Bars 24-32)
        (24.5, 126.68, 131.25, 2.5, 1.02, "One of the gayest attractions at Hillsdale is the fabulous farmer's market"),
        (28.5, 131.78, 135.90, 2.5, 1.05, "throngs of people day and night for dining and food shopping"),
        # Build 2 (Bars 32-40)
        (34.0,  93.24, 95.95, 3.0, 1.10, "which will expand to approximately 100"),
        # Final Maximalist Drop (Bars 40-56)
        (40.5, 120.60, 125.35, 2.5, 1.08, "The major department store in the center is the magnificent three-story Macy operation"),
        (45.0,  60.82, 63.90, 3.0, 1.15, "over 5,000 individual parking spaces"),
        (48.5,  54.62, 58.15, 2.5, 1.10, "the most complete comparative shopping in the entire area"),
        (52.5,  15.40, 18.20, 3.5, 1.12, "Yes this is Hillsdale"),
        # Outro (Bars 56-64)
        (57.0,  58.60, 60.75, 2.5, 0.95, "And there is plenty of free parking"),
    ]

    vox_dry = np.zeros(TOTAL_LEN, dtype=np.float32)
    qa_cues = []
    for bar_pos, s0, s1, pst, g, expected_text in cues:
        seg = slice_phrase(vox_mono, s0, s1, semitones=pst)
        t_start = bar_pos * BAR
        i0 = int(round(t_start * SR))
        i1 = min(TOTAL_LEN, i0 + len(seg))
        if i1 > i0:
            vox_dry[i0:i1] += seg[: i1 - i0] * g
            qa_cues.append((t_start, i1 / SR, expected_text))

    # Glossy Hyperpop / PC Music Vocal FX Chain (clean NoiseGate -> bright crisp presence -> dotted-8th stereo delay -> glossy plate)
    vox_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=190.0),
        pb.NoiseGate(threshold_db=-46.0, ratio=6.0, attack_ms=3.0, release_ms=180.0),
        pb.PeakFilter(cutoff_frequency_hz=2800.0, gain_db=3.5, q=0.9),
        pb.HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=3.0),
        pb.Compressor(threshold_db=-16.0, ratio=3.5, attack_ms=5.0, release_ms=80.0),
        pb.LowpassFilter(cutoff_frequency_hz=12500.0),
    ])(vox_dry[np.newaxis, :], SR)[0].astype(np.float32)

    vox_st = np.stack([vox_fx, vox_fx], axis=1)
    vox_del = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_st,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.24, "dry_wet": 0.14},
    )
    vox_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        vox_del,
        SR,
        {"dry_level": 88.0, "early_level": 12.0, "late_level": 20.0, "decay_s": 0.95, "low_cut_hz": 200.0, "high_cut_hz": 11500.0},
    )
    meter = pyln.Meter(SR)
    cur_vlufs = float(meter.integrated_loudness(vox_wet.astype(np.float64)))
    vox_bus = (vox_wet * (10.0 ** ((-11.2 - cur_vlufs) / 20.0))).astype(np.float32)

    # 4. INDUSTRIAL SIDECHAIN PUMPING + VOCAL-POCKET DUCKING + BITCRUSHED GLITCH TRANSITIONS
    print("4/6 Mixing with industrial 82% sidechain pumping, vocal-pocket ducking & glitch cuts...")
    sc = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_n = int(0.115 * SR)
    curve = 1.0 - np.exp(-np.linspace(0.0, 5.2, duck_n, dtype=np.float32))
    for tk in kick_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_n)
        if i1 > i0:
            sc[i0:i1] = np.minimum(sc[i0:i1], curve[: i1 - i0])
    pump_heavy = (0.18 + 0.82 * sc)[:, np.newaxis]
    pump_med = (0.45 + 0.55 * sc)[:, np.newaxis]

    # Smooth RMS vocal-pocket ducking (-3.0 dB on supersaws & screech while narrator speaks!)
    venv = np.sqrt(uniform_filter1d(vox_dry ** 2, size=int(0.14 * SR)) + 1e-12)
    venv = np.clip(venv / (np.percentile(venv[venv > 1e-3], 85) + 1e-6), 0.0, 1.0)
    vd = (1.0 - 0.30 * venv)[:, np.newaxis].astype(np.float32)

    inst_mix = (
        drums_bus * 1.02
        + sub_bus * pump_med * 0.96
        + donk_bus * pump_med * 0.98
        + saw_bus * pump_heavy * vd * 0.92
        + pluck_bus * vd * 0.85
        + screech_bus * pump_med * vd * 0.72
        + harp_bus * 0.85
    )

    # Bitcrushed buffer-override glitch cuts at end of Drop 1 (bar 23.5) and Outro (bars 60-63)!
    for g_start, g_dur in [(23.5 * BAR, 0.5 * BAR), (60.0 * BAR, 2.0 * BAR)]:
        i0, i1 = int(round(g_start * SR)), min(TOTAL_LEN, int(round((g_start + g_dur) * SR)))
        inst_mix[i0:i1] = bitcrush_stutter(inst_mix[i0:i1], bits=5, hold=12)

    mix = inst_mix + vox_bus * 1.04

    # Abrupt PC Music digital cut on final bar 63.5 (with tiny 20ms anti-click ramp)
    cut_i = int(round(63.5 * BAR * SR))
    mix[cut_i:] = 0.0
    nf = int(0.020 * SR)
    mix[cut_i - nf : cut_i] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, np.newaxis]

    # 5. 6-STAGE REAL LINUX VST3 MASTER (-6.5 LUFS)
    print("5/6 Running 6-Stage Real Linux VST3 Master (-6.5 LUFS)...")
    mastered, report = master_track_vst3(np.clip(mix, -1.5, 1.5), SR, target_lufs=-6.5, ceiling_db=-0.8)
    mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)

    master_wav = os.path.join(STEM_DIR, "hillsdale_pc_music_master.wav")
    vox_wav = os.path.join(STEM_DIR, "hillsdale_vocals.wav")
    inst_wav = os.path.join(STEM_DIR, "hillsdale_inst.wav")
    sf.write(master_wav, mastered, SR, subtype="PCM_16")
    sf.write(vox_wav, np.clip(vox_bus, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
    sf.write(inst_wav, np.clip(inst_mix * 0.75, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")

    out_mp3 = os.path.join(OUT_DIR, "hillsdale_1957_pc_music_160bpm.mp3")
    vox_mp3 = os.path.join(OUT_DIR, "hillsdale_1957_vocals_only.mp3")
    inst_mp3 = os.path.join(OUT_DIR, "hillsdale_1957_inst_only.mp3")
    for w, m, br in [(master_wav, out_mp3, "320k"), (vox_wav, vox_mp3, "192k"), (inst_wav, inst_mp3, "256k")]:
        subprocess.run(["ffmpeg", "-y", "-i", w, "-b:a", br, m, "-loglevel", "error"], check=True)

    # 6. BUILT-IN WHISPER VOCAL WORD-VERIFICATION QA!
    print("6/6 Running Whisper vocal word-verification QA...")
    qa_report = verify_vocal_transcript(vox_wav, cues=qa_cues, model_size="base.en")
    with open(os.path.join(OUT_DIR, "hillsdale_whisper_qa.json"), "w") as f:
        json.dump(qa_report, f, indent=2)
    print("\n" + format_qa_summary(qa_report))
    print(f"\nMaster Report: LUFS={report['after']['lufs']:.2f} | Crest={report['after']['crest_db']:.2f} dB")
    print(f"DONE in {time.time() - t0:.1f}s -> {out_mp3}")


if __name__ == "__main__":
    main()
