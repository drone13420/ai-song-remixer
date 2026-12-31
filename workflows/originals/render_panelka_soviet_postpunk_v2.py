"""
"PANELKA (BLOK 7) v2 — Stem-Dissected Remix" — 142 BPM, A Minor (Soviet Post-Punk)
===================================================================================
Re-engineered stem-by-stem from our Demucs (`htdemucs_6s`) dissection of lossless
Soviet Post-Punk / Coldwave masters:
  1. DRUMS  (~9-10% mix share, ~18 dB crest, nearly mono Mid S/M <= -32 dB):
     Woody 1980s LinnDrum/LM-2 pulse concentrated in Low-Mid (120-300 Hz) + crisp
     2-5 kHz snap — no booming <80 Hz EDM sub-kick, no wide stereo wash.
  2. BASS   (~20-24% mix share, dead mono Mid S/M <= -45 dB, 11-12 dB crest):
     Driving 8th-note picked post-punk bass locked into the 120-300 Hz low-mid
     pocket with warm overdrive pick grind and zero stereo mud.
  3. GUITAR (~26-34% mix share, #1 instrumental carrier, Mid S/M ~ -15 dB):
     Warm mid-neck chorus guitar (300-800 Hz core, gentle 3.6 kHz roll-off) with
     focused vintage CE-2 chorus + dark concrete hall — never phasey >0 dB Side!
  4. SYNTHS (Bleak Soviet string-machine pad & Molchat Doma coldwave hook):
     Band-limited 250 Hz - 2.8 kHz analog texture tucked cleanly behind guitar.
  5. MASTER (-5.8 LUFS, ~8.5 dB crest, pure mono <150 Hz, analog tape roll-off):
     Midrange-focused Svema cassette master without EDM smile-curve EQ or wideners.
"""

import json
import os
import subprocess
import sys
import time
import numpy as np
import pedalboard as pb
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.mastering import _run_vst3, process_hall_fx_vst3
from ai_song_remixer.reference_analyzer import analyze_master_profile
from ai_song_remixer.stem_dissector import dissect_stems, compare_stem_dissections
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
STEM_DIR = os.path.join(OUT_DIR, "scratch", "postpunk_v2_stems")
os.makedirs(STEM_DIR, exist_ok=True)

SR = 44100
BPM = 142.0
BEAT = 60.0 / BPM           # 0.422535 s
BAR = BEAT * 4.0            # 1.690141 s
STEP = BEAT / 4.0           # 0.105634 s
EIGHTH = BEAT / 2.0         # 0.211268 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 108.17 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1988)


def to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(x.astype(np.float32))
    return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]


def to_mono_stereo(x: np.ndarray) -> np.ndarray:
    st = to_stereo(x)
    m = 0.5 * (st[:, 0] + st[:, 1])
    return np.stack([m, m], axis=1).astype(np.float32)


def set_stereo_width_db(x: np.ndarray, target_side_vs_mid_db: float) -> np.ndarray:
    """Shape a stereo stem so its overall Side/Mid ratio hits `target_side_vs_mid_db`."""
    st = to_stereo(x)
    M = 0.5 * (st[:, 0] + st[:, 1])
    S = 0.5 * (st[:, 0] - st[:, 1])
    rms_m = float(np.sqrt(np.mean(M ** 2) + 1e-12))
    rms_s = float(np.sqrt(np.mean(S ** 2) + 1e-12))
    if rms_s < 1e-7:
        return st
    cur_ratio = rms_s / (rms_m + 1e-12)
    tgt_ratio = 10.0 ** (target_side_vs_mid_db / 20.0)
    scale = min(1.5, tgt_ratio / (cur_ratio + 1e-12))
    S_new = S * scale
    return np.stack([M + S_new, M - S_new], axis=1).astype(np.float32)


def norm_lufs(x: np.ndarray, target_lufs: float) -> np.ndarray:
    st = to_stereo(x)
    meter = pyln.Meter(SR)
    cur = float(meter.integrated_loudness(st.astype(np.float64)))
    if not np.isfinite(cur) or cur < -65.0:
        return st
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    return (st * gain).astype(np.float32)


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


def synth_woody_linndrum_kick(dur: float = 0.16) -> np.ndarray:
    """Woody 1980s LinnDrum / LM-2 kick: 120-260 Hz punchy thump, NO booming <70 Hz EDM sub."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    # Fast pitch drop into woody 135 Hz body
    f = 128.0 + 165.0 * np.exp(-t / 0.011)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.036)
    beater = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.0025) * 0.45
    k = np.tanh((body + beater) * 1.65).astype(np.float32)
    bp = butter(2, [92.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    return sosfilt(bp, k).astype(np.float32)


def synth_tight_707_snare(dur: float = 0.19) -> np.ndarray:
    """Dry, snappy 1980s TR-707 / LinnDrum snare with 220 Hz woody knock + 3.2 kHz wire snap."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (215.0 + 85.0 * np.exp(-t / 0.008)) * t) * np.exp(-t / 0.028)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1600.0, 5800.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.052)
    return np.tanh((0.75 * tone + 0.85 * snap) * 1.75).astype(np.float32)


def synth_80s_tom(f_start: float = 215.0, f_end: float = 135.0, dur: float = 0.22) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = f_end + (f_start - f_end) * np.exp(-t / 0.038)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    return (np.tanh(np.sin(phase) * 1.6) * np.exp(-t / 0.085)).astype(np.float32)


def make_svema_tape_hiss(n_samples: int) -> np.ndarray:
    w = rng.standard_normal((n_samples, 2)).astype(np.float32)
    bp = butter(2, [450.0, 4800.0], btype="bandpass", fs=SR, output="sos")
    return (sosfilt(bp, w, axis=0) * 0.0045).astype(np.float32)


def save_mp3(audio: np.ndarray, wav_path: str, mp3_path: str, bitrate: str = "320k") -> str:
    sig = np.clip(np.nan_to_num(audio), -0.99, 0.99).astype(np.float32)
    sf.write(wav_path, sig, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", wav_path, "-b:a", bitrate, mp3_path, "-loglevel", "error"], check=True)
    return mp3_path


def main():
    t0 = time.time()
    print(f"=== Rendering PANELKA (BLOK 7) v2 — Stem-Dissected Soviet Post-Punk ({N_BARS} bars) ===")

    # 1. DRUMS: Woody, snappy, nearly mono (~18 dB crest, 120-300 Hz focus, -9.8 LUFS vs mix)
    print("1/5 Building woody mono LinnDrum / TR-707 drums (target: ~18 dB crest, Mid S/M <= -32 dB)...")
    drums_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    snare_only = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_h = synth_woody_linndrum_kick()
    snare_h = synth_tight_707_snare()
    tom_hi = synth_80s_tom(240.0, 150.0)
    tom_mid = synth_80s_tom(190.0, 125.0)
    tom_lo = synth_80s_tom(155.0, 108.0)

    for bar in range(N_BARS):
        bt = bar * BAR
        is_intro = 0 <= bar < 8
        is_chorus1 = 24 <= bar < 40
        is_bridge = 40 <= bar < 48
        is_chorus2 = 48 <= bar < 60
        is_outro = 60 <= bar < 64

        if is_outro:
            if bar < 62:
                add_stereo(drums_dry, kick_h, bt, gain=0.82)
                for e in range(8):
                    h = patch_metallic_909_hat(dur=0.036, open_hat=False)
                    add_stereo(drums_dry, h, bt + e * EIGHTH, gain=0.14, pan=0.03)
            continue

        if is_bridge:
            k_steps = [0, 8]
        elif is_chorus1 or is_chorus2:
            k_steps = [0, 4, 8, 10, 12] if (bar % 2 == 1) else [0, 6, 8, 12]
        else:
            k_steps = [0, 6, 8] if (bar % 2 == 0) else [0, 6, 8, 14]

        for ks in k_steps:
            tk = bt + ks * STEP
            add_stereo(drums_dry, kick_h, tk, gain=1.08 if (is_chorus1 or is_chorus2) else 0.96)
            kick_env_hits.append(tk)

        if not (is_intro and bar < 4) and not (is_bridge and bar < 44):
            add_stereo(snare_only, snare_h, bt + 1.0 * BEAT, gain=1.05)
            add_stereo(snare_only, snare_h, bt + 3.0 * BEAT, gain=1.08)

        # Tight, subtle 8th-note closed hat (kept narrow and band-limited!)
        for e in range(8):
            th = bt + e * EIGHTH
            is_open = (e == 7) and (is_chorus1 or is_chorus2) and (bar % 2 == 1)
            h = patch_metallic_909_hat(dur=0.10 if is_open else 0.034, open_hat=is_open)
            add_stereo(drums_dry, h, th, gain=0.20 if (e % 2 == 0) else 0.13, pan=0.04)

        if bar in (7, 23, 39, 47):
            add_stereo(snare_only, tom_hi,  bt + 10 * STEP, gain=0.82, pan=-0.06)
            add_stereo(snare_only, tom_mid, bt + 12 * STEP, gain=0.88, pan=0.0)
            add_stereo(snare_only, tom_lo,  bt + 14 * STEP, gain=0.92, pan=+0.06)

    # Subtle tight mono-ish plate on snare (preserves 18 dB crest & -34 dB stereo width!)
    snare_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        snare_only,
        SR,
        {"dry_level": 90.0, "early_level": 12.0, "late_level": 18.0, "decay_s": 0.65, "low_cut_hz": 200.0, "high_cut_hz": 4600.0},
    )
    drums_raw = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=95.0),
        pb.PeakFilter(cutoff_frequency_hz=185.0, gain_db=4.5, q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=1.5, q=1.1),
        pb.LowpassFilter(cutoff_frequency_hz=6200.0),
    ])((drums_dry + snare_wet).T, SR).T.astype(np.float32)
    drums_bus = set_stereo_width_db(drums_raw, -35.0)

    # 2. BASS & WARM MID-NECK CHORUS GUITAR (FluidSynth)
    print("2/5 Rendering dead-mono 120-300 Hz picked bass & warm mid-neck JC-120 guitar...")
    verse_roots = [33, 29, 36, 31]   # A1, F1, C2, G1
    chorus_roots = [38, 33, 29, 28]  # D2, A1, F1, E1

    bass_events = []
    guitar_events = []

    # Warm mid-neck voicing (-12 st body + melancholic lead) -> lands solidly in 300-800 Hz!
    gtr_verse_4bar = [
        [(0, 64, 2.0), (2, 60, 1.5), (4, 59, 2.0), (6, 57, 2.0), (8, 64, 2.0), (10, 60, 1.5), (12, 59, 2.0), (14, 57, 2.0)],
        [(0, 64, 2.0), (2, 65, 1.5), (4, 64, 2.0), (6, 62, 2.0), (8, 60, 2.0), (10, 62, 1.5), (12, 60, 2.0), (14, 57, 2.0)],
        [(0, 60, 2.0), (2, 59, 1.5), (4, 57, 2.0), (6, 55, 2.0), (8, 60, 2.0), (10, 59, 1.5), (12, 57, 2.0), (14, 55, 2.0)],
        [(0, 59, 2.0), (2, 62, 1.5), (4, 59, 2.0), (6, 55, 2.0), (8, 59, 2.0), (10, 62, 1.5), (12, 64, 3.5)],
    ]
    gtr_chorus_4bar = [
        [(0, 62, 2.0), (2, 65, 1.5), (4, 69, 2.0), (6, 65, 2.0), (8, 62, 2.0), (10, 65, 1.5), (12, 64, 2.0), (14, 62, 2.0)],
        [(0, 64, 2.0), (2, 60, 1.5), (4, 57, 2.0), (6, 60, 2.0), (8, 64, 2.0), (10, 60, 1.5), (12, 59, 2.0), (14, 57, 2.0)],
        [(0, 65, 2.0), (2, 64, 1.5), (4, 60, 2.0), (6, 57, 2.0), (8, 65, 2.0), (10, 64, 1.5), (12, 60, 2.0), (14, 59, 2.0)],
        [(0, 64, 2.0), (2, 59, 1.5), (4, 56, 2.0), (6, 59, 2.0), (8, 64, 2.0), (10, 67, 1.5), (12, 64, 3.5)],
    ]
    # Driving muted low-mid post-punk rhythm guitar strums (fills 300-800 Hz wall like Sudno!)
    gtr_power_verse = [[45, 52, 57], [41, 48, 53], [48, 55, 60], [43, 50, 55]]
    gtr_power_chorus = [[50, 57, 62], [45, 52, 57], [41, 48, 53], [40, 47, 52]]

    for bar in range(N_BARS):
        bt = bar * BAR
        is_chorus = (24 <= bar < 40) or (48 <= bar < 60)
        is_bridge = 40 <= bar < 48
        is_outro = 60 <= bar < 64
        root = chorus_roots[bar % 4] if is_chorus else verse_roots[bar % 4]

        # Dead-mono driving 8th-note Peter Hook / Molchat Doma picked bass
        if not is_outro or bar < 62:
            for e in range(8):
                n_b = root + 12 if (e == 5) else (root + 7 if (e == 7 and bar % 2 == 1) else root)
                vel = 104 if (e % 2 == 0) else 88
                if is_bridge and e % 2 == 1:
                    continue
                bass_events.append((0, 34, bt + e * EIGHTH, EIGHTH * 0.90, n_b + 12, vel))

        # Warm Mid-Neck Lead + Chorused Rhythm Guitar Wall (enters bar 8)
        if bar >= 8 and not (is_outro and bar >= 62):
            riff = gtr_chorus_4bar[bar % 4] if is_chorus else gtr_verse_4bar[bar % 4]
            for st, nm, d_st in riff:
                guitar_events.append((1, 27, bt + st * STEP, d_st * STEP * 1.15, nm, 96 if is_chorus else 88))
                # Gentle +1 oct shimmer in Chorus only
                if is_chorus:
                    guitar_events.append((1, 27, bt + st * STEP, d_st * STEP * 1.05, nm + 12, 58))
            # Warm 8th-note strummed power-dyad bed in 300-650 Hz
            pch = gtr_power_chorus[bar % 4] if is_chorus else gtr_power_verse[bar % 4]
            if not is_bridge:
                for e in range(0, 8, 2):
                    for nm in pch:
                        guitar_events.append((2, 27, bt + e * EIGHTH, EIGHTH * 1.75, nm, 68 if is_chorus else 56))

    bass_raw = render_fluidsynth_events(bass_events, TOTAL_DUR, bpm=BPM, sr=SR)
    bass_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=62.0),
        pb.PeakFilter(cutoff_frequency_hz=185.0, gain_db=5.5, q=0.85),
        pb.PeakFilter(cutoff_frequency_hz=650.0, gain_db=-2.0, q=1.0),
        pb.Distortion(drive_db=5.0),
        pb.LowpassFilter(cutoff_frequency_hz=1850.0),
    ])(bass_raw.T, SR).T.astype(np.float32)
    bass_bus = to_mono_stereo(bass_fx)

    gtr_raw = render_fluidsynth_events(guitar_events, TOTAL_DUR, bpm=BPM, sr=SR)
    gtr_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=165.0),
        pb.PeakFilter(cutoff_frequency_hz=520.0, gain_db=4.8, q=0.8),
        pb.PeakFilter(cutoff_frequency_hz=2600.0, gain_db=-3.5, q=0.9),
        pb.Distortion(drive_db=4.2),
        pb.Chorus(rate_hz=1.35, depth=0.26, mix=0.30),
        pb.LowpassFilter(cutoff_frequency_hz=3600.0),
    ])(gtr_raw.T, SR).T.astype(np.float32)
    gtr_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        gtr_fx,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.26, "dry_wet": 0.18},
    )
    gtr_wet = process_hall_fx_vst3(gtr_wet, SR, wet_pct=28.0)
    # Match real Sudno/Tancevat focused stereo width (-15.5 dB Side/Mid)!
    gtr_bus = set_stereo_width_db(gtr_wet, -15.5)

    # 3. SYNTHS (Vital VST3): Warm analog Soviet pad & coldwave counter-lead tucked behind guitar
    print("3/5 Rendering Vital VST3 Soviet string-machine pad & warm coldwave lead...")
    verse_chords = [
        [45, 48, 52, 57], [41, 45, 48, 53], [48, 52, 55, 60], [43, 47, 50, 55],
    ]
    chorus_chords = [
        [50, 53, 57, 62], [45, 48, 52, 57], [41, 45, 48, 53], [40, 44, 47, 52],
    ]
    synth_lead_4bar = [
        [(0, 69, 3.0), (4, 65, 2.0), (6, 62, 2.0), (8, 64, 3.0), (12, 65, 4.0)],
        [(0, 64, 3.0), (4, 60, 2.0), (6, 57, 2.0), (8, 59, 3.0), (12, 60, 4.0)],
        [(0, 65, 3.0), (4, 64, 2.0), (6, 60, 2.0), (8, 62, 3.0), (12, 64, 4.0)],
        [(0, 64, 4.0), (4, 59, 4.0), (8, 56, 4.0), (12, 59, 4.0)],
    ]

    pad_notes, lead_notes = [], []
    for bar in range(N_BARS):
        bt = bar * BAR
        is_chorus = (24 <= bar < 40) or (48 <= bar < 60)
        ch = chorus_chords[bar % 4] if is_chorus else verse_chords[bar % 4]
        if bar >= 4:
            for nm in ch:
                pad_notes.append((bt, BAR * 0.96, nm, 76 if is_chorus else 64))
        if is_chorus:
            for st, nm, d_st in synth_lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.92, nm + 12, 86))

    pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    pad_filt = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=180.0),
        pb.LowpassFilter(cutoff_frequency_hz=1250.0),
    ])(pad_raw.T, SR).T.astype(np.float32)
    pad_bus = set_stereo_width_db(process_hall_fx_vst3(pad_filt, SR, wet_pct=30.0), -13.0)

    lead_raw = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, sr=SR)
    lead_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.LowpassFilter(cutoff_frequency_hz=3200.0),
        pb.Chorus(rate_hz=1.2, depth=0.22, mix=0.25),
    ])(lead_raw.T, SR).T.astype(np.float32)
    lead_wet = process_hall_fx_vst3(lead_fx, SR, wet_pct=28.0)
    lead_bus = set_stereo_width_db(lead_wet, -12.5)

    # Combine synth pad + coldwave lead into the 'other' stem
    other_bus = norm_lufs(pad_bus, -22.5) + norm_lufs(lead_bus, -20.0)

    # 4. PER-STEM LUFS CALIBRATION TO REAL DEMUCS TARGETS (pre-master reference = -12.0 LUFS)
    #    Sudno / Tancevat measured targets relative to mix:
    #      drums:  -9.8 LUFS  (~10% share)
    #      bass:   -7.0 LUFS  (~22% share)
    #      guitar: -4.6 LUFS  (~32% share)  <-- #1 instrumental carrier!
    #      other:  -11.5 LUFS (dark coldwave pad + chorus synth hook)
    print("4/5 Calibrating per-stem LUFS to Demucs targets & running Vintage Analog Master (-5.8 LUFS)...")
    drums_cal  = norm_lufs(drums_bus, -21.8)
    bass_cal   = norm_lufs(bass_bus,  -19.0)
    gtr_cal    = norm_lufs(gtr_bus,   -16.6)
    other_cal  = norm_lufs(other_bus, -23.5)

    # Very subtle kick duck on bass only (20% — keeps post-punk steady drive, no EDM pumping!)
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.075 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 5.0, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])
    bass_cal = bass_cal * (0.82 + 0.18 * sc_env)[:, np.newaxis]

    tape_hiss = make_svema_tape_hiss(TOTAL_LEN)
    mix = drums_cal + bass_cal + gtr_cal + other_cal + tape_hiss

    # Authentic Soviet cassette analog master chain (NO EDM smile curve or stereo widener!)
    # 1) Warm analog tape saturation via ZamAutoSat + subtle 6.8 kHz air rolloff
    mix_sat = _run_vst3("/usr/lib/vst3/ZamAutoSat.vst3", mix, SR, {})
    mix_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=42.0),
        pb.PeakFilter(cutoff_frequency_hz=220.0, gain_db=1.5, q=0.7),
        pb.PeakFilter(cutoff_frequency_hz=550.0, gain_db=1.2, q=0.7),
        pb.HighShelfFilter(cutoff_frequency_hz=5200.0, gain_db=-4.5),
        pb.LowpassFilter(cutoff_frequency_hz=9200.0),
    ])(mix_sat.T, SR).T.astype(np.float32)

    # 2) Pure mono below 150 Hz (matches Sudno/Tancevat corr = 1.00)
    lp150 = butter(3, 150.0, btype="low", fs=SR, output="sos")
    lo_band = sosfiltfilt(lp150, mix_eq, axis=0).astype(np.float32)
    hi_band = mix_eq - lo_band
    mix_tight = to_mono_stereo(lo_band) + hi_band

    # 3) Smooth 3.5s fade-out + -5.8 LUFS analog bus drive & transparent limiter
    f_end = int(3.5 * SR)
    fade = np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix_tight[-f_end:] *= fade

    # Calibrate to -5.8 LUFS with soft tape clip + brickwall limiter (-0.8 dB)
    meter = pyln.Meter(SR)
    cur_lufs = float(meter.integrated_loudness(mix_tight.astype(np.float64)))
    drive_gain = 10.0 ** ((-5.4 - cur_lufs) / 20.0)
    driven = np.tanh((mix_tight * drive_gain) * 0.92) / np.tanh(0.92)
    limited = pb.Pedalboard([
        pb.Limiter(threshold_db=-0.8, release_ms=75.0),
    ])(driven.astype(np.float32).T, SR).T.astype(np.float32)
    # Final exact -5.8 LUFS trim
    fin_lufs = float(meter.integrated_loudness(limited.astype(np.float64)))
    mastered = np.clip(limited * (10.0 ** ((-5.8 - fin_lufs) / 20.0)), -0.98, 0.98).astype(np.float32)

    # Apply the exact same fade & overall master makeup gain to our mix-level stems for 1:1 dissection!
    makeup = 10.0 ** ((-5.8 - cur_lufs) / 20.0)
    stem_files = {}
    for sname, sarr in [("drums", drums_cal), ("bass", bass_cal), ("guitar", gtr_cal), ("other", other_cal)]:
        s_out = sarr.copy()
        s_out[-f_end:] *= fade
        s_out = np.clip(s_out * makeup, -0.99, 0.99).astype(np.float32)
        sp = os.path.join(STEM_DIR, f"{sname}.wav")
        sf.write(sp, s_out, SR, subtype="PCM_16")
        stem_files[sname] = sp

    master_wav = os.path.join(STEM_DIR, "panelka_v2_master.wav")
    out_mp3 = os.path.join(OUT_DIR, "panelka_soviet_postpunk_v2_142bpm.mp3")
    save_mp3(mastered, master_wav, out_mp3, bitrate="320k")

    # 5. Dissect v2 master & stems and compare against Sudno/Tancevat!
    print("5/5 Dissecting v2 stems & verifying against real Soviet Post-Punk targets...")
    v2_report = dissect_stems(master_wav, stem_files)
    v2_json = os.path.join(OUT_DIR, "panelka_v2_stem_report.json")
    with open(v2_json, "w") as f:
        json.dump(v2_report, f, indent=2)

    m = v2_report["mix"]["loudness"]
    ms = v2_report["mix"]["stereo"]
    print(
        f"\n=== PANELKA v2 MASTER: {m['lufs_int']:.2f} LUFS | Crest {m['crest_db']:.2f} dB | LRA {m['lra_lu']:.2f} LU ==="
    )
    print(
        f"    Stereo S/M -> Low: {ms['low_lt150']['side_vs_mid_db']:+.1f} dB (corr {ms['low_lt150']['correlation']:.2f}) | "
        f"Mid: {ms['mid_150_2k']['side_vs_mid_db']:+.1f} dB (corr {ms['mid_150_2k']['correlation']:.2f}) | "
        f"Hi: {ms['high_gt2k']['side_vs_mid_db']:+.1f} dB (corr {ms['high_gt2k']['correlation']:.2f})"
    )
    print(f"    Spectral Tilt (rel Mid=0 dB): {v2_report['mix']['spectral_rel_db']}")
    print(f"\n{'Stem':8s} | {'LUFS':7s} | {'RelLUFS':7s} | {'Share%':6s} | {'Crest':5s} | {'MidS/M':6s} | {'HiS/M':6s} | {'Top2 Bands'}")
    print("-" * 92)
    for sname, sp in v2_report["stems"].items():
        ld = sp["loudness"]
        top2 = sorted(sp["spectral_pct"].items(), key=lambda x: -x[1])[:2]
        top2_str = ", ".join(f"{k.split('_')[0]}:{v:.0f}%" for k, v in top2)
        print(
            f"{sname:8s} | {ld['lufs_int']:7.2f} | {sp['rel_lufs_vs_mix']:+7.2f} | "
            f"{sp['energy_share_pct']:5.1f}% | {ld['crest_db']:5.1f} | "
            f"{sp['stereo']['mid_150_2k']['side_vs_mid_db']:+6.1f} | {sp['stereo']['high_gt2k']['side_vs_mid_db']:+6.1f} | {top2_str}"
        )

    ref_json = os.path.join(OUT_DIR, "postpunk_stem_dissection.json")
    if os.path.exists(ref_json):
        with open(ref_json) as f:
            refs = json.load(f)
        print("\n=== DELTAS: PANELKA v2 vs SUDNO (ours - ref) ===")
        print(json.dumps(compare_stem_dissections(refs["sudno_45s"], v2_report), indent=2))

    print(f"\nDONE in {time.time() - t0:.1f}s -> {out_mp3}")


if __name__ == "__main__":
    main()
