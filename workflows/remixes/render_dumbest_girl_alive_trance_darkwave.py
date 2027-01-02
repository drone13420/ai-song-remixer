"""
"DUMBEST GIRL ALIVE" (100 gecs) — 134 BPM Trance-Darkwave / Gothic Trance Remix
===============================================================================
Transforms the 150.0 BPM A-Minor official lossless studio stems into a hypnotic
134.0 BPM G-Minor Trance-Darkwave / Coldwave / EBM anthem:
  - Time-stretches `Vocal`, `Guitar`, `FX`, and `Synth` from 150.0 -> 134.0 BPM
    (`ratio = 150/134 = 1.119403x`) AND pitches down `-2.0 st` (A Minor -> G Minor!)
    via `rubberband -3 --formant` (keeping vocals ghostly, cold & crystal-clear!)
  - Rolling 16th-note EBM / Psy-Trance Darkwave Bassline (`FluidR3_GM.sf2` Synth Bass)
    in G Minor (`Gm -> Eb -> D -> F#dim7`)
  - Driving 134 BPM 4-on-the-floor Trance Kick + 80s gated-plate Darkwave Beat-2/4 Snare
    + offbeat 909 trance open hi-hats
  - Cavernous `vital_pc_supersaw` dark-trance pad, hypnotic 16th-note `vital_crystal_pluck`
    trance arpeggios, and icy `vital_future_lead` gothic counter-melody
  - Vast dark `DragonflyHallReverb` + dotted-8th `ping_pong_tempo_delay` on the
    time-stretched vocals + smooth RMS vocal-pocket ducking
  - Mastered to `-6.5 LUFS` with pure mono `<150 Hz` sub & wide darkwave trance highs!
"""

import os
import subprocess
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.glitch_fx import ping_pong_tempo_delay, spectral_fft_freeze_smear, tape_stop
from ai_song_remixer.mastering import _run_vst3, master_track_vst3, process_hall_fx_vst3
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
STEM_DIR = os.environ.get("AI_REMIXER_DGA_STEMS", os.path.join(OUT_DIR, "scratch", "dga_stems"))
WORK_DIR = os.path.join(OUT_DIR, "scratch", "dga_darkwave")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
ORIG_BPM = 150.0
BPM = 134.0
TIME_RATIO = ORIG_BPM / BPM     # 1.119402985 (slower -> 134.0 BPM exact!)
PITCH_ST = -2.0                 # A Minor -> G Minor (dark gothic trance!)
BEAT = 60.0 / BPM               # 0.447761 s
BAR = BEAT * 4.0                # 1.791045 s
STEP = BEAT / 4.0               # 0.111940 s
EIGHTH = BEAT / 2.0             # 0.223881 s
N_BARS = 85
TOTAL_DUR = N_BARS * BAR        # 152.2388 s (2:32)
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1340)


def to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(x.astype(np.float32))
    return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]


def fit_len(x: np.ndarray, n: int = TOTAL_LEN) -> np.ndarray:
    st = to_stereo(x)
    if len(st) >= n:
        return st[:n].copy()
    return np.vstack([st, np.zeros((n - len(st), 2), dtype=np.float32)])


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


def stretch_stem_r3(in_wav: str, out_wav: str, time_ratio: float, pitch_st: float, formant: bool = True) -> np.ndarray:
    """High-fidelity Rubberband R3 time-stretch + pitch shift (cached in WORK_DIR)."""
    if not os.path.exists(out_wav):
        cmd = [
            "rubberband", "-3",
            "-t", f"{time_ratio:.6f}",
            "-p", f"{pitch_st:.2f}",
        ]
        if formant:
            cmd.append("--formant")
        cmd += [in_wav, out_wav]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    w, sr = sf.read(out_wav, dtype="float32")
    assert sr == SR
    return fit_len(w, TOTAL_LEN)


def synth_trance_kick(dur: float = 0.25) -> np.ndarray:
    """Deep, tight 134 BPM dark-trance / EBM four-on-the-floor kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 49.0 + 185.0 * np.exp(-t / 0.013)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.088)
    click = np.sin(2.0 * np.pi * 2800.0 * t) * np.exp(-t / 0.0025) * 0.42
    return np.tanh((body + click) * 2.5).astype(np.float32)


def synth_darkwave_snare(dur: float = 0.22) -> np.ndarray:
    """Cold 80s darkwave snare ready for gated plate reverb."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (195.0 + 75.0 * np.exp(-t / 0.010)) * t) * np.exp(-t / 0.036)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1100.0, 7800.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.068)
    return np.tanh((0.60 * tone + 1.00 * snap) * 2.0).astype(np.float32)


def main():
    t0 = time.time()
    print(f"=== Rendering DUMBEST GIRL ALIVE — 134 BPM Trance-Darkwave Remix (G Minor, {N_BARS} bars) ===")

    # 1. Time-Stretch & Pitch-Shift Official Stems (150 -> 134 BPM, -2 st -> G Minor!)
    print(f"1/6 Time-stretching official stems (150 -> 134 BPM, ratio={TIME_RATIO:.4f}x, {PITCH_ST:+.1f} st -> G Minor)...")
    vox_134 = stretch_stem_r3(
        os.path.join(STEM_DIR, "Vocal.wav"),
        os.path.join(WORK_DIR, "vocal_134_gm.wav"),
        TIME_RATIO, PITCH_ST, formant=True,
    )
    gtr_134 = stretch_stem_r3(
        os.path.join(STEM_DIR, "Guitar.wav"),
        os.path.join(WORK_DIR, "guitar_134_gm.wav"),
        TIME_RATIO, PITCH_ST, formant=False,
    )
    fx_134 = stretch_stem_r3(
        os.path.join(STEM_DIR, "FX.wav"),
        os.path.join(WORK_DIR, "fx_134_gm.wav"),
        TIME_RATIO, PITCH_ST, formant=False,
    )
    synth_134 = stretch_stem_r3(
        os.path.join(STEM_DIR, "Synth.wav"),
        os.path.join(WORK_DIR, "synth_134_gm.wav"),
        TIME_RATIO, PITCH_ST, formant=False,
    )

    # 2. Driving 134 BPM Dark-Trance Drums (4x4 Kick + Gated-Plate 80s Snare + Offbeat 909 Open Hats!)
    print("2/6 Programming 134 BPM trance kicks, gated-plate darkwave snares & offbeat 909 hats...")
    drums_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    snare_only = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_hits = []

    kick_h = synth_trance_kick()
    snare_h = synth_darkwave_snare()

    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 10 or (60 <= bar < 66) or bar >= 83:
            continue
        if bar < 14:
            # Filtered trance pulse intro entering at Bar 10
            for b in range(4):
                add_stereo(drums_dry, kick_h, bt + b * BEAT, gain=0.72)
                kick_hits.append(bt + b * BEAT)
            continue
        if 66 <= bar < 68:
            # Trance snare build into Final Drop (Bar 68)
            n_s = 8 if bar == 66 else 16
            for s in range(n_s if bar == 66 else 12):
                add_stereo(snare_only, snare_h, bt + s * (BAR / n_s), gain=0.38 + 0.50 * (s / n_s))
            continue

        # Relentless 134 BPM Dark-Trance 4-on-the-floor
        for b in range(4):
            tk = bt + b * BEAT
            add_stereo(drums_dry, kick_h, tk, gain=1.04)
            kick_hits.append(tk)
            # Iconic Trance offbeat 909 open hi-hat!
            ho = patch_metallic_909_hat(dur=0.14, open_hat=True)
            add_stereo(drums_dry, ho, tk + EIGHTH, gain=0.34, pan=0.12 if b % 2 else -0.12)
            # Crisp 16th closed hat shaker pulse
            for sub in (1, 3):
                hc = patch_metallic_909_hat(dur=0.028, open_hat=False)
                add_stereo(drums_dry, hc, tk + sub * STEP, gain=0.16, pan=-0.16 if sub == 1 else 0.16)

        # Beat 2 & 4 Cold Darkwave Gated-Plate Snare (drops out in first 4 bars of vocal for trance lift!)
        if not (28 <= bar < 32):
            add_stereo(snare_only, snare_h, bt + 1.0 * BEAT, gain=0.98)
            add_stereo(snare_only, snare_h, bt + 3.0 * BEAT, gain=1.02)

    snare_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        snare_only,
        SR,
        {"dry_level": 80.0, "early_level": 18.0, "late_level": 34.0, "decay_s": 1.15, "low_cut_hz": 200.0, "high_cut_hz": 6800.0},
    )
    drums_bus = norm_rms(drums_dry + snare_wet, -9.6)

    # 3. ROLLING 16TH-NOTE EBM / DARK-TRANCE BASSLINE (FluidSynth Prog 38 Synth Bass 1 in G Minor!)
    print("3/6 Rendering rolling 16th-note EBM / dark-trance bassline (Gm -> Eb -> D -> F#dim7)...")
    # G Minor roots: G1=31, Eb1=27, D1=26, F#1=30 (A Minor - 2 st = G Minor!)
    roots = [31, 27, 26, 30]
    bass_events = []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 10 or (60 <= bar < 66) or bar >= 83:
            continue
        rm = roots[bar % 4]
        for s in range(16):
            if s % 4 == 0:
                continue  # Leave Beat 1/2/3/4 open for rolling psy/dark-trance kick-bass groove!
            # Classic rolling dark-trance octave bounce: low-low-high!
            nm = rm + 12 if (s % 4 == 2) else rm
            vel = 104 if (s % 4 == 2) else 94
            bass_events.append((0, 38, bt + s * STEP, STEP * 0.85, nm + 12, vel))

    bass_raw = render_fluidsynth_events(bass_events, TOTAL_DUR, bpm=BPM, sr=SR)
    bass_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=42.0),
        pb.PeakFilter(cutoff_frequency_hz=120.0, gain_db=3.5, q=0.9),
        pb.Distortion(drive_db=6.0),
        pb.LowpassFilter(cutoff_frequency_hz=1650.0),
    ])(bass_raw.T, SR).T.astype(np.float32)
    # Keep dark-trance bass dead mono!
    bm = bass_fx.mean(axis=1)
    bass_bus = norm_rms(np.stack([bm, bm], axis=1), -10.2)

    # 4. VITAL VST3 DARK-TRANCE SUPERSAW PAD, HYPNOTIC 16TH ARP & ICY GOTHIC LEAD!
    print("4/6 Rendering Vital VST3 dark-trance pads, 16th-note trance arps & gothic lead...")
    chords = [
        [55, 58, 62, 67],  # Gm
        [51, 55, 58, 63],  # Eb
        [50, 54, 57, 62],  # D
        [54, 57, 60, 66],  # F#dim7 -> resolves hard back into Gm!
    ]
    trance_arp = [
        [67, 70, 74, 79, 74, 70, 67, 74],  # Gm
        [63, 67, 70, 75, 70, 67, 63, 70],  # Eb
        [62, 66, 69, 74, 69, 66, 62, 69],  # D
        [66, 69, 72, 78, 72, 69, 66, 72],  # F#dim7
    ]
    lead_4bar = [
        [(0, 79, 3.0), (4, 78, 2.0), (6, 74, 2.0), (8, 75, 3.0), (12, 74, 4.0)],
        [(0, 75, 3.0), (4, 74, 2.0), (6, 70, 2.0), (8, 72, 3.0), (12, 70, 4.0)],
        [(0, 74, 3.0), (4, 72, 2.0), (6, 69, 2.0), (8, 70, 3.0), (12, 69, 4.0)],
        [(0, 74, 4.0), (4, 70, 4.0), (8, 69, 4.0), (12, 66, 4.0)],
    ]

    pad_notes, arp_notes, lead_notes = [], [], []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar >= 83:
            continue
        ch = chords[bar % 4]
        if bar >= 6:
            for nm in ch:
                pad_notes.append((bt, BAR * 0.96, nm + 12, 86 if (bar >= 14) else 72))
        if (10 <= bar < 82) and not (66 <= bar < 68):
            arp = trance_arp[bar % 4]
            for s in range(16):
                arp_notes.append((bt + s * STEP, STEP * 0.78, arp[s % 8], 88 if (s % 4 == 0) else 74))
        if (14 <= bar < 28) or (44 <= bar < 60) or (68 <= bar < 82):
            for st, nm, d_st in lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.90, nm, 88))

    pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    lp_pad = butter(3, 2100.0, btype="low", fs=SR, output="sos")
    pad_bus = norm_rms(process_hall_fx_vst3(sosfiltfilt(lp_pad, pad_raw, axis=0).astype(np.float32), SR, wet_pct=45.0), -13.6)

    arp_raw = render_vital_track("vital_crystal_pluck", arp_notes, TOTAL_DUR, sr=SR)
    arp_del = ping_pong_tempo_delay(arp_raw, SR, delay_sec=BEAT * 0.75, feedback=0.45, wet=0.38, lp_hz=6800.0)
    arp_bus = norm_rms(arp_del, -14.2)

    lead_raw = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, sr=SR)
    lead_wet = process_hall_fx_vst3(
        ping_pong_tempo_delay(lead_raw, SR, delay_sec=BEAT * 0.75, feedback=0.42, wet=0.30, lp_hz=5800.0),
        SR, wet_pct=40.0,
    )
    lead_bus = norm_rms(lead_wet, -15.4)

    # 5. GHOSTLY DARKWAVE VOCAL & GOTHIC CHORUS GUITAR PROCESSING
    print("5/6 Bathing time-stretched G-Minor vocals & guitar in dark gothic hall & dotted-8th echoes...")
    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=170.0),
        pb.PeakFilter(cutoff_frequency_hz=2600.0, gain_db=3.0, q=0.9),
        pb.Chorus(rate_hz=0.9, depth=0.32, mix=0.30),
        pb.Compressor(threshold_db=-16.0, ratio=3.5, attack_ms=6.0, release_ms=85.0),
        pb.Distortion(drive_db=3.2),
        pb.LowpassFilter(cutoff_frequency_hz=7800.0),
    ])(vox_134.T, SR).T.astype(np.float32)
    vox_del = ping_pong_tempo_delay(vox_eq, SR, delay_sec=BEAT * 0.75, feedback=0.46, wet=0.30, lp_hz=5600.0)
    vox_bus = process_hall_fx_vst3(vox_del, SR, wet_pct=42.0)

    gtr_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=160.0),
        pb.Chorus(rate_hz=1.2, depth=0.40, mix=0.45),
        pb.LowpassFilter(cutoff_frequency_hz=4800.0),
    ])(gtr_134.T, SR).T.astype(np.float32)
    gtr_bus = process_hall_fx_vst3(gtr_fx, SR, wet_pct=36.0)

    # Deep Trance 78% Kick Sidechain + Smooth Vocal-Pocket Ducking
    sc = np.ones(TOTAL_LEN, dtype=np.float32)
    dn = int(0.13 * SR)
    curve = 1.0 - np.exp(-np.linspace(0.0, 4.8, dn, dtype=np.float32))
    for tk in kick_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + dn)
        if i1 > i0:
            sc[i0:i1] = np.minimum(sc[i0:i1], curve[: i1 - i0])
    pump = (0.22 + 0.78 * sc)[:, np.newaxis]

    venv = np.sqrt(uniform_filter1d(vox_134.mean(axis=1) ** 2, size=int(0.16 * SR)) + 1e-12)
    v_thr = np.percentile(venv[venv > 1e-3], 80) if np.any(venv > 1e-3) else 1.0
    venv = np.clip(venv / (v_thr + 1e-6), 0.0, 1.0)
    vd = (1.0 - 0.28 * venv)[:, np.newaxis].astype(np.float32)

    inst_mix = (
        fx_134 * 1.15
        + synth_134 * 1.10
        + gtr_bus * 0.90 * vd
        + drums_bus * 1.02
        + bass_bus * 0.96
        + pad_bus * pump * vd * 0.98
        + arp_bus * pump * vd * 0.92
        + lead_bus * pump * vd * 0.85
    )

    # Ethereal spectral freeze wash in Breakdown (Bars 60-64) & haunting tape-stop outro (Bars 83-85)!
    inst_mix = spectral_fft_freeze_smear(inst_mix, SR, t_start=60.0 * BAR, t_dur=3.0 * BAR, n_fft=2048, hop=512, bin_scramble=0, wet=0.45, seed=134)
    full_mix = inst_mix + vox_bus * 1.25
    full_mix = tape_stop(full_mix, SR, t_start=83.0 * BAR, t_dur=2.0 * BAR, curve_exp=2.0, min_speed=0.02)

    # Pure mono below 150 Hz before mastering
    lp150 = butter(3, 150.0, btype="low", fs=SR, output="sos")
    lo = sosfiltfilt(lp150, full_mix, axis=0).astype(np.float32)
    lm = lo.mean(axis=1)
    full_tight = np.stack([lm, lm], axis=1) + (full_mix - lo)

    # 6. 6-STAGE REAL LINUX VST3 MASTER (-6.5 LUFS)
    print("6/6 Running 6-Stage Real Linux VST3 Master (-6.5 LUFS)...")
    mastered, rep = master_track_vst3(np.clip(full_tight, -1.6, 1.6), SR, target_lufs=-6.5, ceiling_db=-0.8)
    inst_m, _ = master_track_vst3(np.clip(inst_mix, -1.6, 1.6), SR, target_lufs=-6.5, ceiling_db=-0.8)

    for arr, fname, br in [
        (mastered, "dumbest_girl_alive_trance_darkwave_134bpm.mp3", "320k"),
        (inst_m, "dumbest_girl_alive_darkwave_inst_only.mp3", "192k"),
        (vox_bus, "dumbest_girl_alive_darkwave_vox_only.mp3", "192k"),
    ]:
        w = os.path.join(WORK_DIR, fname.replace(".mp3", ".wav"))
        m = os.path.join(OUT_DIR, fname)
        sf.write(w, np.clip(np.nan_to_num(arr), -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-i", w, "-b:a", br, m, "-loglevel", "error"], check=True)

    print(
        f"DONE in {time.time() - t0:.1f}s -> dumbest_girl_alive_trance_darkwave_134bpm.mp3 | "
        f"LUFS={rep['after']['lufs']:.2f} | Crest={rep['after']['crest_db']:.2f} dB"
    )


if __name__ == "__main__":
    main()
