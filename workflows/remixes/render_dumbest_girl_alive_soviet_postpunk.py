"""
"DUMBEST GIRL ALIVE" (100 gecs) — 142 BPM Soviet Post-Punk / Coldwave Remix (A Minor)
=====================================================================================
Reimagines the 150.0 BPM A-Minor official lossless studio stems as a bleak, driving
142.0 BPM Soviet Post-Punk / Molchat Doma / Kino / Ploho coldwave anthem:
  - Time-stretches `Vocal`, `Guitar`, `FX`, and `Synth` from 150.0 -> 142.0 BPM
    (`ratio = 150/142 = 1.056338x`, `0.0 st` native A Minor) via `rubberband -3 --formant`.
  - Zero dead-air Bar 0 intro: driving 8th-note picked mono post-punk bass + vintage CE-2
    chorus clean guitar arpeggios enter immediately at Bar 0 (0.00 s), woody 1980s
    LinnDrum / TR-707 drum machine enters at Bar 4 with 80s tom fills into Bar 14 Drop 1.
  - Band-limited Soviet string-machine pad (250 Hz - 2.8 kHz) & bleak coldwave synth hook
    in A Harmonic Minor (`Am -> F -> E -> G#dim7`).
  - Forward concrete-hall + vintage tape-chorus vocal chain with deep vocal-pocket ducking.
  - Svema cassette warmth, pure mono <150 Hz, 0.75 s outro fade, post-limiter DC block,
    and strict -0.8 dBFS true-peak ceiling.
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
from ai_song_remixer.glitch_fx import ping_pong_tempo_delay, tape_stop
from ai_song_remixer.mastering import _run_vst3, master_track_vst3, process_hall_fx_vst3
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
STEM_DIR = os.environ.get("AI_REMIXER_DGA_STEMS", os.path.join(OUT_DIR, "scratch", "dga_stems"))
BARITONE_MODE = os.environ.get("AI_REMIXER_BARITONE", "0").strip().lower() in ("1", "true", "yes")
WORK_DIR = os.path.join(OUT_DIR, "scratch", "dga_postpunk")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
ORIG_BPM = 150.0
BPM = 142.0
TIME_RATIO = ORIG_BPM / BPM     # 1.056338028 (142.0 BPM exact)
PITCH_ST = 0.0                  # Native A Minor / Harmonic Minor
BEAT = 60.0 / BPM               # 0.422535 s
BAR = BEAT * 4.0                # 1.690141 s
STEP = BEAT / 4.0               # 0.105634 s
EIGHTH = BEAT / 2.0             # 0.211268 s
N_BARS = 85
TOTAL_DUR = N_BARS * BAR        # 143.6620 s (2:24)
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1986)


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
    """High-fidelity Rubberband R3 time-stretch (cached in WORK_DIR)."""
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


def build_baritone_vocal_r3(in_wav: str, out_wav: str, time_ratio: float, formant_shift_st: float = -3.2) -> np.ndarray:
    """
    Viktor Tsoi / Molchat Doma Slavic baritone vocal transform:
      1. Drops pitch an exact octave (-12.0 st -> 100% locked in A Minor) + time-stretch
         while darkening vocal-tract formants by `formant_shift_st` (-3.2 st -> deep chesty
         baritone timbre without slow-motion Darth Vader muddiness):
         - Pass 1: `-t time_ratio -p (formant_shift_st)` WITHOUT `--formant` (darkens formants)
         - Pass 2: `-p (-12.0 - formant_shift_st)` WITH `--formant` (lands at exact -12.0 st)
    """
    if not os.path.exists(out_wav):
        tmp_wav = out_wav + ".tmp_f.wav"
        subprocess.run(
            ["rubberband", "-3", "-t", f"{time_ratio:.6f}", "-p", f"{formant_shift_st:.2f}", in_wav, tmp_wav],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        rem_pitch = -12.0 - formant_shift_st
        subprocess.run(
            ["rubberband", "-3", "-p", f"{rem_pitch:.2f}", "--formant", tmp_wav, out_wav],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
    w, sr = sf.read(out_wav, dtype="float32")
    assert sr == SR
    return fit_len(w, TOTAL_LEN)


def synth_woody_linndrum_kick(dur: float = 0.17) -> np.ndarray:
    """Woody 1980s LinnDrum / LM-2 kick: punchy 120-250 Hz thump without EDM sub boom."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 118.0 + 165.0 * np.exp(-t / 0.011)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.042)
    beater = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t / 0.0025) * 0.45
    k = np.tanh((body + beater) * 1.75).astype(np.float32)
    bp = butter(2, [78.0, 4400.0], btype="bandpass", fs=SR, output="sos")
    out = sosfilt(bp, k).astype(np.float32)
    atk = max(4, int(0.0012 * SR))
    out[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return out


def synth_tight_707_snare(dur: float = 0.20) -> np.ndarray:
    """Snappy 1980s TR-707 / LinnDrum snare with woody knock + crisp wire snap."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (212.0 + 82.0 * np.exp(-t / 0.008)) * t) * np.exp(-t / 0.030)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1500.0, 6200.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.056)
    snare = np.tanh((0.75 * tone + 0.88 * snap) * 1.85).astype(np.float32)
    atk = max(4, int(0.0015 * SR))
    snare[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return snare


def synth_80s_tom(f_start: float = 215.0, f_end: float = 132.0, dur: float = 0.22) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = f_end + (f_start - f_end) * np.exp(-t / 0.038)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    tom = (np.tanh(np.sin(phase) * 1.65) * np.exp(-t / 0.085)).astype(np.float32)
    atk = max(4, int(0.0015 * SR))
    tom[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return tom


def make_svema_tape_hiss(n_samples: int) -> np.ndarray:
    w = rng.standard_normal((n_samples, 2)).astype(np.float32)
    bp = butter(2, [500.0, 4800.0], btype="bandpass", fs=SR, output="sos")
    return (sosfilt(bp, w, axis=0) * 0.0038).astype(np.float32)


def main():
    t0 = time.time()
    print(f"=== Rendering DUMBEST GIRL ALIVE — 142 BPM Soviet Post-Punk Remix (A Minor, {N_BARS} bars) ===")

    # 1. Time-Stretch Official Stems (150 -> 142 BPM, 0.0 st native A Minor)
    if BARITONE_MODE:
        print(f"1/6 Building Viktor Tsoi / Molchat Doma baritone vocal (-12 st, -3.2 st formant, {TIME_RATIO:.4f}x)...")
        vox_142 = build_baritone_vocal_r3(
            os.path.join(STEM_DIR, "Vocal.wav"),
            os.path.join(WORK_DIR, "vocal_142_am_baritone.wav"),
            TIME_RATIO,
            formant_shift_st=-3.2,
        )
    else:
        print(f"1/6 Time-stretching official stems (150 -> 142 BPM, ratio={TIME_RATIO:.4f}x, A Minor)...")
        vox_142 = stretch_stem_r3(
            os.path.join(STEM_DIR, "Vocal.wav"),
            os.path.join(WORK_DIR, "vocal_142_am.wav"),
            TIME_RATIO, PITCH_ST, formant=True,
        )
    gtr_142 = stretch_stem_r3(
        os.path.join(STEM_DIR, "Guitar.wav"),
        os.path.join(WORK_DIR, "guitar_142_am.wav"),
        TIME_RATIO, PITCH_ST, formant=False,
    )
    fx_142 = stretch_stem_r3(
        os.path.join(STEM_DIR, "FX.wav"),
        os.path.join(WORK_DIR, "fx_142_am.wav"),
        TIME_RATIO, PITCH_ST, formant=False,
    )
    synth_142 = stretch_stem_r3(
        os.path.join(STEM_DIR, "Synth.wav"),
        os.path.join(WORK_DIR, "synth_142_am.wav"),
        TIME_RATIO, PITCH_ST, formant=False,
    )

    # 2. Woody 1980s LinnDrum / TR-707 Motorik Soviet Post-Punk Drum Machine
    print("2/6 Programming 142 BPM LinnDrum/TR-707 drums & 80s tom fills...")
    drums_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    snare_only = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick_h = synth_woody_linndrum_kick()
    snare_h = synth_tight_707_snare()
    tom_hi = synth_80s_tom(240.0, 150.0)
    tom_mid = synth_80s_tom(190.0, 125.0)
    tom_lo = synth_80s_tom(155.0, 108.0)

    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 4 or bar >= 83:
            continue

        # Breakdown Bars 60–65: stark minimal coldwave drum pulse (kick + crisp 8th closed hats)
        if 60 <= bar < 66:
            add_stereo(drums_dry, kick_h, bt + 0.0 * BEAT, gain=0.85)
            add_stereo(drums_dry, kick_h, bt + 2.0 * BEAT, gain=0.80)
            for e in range(8):
                hc = patch_metallic_909_hat(dur=0.026, open_hat=False)
                add_stereo(drums_dry, hc, bt + e * EIGHTH, gain=0.18 if (e % 2 == 0) else 0.12)
            continue

        # Bar 66–67: 80s Post-Punk Tom & Snare Roll into Final Chorus (Bar 68)
        if bar == 66:
            for e in range(8):
                add_stereo(snare_only, snare_h, bt + e * EIGHTH, gain=0.55 + 0.35 * (e / 8.0))
            continue
        if bar == 67:
            for idx, (tm, off) in enumerate([(tom_hi, 0.0), (tom_hi, 0.5), (tom_mid, 1.0), (tom_mid, 1.5), (tom_lo, 2.0), (tom_lo, 2.5)]):
                add_stereo(drums_dry, tm, bt + off * BEAT, gain=0.88, pan=-0.22 + 0.08 * idx)
            add_stereo(snare_only, snare_h, bt + 3.0 * BEAT, gain=1.02)
            add_stereo(snare_only, snare_h, bt + 3.5 * BEAT, gain=1.08)
            continue

        # Intro Bars 4–13: tight motorik post-punk pulse building into Bar 14
        intro_scale = 0.80 if bar < 14 else 1.00
        # Classic Kino / Molchat Doma kick pattern: Beat 1, 2-and (occasionally), Beat 3
        add_stereo(drums_dry, kick_h, bt + 0.0 * BEAT, gain=1.02 * intro_scale)
        if bar >= 14 and (bar % 2 == 1):
            add_stereo(drums_dry, kick_h, bt + 1.5 * BEAT, gain=0.78 * intro_scale)
        add_stereo(drums_dry, kick_h, bt + 2.0 * BEAT, gain=0.96 * intro_scale)
        add_stereo(drums_dry, kick_h, bt + 2.5 * BEAT, gain=0.68 * intro_scale)

        # Crisp Beat 2 & 4 TR-707 snare
        add_stereo(snare_only, snare_h, bt + 1.0 * BEAT, gain=0.96 * intro_scale)
        add_stereo(snare_only, snare_h, bt + 3.0 * BEAT, gain=1.02 * intro_scale)

        # Steady mechanical 8th-note hi-hat (accented on downbeats, open hat on bar-end upbeat)
        for e in range(8):
            is_open = (bar >= 14 and e == 7)
            ht = patch_metallic_909_hat(dur=0.11 if is_open else 0.028, open_hat=is_open)
            g = (0.28 if is_open else (0.22 if e % 2 == 0 else 0.14)) * intro_scale
            add_stereo(drums_dry, ht, bt + e * EIGHTH, gain=g, pan=0.06 if e % 2 else -0.06)

        # 80s LinnDrum tom fill at end of every 8-bar phrase (Bars 13, 27, 43, 59)
        if bar in (13, 27, 43, 59):
            add_stereo(drums_dry, tom_hi, bt + 2.5 * BEAT, gain=0.85, pan=-0.18)
            add_stereo(drums_dry, tom_mid, bt + 3.0 * BEAT, gain=0.88, pan=0.0)
            add_stereo(drums_dry, tom_lo, bt + 3.5 * BEAT, gain=0.92, pan=0.18)

    snare_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        snare_only,
        SR,
        {"dry_level": 82.0, "early_level": 18.0, "late_level": 28.0, "decay_s": 0.95, "low_cut_hz": 200.0, "high_cut_hz": 5800.0},
    )
    # Keep Soviet Post-Punk drums focused & tight (nearly mono)
    drums_raw = drums_dry + snare_wet
    dm = drums_raw.mean(axis=1)
    drums_tight = 0.80 * np.stack([dm, dm], axis=1) + 0.20 * drums_raw
    drums_bus = norm_rms(drums_tight, -10.4)

    # 3. DRIVING 8TH-NOTE PICKED POST-PUNK BASS (FluidSynth Prog 34 Electric Bass Pick, dead mono!)
    print("3/6 Rendering driving 8th-note picked post-punk bassline (Am -> F -> E -> G#dim7)...")
    # A Minor roots: A1=33, F1=29, E1=28, G#1=32 (matches original A Minor / Phrygian stem!)
    roots = [33, 29, 28, 32]
    bass_events = []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar >= 83:
            continue
        rm = roots[bar % 4]
        # Bar 60–65 breakdown: sparse half-note root pulse
        if 60 <= bar < 66:
            bass_events.append((0, 34, bt, BEAT * 1.85, rm + 12, 88))
            bass_events.append((0, 34, bt + 2.0 * BEAT, BEAT * 1.85, rm + 12, 84))
            continue
        # Relentless 8th-note picked Soviet post-punk bass starting right at Bar 0!
        for e in range(8):
            note = rm + 12
            # Classic Peter Hook / Kino octave jump on last 8th of bar 3 & 4
            if e == 7 and (bar % 4 in (2, 3)):
                note = rm + 24
            vel = 104 if (e % 2 == 0) else 92
            bass_events.append((0, 34, bt + e * EIGHTH, EIGHTH * 0.90, note, vel))

    bass_raw = render_fluidsynth_events(bass_events, TOTAL_DUR, bpm=BPM, sr=SR)
    bass_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=48.0),
        pb.PeakFilter(cutoff_frequency_hz=175.0, gain_db=4.0, q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=950.0, gain_db=2.5, q=1.1),
        pb.Distortion(drive_db=7.5),
        pb.LowpassFilter(cutoff_frequency_hz=2600.0),
    ])(bass_raw.T, SR).T.astype(np.float32)
    bm = bass_fx.mean(axis=1)
    bass_bus = norm_rms(np.stack([bm, bm], axis=1), -9.8)

    # 4. JANGLY VINTAGE CE-2 CHORUS POST-PUNK GUITAR (FluidSynth Prog 27 Clean Guitar — starts Bar 0!)
    print("4/6 Rendering vintage CE-2 chorus post-punk clean guitar & bleak Soviet synths...")
    gtr_arps = [
        [57, 60, 64, 69, 64, 60, 64, 67],  # Am
        [53, 57, 60, 65, 60, 57, 60, 64],  # F
        [52, 56, 59, 64, 59, 56, 59, 62],  # E
        [56, 59, 62, 68, 62, 59, 56, 62],  # G#dim7
    ]
    gtr_events = []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar >= 83 or (64 <= bar < 68):
            continue
        pat = gtr_arps[bar % 4]
        vel_base = 84 if bar < 14 else 94
        for e in range(8):
            gtr_events.append((1, 27, bt + e * EIGHTH, EIGHTH * 1.15, pat[e], vel_base if e % 2 == 0 else vel_base - 10))

    pgtr_raw = render_fluidsynth_events(gtr_events, TOTAL_DUR, bpm=BPM, sr=SR)
    pgtr_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=210.0),
        pb.PeakFilter(cutoff_frequency_hz=580.0, gain_db=2.8, q=0.9),
        pb.Chorus(rate_hz=1.1, depth=0.45, mix=0.52),
        pb.Distortion(drive_db=3.2),
        pb.LowpassFilter(cutoff_frequency_hz=4200.0),
    ])(pgtr_raw.T, SR).T.astype(np.float32)
    pgtr_wet = process_hall_fx_vst3(pgtr_fx, SR, wet_pct=34.0)
    pgtr_bus = norm_rms(pgtr_wet, -10.8)

    # Cold Soviet String-Machine Pad (band-limited 250 Hz - 2.8 kHz) + Molchat Doma Coldwave Lead
    chords_am = [
        [57, 60, 64, 69],  # Am
        [53, 57, 60, 65],  # F
        [52, 56, 59, 64],  # E
        [56, 59, 62, 68],  # G#dim7
    ]
    cold_lead_4bar = [
        [(0, 76, 3.0), (4, 72, 2.0), (6, 71, 2.0), (8, 69, 4.0), (12, 72, 4.0)],
        [(0, 72, 3.0), (4, 71, 2.0), (6, 69, 2.0), (8, 65, 4.0), (12, 69, 4.0)],
        [(0, 71, 3.0), (4, 69, 2.0), (6, 68, 2.0), (8, 64, 4.0), (12, 68, 4.0)],
        [(0, 71, 4.0), (4, 68, 4.0), (8, 64, 4.0), (12, 68, 4.0)],
    ]
    pad_notes, lead_notes = [], []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar >= 83:
            continue
        if bar >= 4:
            for nm in chords_am[bar % 4]:
                pad_notes.append((bt, BAR * 0.96, nm, 72 if bar < 14 else 82))
        if (14 <= bar < 28) or (44 <= bar < 60) or (68 <= bar < 82):
            for st, nm, d_st in cold_lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.92, nm, 84))

    pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    bp_pad = butter(2, [250.0, 2800.0], btype="bandpass", fs=SR, output="sos")
    pad_bus = norm_rms(process_hall_fx_vst3(sosfiltfilt(bp_pad, pad_raw, axis=0).astype(np.float32), SR, wet_pct=42.0), -14.8)

    lead_raw = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, sr=SR)
    lp_lead = butter(2, 3400.0, btype="low", fs=SR, output="sos")
    lead_wet = process_hall_fx_vst3(
        ping_pong_tempo_delay(sosfiltfilt(lp_lead, lead_raw, axis=0).astype(np.float32), SR, delay_sec=BEAT * 0.75, feedback=0.38, wet=0.26, lp_hz=3600.0),
        SR, wet_pct=36.0,
    )
    lead_bus = norm_rms(lead_wet, -15.6)

    # 5. SOVIET CONCRETE-STAIRWELL TAPE-CHORUS VOCALS & OFFICIAL GUITAR WASH
    if BARITONE_MODE:
        print("5/6 Bathing baritone Viktor Tsoi / Molchat Doma vocals in concrete hall, tape drive & chorus...")
        vox_eq = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=95.0),
            pb.PeakFilter(cutoff_frequency_hz=185.0, gain_db=2.2, q=0.9),
            pb.PeakFilter(cutoff_frequency_hz=420.0, gain_db=-2.2, q=1.1),
            pb.PeakFilter(cutoff_frequency_hz=2300.0, gain_db=4.4, q=0.95),
            pb.HighShelfFilter(cutoff_frequency_hz=5200.0, gain_db=1.8),
            pb.Chorus(rate_hz=0.70, depth=0.30, mix=0.28),
            pb.Compressor(threshold_db=-16.0, ratio=4.2, attack_ms=5.0, release_ms=75.0),
            pb.Gain(gain_db=5.4),
            pb.Distortion(drive_db=4.8),
            pb.LowpassFilter(cutoff_frequency_hz=7600.0),
        ])(vox_142.T, SR).T.astype(np.float32)
        vox_del = ping_pong_tempo_delay(vox_eq, SR, delay_sec=EIGHTH * 1.5, feedback=0.40, wet=0.20, lp_hz=4200.0)
        vox_bus = process_hall_fx_vst3(vox_del, SR, wet_pct=34.0)
    else:
        print("5/6 Bathing stretched A-Minor vocals in Soviet concrete hall, tape saturation & vintage chorus...")
        vox_eq = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=190.0),
            pb.PeakFilter(cutoff_frequency_hz=2400.0, gain_db=3.6, q=0.95),
            pb.Chorus(rate_hz=0.75, depth=0.34, mix=0.30),
            pb.Compressor(threshold_db=-16.0, ratio=3.8, attack_ms=5.0, release_ms=80.0),
            pb.Gain(gain_db=4.8),
            pb.Distortion(drive_db=4.2),
            pb.LowpassFilter(cutoff_frequency_hz=8200.0),
        ])(vox_142.T, SR).T.astype(np.float32)
        vox_del = ping_pong_tempo_delay(vox_eq, SR, delay_sec=EIGHTH * 1.5, feedback=0.38, wet=0.20, lp_hz=4800.0)
        vox_bus = process_hall_fx_vst3(vox_del, SR, wet_pct=32.0)

    # Wash official stretched guitar stem in dark CE-2 chorus & tuck behind picked post-punk guitar
    ogtr_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=200.0),
        pb.Chorus(rate_hz=1.3, depth=0.42, mix=0.48),
        pb.LowpassFilter(cutoff_frequency_hz=3800.0),
    ])(gtr_142.T, SR).T.astype(np.float32)
    ogtr_bus = process_hall_fx_vst3(ogtr_fx, SR, wet_pct=38.0)

    # Deep Vocal-Pocket Ducking (organic post-punk balance — NO heavy EDM sidechain pump!)
    venv = np.sqrt(uniform_filter1d(vox_142.mean(axis=1) ** 2, size=int(0.16 * SR)) + 1e-12)
    v_thr = np.percentile(venv[venv > 1e-3], 80) if np.any(venv > 1e-3) else 1.0
    venv = np.clip(venv / (v_thr + 1e-6), 0.0, 1.0)
    vd = (1.0 - (0.48 if BARITONE_MODE else 0.44) * venv)[:, np.newaxis].astype(np.float32)
    vd_bass = (1.0 - (0.24 if BARITONE_MODE else 0.0) * venv)[:, np.newaxis].astype(np.float32)
    vd_lead = (1.0 - 0.70 * venv)[:, np.newaxis].astype(np.float32)

    tape_hiss = make_svema_tape_hiss(TOTAL_LEN)
    inst_mix = (
        drums_bus * 0.96
        + bass_bus * 0.98 * vd_bass
        + pgtr_bus * 1.00 * vd
        + ogtr_bus * 0.62 * vd
        + pad_bus * 0.84 * vd
        + lead_bus * 0.80 * vd_lead
        + fx_142 * 0.76 * vd
        + synth_142 * 0.70 * vd
        + tape_hiss
    )

    VOX_GAIN = 2.25 if BARITONE_MODE else 2.05
    vox_scaled = (vox_bus * VOX_GAIN).astype(np.float32)
    full_mix = inst_mix + vox_scaled
    full_mix = tape_stop(full_mix, SR, t_start=83.0 * BAR, t_dur=2.0 * BAR, curve_exp=2.0, min_speed=0.02)

    # Smooth 0.75 s raised-cosine outro fade (< -45 dBFS)
    fade_n = int(0.75 * SR)
    fade_curve = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))))[:, np.newaxis]
    full_mix[-fade_n:] *= fade_curve

    # Pure mono below 150 Hz before mastering
    lp150 = butter(3, 150.0, btype="low", fs=SR, output="sos")
    lo = sosfiltfilt(lp150, full_mix, axis=0).astype(np.float32)
    lm = lo.mean(axis=1)
    full_tight = np.stack([lm, lm], axis=1) + (full_mix - lo)

    # 6. 6-Stage Real Linux VST3 Master (-6.8 LUFS) + Ceiling (-0.8 dBFS) + Post-Limiter DC Block
    print("6/6 Running 6-Stage Real Linux VST3 Master (-6.8 LUFS, Svema tape warmth)...")
    mastered, rep = master_track_vst3(np.clip(full_tight, -1.6, 1.6), SR, target_lufs=-6.8, ceiling_db=-0.8)
    mastered = pb.Pedalboard([pb.Limiter(threshold_db=-0.85, release_ms=40.0)])(mastered.T, SR).T.astype(np.float32)
    mastered = (mastered - np.mean(mastered, axis=0, keepdims=True)).astype(np.float32)
    peak_cap = float(10.0 ** (-0.8 / 20.0))
    cur_pk = float(np.max(np.abs(mastered)))
    if cur_pk > peak_cap:
        mastered = (mastered * (peak_cap / cur_pk)).astype(np.float32)

    suffix = "_baritone" if BARITONE_MODE else ""
    out_main = f"dumbest_girl_alive_soviet_postpunk{suffix}_142bpm.mp3"
    out_vox = f"dumbest_girl_alive_postpunk{suffix}_vox_only.mp3"
    out_inst = f"dumbest_girl_alive_postpunk{suffix}_inst_only.mp3"

    for arr, fname, br in [
        (mastered, out_main, "320k"),
        (vox_scaled, out_vox, "192k"),
        (inst_mix, out_inst, "192k"),
    ]:
        w = os.path.join(WORK_DIR, fname.replace(".mp3", ".wav"))
        m = os.path.join(OUT_DIR, fname)
        sf.write(w, np.clip(np.nan_to_num(arr), -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(["ffmpeg", "-y", "-i", w, "-b:a", br, m, "-loglevel", "error"], check=True)

    print(
        f"DONE in {time.time() - t0:.1f}s -> {out_main} | "
        f"LUFS={rep['after']['lufs']:.2f} | Crest={rep['after']['crest_db']:.2f} dB"
    )


if __name__ == "__main__":
    main()
