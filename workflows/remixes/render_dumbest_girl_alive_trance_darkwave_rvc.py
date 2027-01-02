"""
"DUMBEST GIRL ALIVE" (100 gecs) — 134 BPM Trance-Darkwave Remix (RVC v2 Vocals)
================================================================================
Takes the 134.0 BPM G-Minor Trance-Darkwave remix pipeline and adds a phrase-segmented
CPU ONNX **RVC v2** (`ContentVec-768` + `RMVPE` + `woman_2.onnx`) vocal conversion stage
on the Rubberband R3 time-stretched vocal stem:
  1. Time-stretches `Vocal`, `Guitar`, `FX`, `Synth` from `150.0 -> 134.0 BPM`
     (`ratio = 1.119403x`) and transposes `-2.0 st` (`A Minor -> G Minor`).
  2. Segments the 152 s stretched vocal stem on natural silence gaps (max 10 s per chunk)
     so ContentVec-768 stays fast & memory-safe on CPU with zero instrumental-break noise.
  3. Runs RVC v2 (`f0_up_key = 0.0` exact key lock in G Minor, `rms_mix_rate = 0.45`,
     `consonant_blend = 0.22`) to re-skin the vocals into an icy, unified darkwave-trance
     soprano timbre.
  4. Feeds the RVC v2 vocals through darkwave chorus, dotted-8th ping-pong delay,
     cavernous `DragonflyHallReverb`, and the 6-stage Linux VST3 master bus (`-6.5 LUFS`).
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
from ai_song_remixer.glitch_fx import (
    apply_darkwave_vocoder,
    apply_glados_vocal_fx,
    ping_pong_tempo_delay,
    spectral_fft_freeze_smear,
    tape_stop,
)
from ai_song_remixer.mastering import _run_vst3, master_track_vst3, process_hall_fx_vst3
from ai_song_remixer.rvc_engine import RvcEngine
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
STEM_DIR = os.environ.get("AI_REMIXER_DGA_STEMS", os.path.join(OUT_DIR, "scratch", "dga_stems"))
RVC_DIR = os.environ.get("AI_REMIXER_RVC_DIR", os.path.join(OUT_DIR, "scratch", "rvc-test"))
RVC_MODEL = os.environ.get("AI_REMIXER_RVC_MODEL", "woman_2.onnx")
RVC_F0_SHIFT = float(os.environ.get("AI_REMIXER_RVC_F0_SHIFT", "0.0"))
RVC_AUTOTUNE = float(os.environ.get("AI_REMIXER_RVC_AUTOTUNE", "0.0"))
RVC_VOCODER = os.environ.get("AI_REMIXER_RVC_VOCODER", "0").strip().lower() in ("1", "true", "yes")
RVC_GLADOS = os.environ.get("AI_REMIXER_RVC_GLADOS", "0").strip().lower() in ("1", "true", "yes")
G_HARM_MINOR_PCS = (7, 9, 10, 0, 2, 3, 6)  # G, A, Bb, C, D, Eb, F#
WORK_DIR = os.path.join(OUT_DIR, "scratch", "dga_darkwave")
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
ORIG_BPM = 150.0
BPM = 134.0
TIME_RATIO = ORIG_BPM / BPM     # 1.119402985 (134.0 BPM exact)
PITCH_ST = -2.0                 # A Minor -> G Minor
BEAT = 60.0 / BPM               # 0.447761 s
BAR = BEAT * 4.0                # 1.791045 s
STEP = BEAT / 4.0               # 0.111940 s
EIGHTH = BEAT / 2.0             # 0.223881 s
N_BARS = 85
TOTAL_DUR = N_BARS * BAR        # 152.2388 s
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


def convert_long_vocal_rvc_chunked(
    vox_stereo: np.ndarray,
    rvc: RvcEngine,
    model_name: str = "woman_2.onnx",
    f0_up_key: float = 0.0,
    autotune_scale_pcs=None,
    autotune_strength: float = 0.0,
    max_chunk_sec: float = 9.0,
    silence_thresh: float = 0.006,
    pad_sec: float = 0.15,
    xfade_sec: float = 0.04,
) -> np.ndarray:
    """
    Phrase-segmented RVC v2 conversion for full-length vocal stems.
    Finds active vocal regions and splits long active passages at local RMS minima
    (<= max_chunk_sec) so ContentVec-768 runs cleanly and fast on CPU with zero drift.
    """
    mono = vox_stereo.mean(axis=1).astype(np.float32)
    n = len(mono)

    # 50 ms RMS envelope to locate active vocal phrases
    win = int(0.05 * SR)
    rms = np.sqrt(uniform_filter1d(mono ** 2, size=win) + 1e-12)
    active = rms > silence_thresh

    # Dilate active mask by pad_sec so phrase onsets & tails are never clipped
    pad_n = int(pad_sec * SR)
    active_pad = uniform_filter1d(active.astype(np.float32), size=2 * pad_n + 1) > 0.0

    # Extract contiguous active spans
    diff = np.diff(active_pad.astype(np.int8), prepend=0, append=0)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    max_len = int(max_chunk_sec * SR)
    xfade_n = int(xfade_sec * SR)

    # Sub-split any active span longer than max_chunk_sec at its quietest point
    chunks = []
    for s, e in zip(starts, ends):
        if e - s < int(0.12 * SR):
            continue
        cur = int(s)
        while e - cur > max_len:
            lo = cur + int(max_len * 0.65)
            hi = min(int(e), cur + max_len)
            cut = lo + int(np.argmin(rms[lo:hi]))
            chunks.append((cur, min(int(e), cut + xfade_n)))
            cur = max(cur + 1, cut - xfade_n)
        chunks.append((cur, int(e)))

    at_str = f", hard_autotune={autotune_strength:.2f}" if autotune_strength > 0 else ""
    print(f"   RVC v2 ({model_name}, f0_shift={f0_up_key:+.1f} st{at_str}): processing {len(chunks)} active vocal chunks...")
    out = np.zeros(n, dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)

    for idx, (s, e) in enumerate(chunks):
        seg = mono[s:e]
        conv, meta = rvc.convert(
            seg,
            model_name=model_name,
            f0_up_key=f0_up_key,
            target_median_f0_hz=None,
            rms_mix_rate=0.45,
            consonant_blend=0.22,
            autotune_scale_pcs=autotune_scale_pcs,
            autotune_strength=autotune_strength,
            seed=134 + idx,
        )
        # Smooth Hann edge taper for click-free overlap-add
        w = np.ones(len(conv), dtype=np.float32)
        fade = min(xfade_n, len(conv) // 4)
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            w[:fade] = ramp
            w[-fade:] = ramp[::-1]
        out[s:e] += conv * w
        weight[s:e] += w

    valid = weight > 1e-6
    out[valid] /= weight[valid]

    # Preserve original stereo micro-panning impression by returning dual-mono stereo
    return np.stack([out, out], axis=1).astype(np.float32)


def synth_trance_kick(dur: float = 0.25) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 49.0 + 185.0 * np.exp(-t / 0.013)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.088)
    click = np.sin(2.0 * np.pi * 2800.0 * t) * np.exp(-t / 0.0025) * 0.42
    return np.tanh((body + click) * 2.5).astype(np.float32)


def synth_darkwave_snare(dur: float = 0.22) -> np.ndarray:
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (195.0 + 75.0 * np.exp(-t / 0.010)) * t) * np.exp(-t / 0.036)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1100.0, 7800.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.068)
    snare = np.tanh((0.60 * tone + 1.00 * snap) * 2.0).astype(np.float32)
    # 1.5 ms micro-attack ramp eliminates single-sample onset clicks
    atk = max(4, int(0.0015 * SR))
    snare[:atk] *= np.linspace(0.0, 1.0, atk, dtype=np.float32)
    return snare


def main():
    t0 = time.time()
    print(f"=== Rendering DUMBEST GIRL ALIVE — 134 BPM Trance-Darkwave + RVC v2 ({RVC_MODEL}) ===")

    # 1. Load or Time-Stretch Official Stems (150 -> 134 BPM, -2 st -> G Minor)
    print("1/7 Loading time-stretched G-Minor stems (134.0 BPM)...")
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

    # 2. Phrase-Segmented CPU ONNX RVC v2 Vocal Conversion (locked to G Minor!)
    at_tag = f"_at{int(round(RVC_AUTOTUNE * 100))}" if RVC_AUTOTUNE > 0 else ""
    rvc_cache = os.path.join(WORK_DIR, f"vocal_134_gm_rvc_{os.path.splitext(RVC_MODEL)[0]}_{RVC_F0_SHIFT:+.1f}st{at_tag}.wav")
    if os.path.exists(rvc_cache):
        print(f"2/7 Loading cached RVC v2 vocal stem ({os.path.basename(rvc_cache)})...")
        vox_rvc, sr_c = sf.read(rvc_cache, dtype="float32")
        assert sr_c == SR
        vox_rvc = fit_len(vox_rvc, TOTAL_LEN)
    else:
        print(f"2/7 Running CPU ONNX RVC v2 ({RVC_MODEL}, autotune={RVC_AUTOTUNE:.2f}) on stretched vocal stem...")
        rvc = RvcEngine(rvc_dir=RVC_DIR, sr=SR)
        vox_rvc = convert_long_vocal_rvc_chunked(
            vox_134,
            rvc,
            model_name=RVC_MODEL,
            f0_up_key=RVC_F0_SHIFT,
            autotune_scale_pcs=G_HARM_MINOR_PCS if RVC_AUTOTUNE > 0 else None,
            autotune_strength=RVC_AUTOTUNE,
        )
        sf.write(rvc_cache, np.clip(vox_rvc, -0.99, 0.99), SR, subtype="PCM_16")

    # 3. Driving 134 BPM Dark-Trance Drums
    print("3/7 Programming 134 BPM trance kicks, gated-plate darkwave snares & offbeat 909 hats...")
    drums_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    snare_only = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_hits = []

    kick_h = synth_trance_kick()
    snare_h = synth_darkwave_snare()

    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 6 or (60 <= bar < 66) or bar >= 83:
            continue
        if bar < 10:
            # Soft heartbeat kick pulse entering at Bar 6
            for b in range(4):
                add_stereo(drums_dry, kick_h, bt + b * BEAT, gain=0.45 + 0.06 * (bar - 6))
                kick_hits.append(bt + b * BEAT)
            continue
        if bar < 14:
            for b in range(4):
                add_stereo(drums_dry, kick_h, bt + b * BEAT, gain=0.76)
                kick_hits.append(bt + b * BEAT)
            continue
        if 66 <= bar < 68:
            n_s = 8 if bar == 66 else 16
            for s in range(n_s if bar == 66 else 12):
                add_stereo(snare_only, snare_h, bt + s * (BAR / n_s), gain=0.38 + 0.50 * (s / n_s))
            continue

        for b in range(4):
            tk = bt + b * BEAT
            add_stereo(drums_dry, kick_h, tk, gain=1.04)
            kick_hits.append(tk)
            ho = patch_metallic_909_hat(dur=0.14, open_hat=True)
            add_stereo(drums_dry, ho, tk + EIGHTH, gain=0.34, pan=0.12 if b % 2 else -0.12)
            for sub in (1, 3):
                hc = patch_metallic_909_hat(dur=0.028, open_hat=False)
                add_stereo(drums_dry, hc, tk + sub * STEP, gain=0.16, pan=-0.16 if sub == 1 else 0.16)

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

    # 4. Rolling 16th-Note EBM / Dark-Trance Bassline
    print("4/7 Rendering rolling 16th-note EBM / dark-trance bassline...")
    roots = [31, 27, 26, 30]
    bass_events = []
    for bar in range(N_BARS):
        bt = bar * BAR
        if bar < 4 or (60 <= bar < 66) or bar >= 83:
            continue
        rm = roots[bar % 4]
        if bar < 10:
            # Darkwave 8th-note intro sub-pulse building into Bar 10
            for e in range(8):
                vel = 68 + 4 * (bar - 4)
                bass_events.append((0, 38, bt + e * EIGHTH, EIGHTH * 0.85, rm + 12, vel))
            continue
        for s in range(16):
            if s % 4 == 0:
                continue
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
    bm = bass_fx.mean(axis=1)
    bass_bus = norm_rms(np.stack([bm, bm], axis=1), -10.2)

    # 5. Vital VST3 Dark-Trance Pads, 16th Arp & Gothic Lead
    print("5/7 Rendering Vital VST3 dark-trance pads, 16th arps & gothic lead...")
    chords = [
        [55, 58, 62, 67],
        [51, 55, 58, 63],
        [50, 54, 57, 62],
        [54, 57, 60, 66],
    ]
    trance_arp = [
        [67, 70, 74, 79, 74, 70, 67, 74],
        [63, 67, 70, 75, 70, 67, 63, 70],
        [62, 66, 69, 74, 69, 66, 62, 69],
        [66, 69, 72, 78, 72, 69, 66, 72],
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
        # Start lush dark-trance supersaw pad immediately at Bar 0 (zero dead-air intro!)
        pad_vel = 66 if bar < 6 else (76 if bar < 14 else 88)
        for nm in ch:
            pad_notes.append((bt, BAR * 0.96, nm + 12, pad_vel))
        # Bring in hypnotic 16th trance arp at Bar 2 for immediate forward motion
        if (2 <= bar < 82) and not (66 <= bar < 68):
            arp = trance_arp[bar % 4]
            arp_vel_hi = 72 if bar < 10 else 88
            arp_vel_lo = 60 if bar < 10 else 74
            for s in range(16):
                arp_notes.append((bt + s * STEP, STEP * 0.78, arp[s % 8], arp_vel_hi if (s % 4 == 0) else arp_vel_lo))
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

    # 6. Ghostly Darkwave RVC v2 Vocal (+ Optional Mr.Kitty Vocoder) & Gothic Chorus Guitar Chain
    print("6/7 Processing RVC v2 vocals & guitar through darkwave chorus, dotted-8th delay & gothic hall...")
    orig_rms = float(np.sqrt(np.mean(vox_134 ** 2) + 1e-12))
    rvc_rms = float(np.sqrt(np.mean(vox_rvc ** 2) + 1e-12))
    vox_rvc_matched = (vox_rvc * (orig_rms / rvc_rms)).astype(np.float32)

    if RVC_VOCODER:
        print("   Applying 28-band Mr.Kitty darkwave stereo vocoder (forward lead + wide Vital supersaw choir)...")
        # Feed bright, unfiltered pad_raw supersaw chords as carrier + keep center lead & sibilance crisp!
        vox_stage = apply_darkwave_vocoder(
            modulator=vox_rvc_matched,
            carrier=pad_raw,
            sr=SR,
            n_bands=28,
            f_min=120.0,
            f_max=9600.0,
            env_ms=12.0,
            sibilance_blend=0.36,
            stereo_spread=0.32,
            wet=0.72,
            dry_lead=0.62,
        )
        # Re-match active RMS back to vox_rvc_matched so vocoder never loses vocal loudness
        v_act = np.abs(vox_rvc_matched.mean(axis=1)) > 0.015
        if np.any(v_act):
            ref_r = float(np.sqrt(np.mean(vox_rvc_matched[v_act] ** 2) + 1e-12))
            cur_r = float(np.sqrt(np.mean(vox_stage[v_act] ** 2) + 1e-12))
            if cur_r > 1e-7:
                vox_stage = (vox_stage * (ref_r / cur_r)).astype(np.float32)
    else:
        vox_stage = vox_rvc_matched

    if RVC_GLADOS:
        print("   Applying Portal / Portal 2 GLaDOS Aperture Science AI vocal processor...")
        vox_stage = apply_glados_vocal_fx(
            vox_stage,
            sr=SR,
            metallic_wet=0.38,
            ring_wet=0.11,
            intercom_drive_db=3.6,
        )

    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=170.0),
        pb.PeakFilter(cutoff_frequency_hz=2800.0, gain_db=4.8 if RVC_VOCODER else 4.5, q=0.9),
        pb.HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=2.8 if RVC_VOCODER else 2.5),
        pb.Chorus(rate_hz=0.85, depth=0.26 if RVC_VOCODER else 0.32, mix=0.22 if RVC_VOCODER else 0.28),
        pb.Compressor(threshold_db=-16.0, ratio=3.5, attack_ms=6.0, release_ms=85.0),
        pb.Gain(gain_db=5.0 if RVC_VOCODER else 4.5),
        pb.Distortion(drive_db=2.5),
        pb.LowpassFilter(cutoff_frequency_hz=13500.0),
    ])(vox_stage.T, SR).T.astype(np.float32)
    vox_del = ping_pong_tempo_delay(
        vox_eq, SR, delay_sec=BEAT * 0.75, feedback=0.42, wet=0.18 if RVC_VOCODER else 0.22, lp_hz=6400.0
    )
    vox_rvc_bus = process_hall_fx_vst3(vox_del, SR, wet_pct=21.0 if RVC_VOCODER else 28.0)

    gtr_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=160.0),
        pb.Chorus(rate_hz=1.2, depth=0.40, mix=0.45),
        pb.LowpassFilter(cutoff_frequency_hz=4800.0),
    ])(gtr_134.T, SR).T.astype(np.float32)
    gtr_bus = process_hall_fx_vst3(gtr_fx, SR, wet_pct=36.0)

    # Trance 78% Kick Sidechain + Deep Vocal-Pocket Ducking
    sc = np.ones(TOTAL_LEN, dtype=np.float32)
    dn = int(0.13 * SR)
    curve = 1.0 - np.exp(-np.linspace(0.0, 4.8, dn, dtype=np.float32))
    for tk in kick_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + dn)
        if i1 > i0:
            sc[i0:i1] = np.minimum(sc[i0:i1], curve[: i1 - i0])
    pump = (0.22 + 0.78 * sc)[:, np.newaxis]

    venv = np.sqrt(uniform_filter1d(vox_rvc_matched.mean(axis=1) ** 2, size=int(0.16 * SR)) + 1e-12)
    v_thr = np.percentile(venv[venv > 1e-3], 80) if np.any(venv > 1e-3) else 1.0
    venv = np.clip(venv / (v_thr + 1e-6), 0.0, 1.0)
    duck_depth = 0.58 if RVC_VOCODER else 0.45
    vd = (1.0 - duck_depth * venv)[:, np.newaxis].astype(np.float32)
    vd_lead = (1.0 - (0.76 if RVC_VOCODER else 0.68) * venv)[:, np.newaxis].astype(np.float32)

    inst_mix = (
        fx_134 * 1.05 * vd
        + synth_134 * 1.00 * vd
        + gtr_bus * 0.85 * vd
        + drums_bus * 0.96
        + bass_bus * 0.92
        + pad_bus * pump * vd * (0.82 if RVC_VOCODER else 0.92)
        + arp_bus * pump * vd * 0.86
        + lead_bus * pump * vd_lead * 0.80
    )

    inst_mix = spectral_fft_freeze_smear(inst_mix, SR, t_start=60.0 * BAR, t_dur=3.0 * BAR, n_fft=2048, hop=512, bin_scramble=0, wet=0.45, seed=134)
    VOX_GAIN = 2.65 if RVC_VOCODER else 2.05
    vox_scaled = (vox_rvc_bus * VOX_GAIN).astype(np.float32)
    full_mix = inst_mix + vox_scaled
    full_mix = tape_stop(full_mix, SR, t_start=83.0 * BAR, t_dur=2.0 * BAR, curve_exp=2.0, min_speed=0.02)

    # Smooth 0.75 s raised-cosine outro fade so tail ends cleanly (< -45 dBFS)
    fade_n = int(0.75 * SR)
    fade_curve = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32))))[:, np.newaxis]
    full_mix[-fade_n:] *= fade_curve

    # Pure mono below 150 Hz before mastering
    lp150 = butter(3, 150.0, btype="low", fs=SR, output="sos")
    lo = sosfiltfilt(lp150, full_mix, axis=0).astype(np.float32)
    lm = lo.mean(axis=1)
    full_tight = np.stack([lm, lm], axis=1) + (full_mix - lo)

    # 7. 6-Stage Real Linux VST3 Master (-6.5 LUFS) + Ceiling (-0.8 dBFS) + Post-Limiter DC Block
    print("7/7 Running 6-Stage Real Linux VST3 Master (-6.5 LUFS)...")
    mastered, rep = master_track_vst3(np.clip(full_tight, -1.6, 1.6), SR, target_lufs=-6.5, ceiling_db=-0.8)
    mastered = pb.Pedalboard([pb.Limiter(threshold_db=-0.85, release_ms=40.0)])(mastered.T, SR).T.astype(np.float32)
    mastered = (mastered - np.mean(mastered, axis=0, keepdims=True)).astype(np.float32)
    peak_cap = float(10.0 ** (-0.8 / 20.0))
    cur_pk = float(np.max(np.abs(mastered)))
    if cur_pk > peak_cap:
        mastered = (mastered * (peak_cap / cur_pk)).astype(np.float32)

    suffix = ""
    if RVC_AUTOTUNE > 0:
        suffix += "_autotune"
    if RVC_VOCODER:
        suffix += "_vocoder"
    if RVC_GLADOS:
        suffix += "_glados"
    out_main = f"dumbest_girl_alive_trance_darkwave_rvc2{suffix}_134bpm.mp3"
    out_vox = f"dumbest_girl_alive_darkwave_rvc2{suffix}_vox_only.mp3"
    out_inst = f"dumbest_girl_alive_darkwave_rvc2{suffix}_inst_only.mp3"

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
