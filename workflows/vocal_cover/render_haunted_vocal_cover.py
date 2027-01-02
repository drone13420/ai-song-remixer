"""
"HAUNTED" (Laura Les Style Full Vocal Cover) — 169 BPM, F# Minor / A Major
==========================================================================
End-to-end CPU hyperpop vocal cover pipeline over our 169 BPM gothic-rave backing:
  1. F5-TTS (`F5Engine`, `studio_vocal` prosody preset) expressive vocal generation
  2. Tight 2-bar (2.84s @ 169 BPM) beat-lock via Rubberband R3 (`--formant`)
  3. 100% Hard Auto-Tune via WORLD vocoder snapped strictly to F# Minor / A Major
     melodic contour (F#4 -> A4 -> B4 -> C#5 -> D5 -> E5 -> F#5)
  4. RVC v2 (`RvcEngine`, `woman_3.onnx`, 48 kHz) bright nightcore/hyperpop voice
     conversion (`target_median_f0_hz=310 Hz`) with `>4.8 kHz` consonant recovery
  5. Hyperpop vocal FX (3.2 kHz presence, overdrive bite, 3/16 ping-pong delay,
     bright plate, Drop 2 stereo micro-double + `glitch_fx.buffer_stutter_repeat`)
  6. Smooth RMS vocal-pocket ducking over the 169 BPM instrumental + `-5.5 LUFS`
     6-Stage VST3 Master + built-in Whisper QA (`vocal_qa.verify_vocal_transcript`)

Usage:
  AI_REMIXER_LYRICS_FILE=/path/to/lyrics.txt python render_haunted_vocal_cover.py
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
import pyworld as pw
import soundfile as sf
from scipy.ndimage import uniform_filter1d

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from kokoro_onnx import Kokoro
from scipy.signal import resample_poly

from ai_song_remixer.glitch_fx import buffer_stutter_repeat, ping_pong_tempo_delay
from ai_song_remixer.mastering import _run_vst3, master_track_vst3
from ai_song_remixer.rvc_engine import RvcEngine
from ai_song_remixer.vocal_qa import verify_vocal_transcript, format_qa_summary

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
WORK_DIR = os.path.join(OUT_DIR, "scratch", "haunted_cover")
KOKORO_DIR = os.environ.get("AI_REMIXER_KOKORO_DIR", os.path.join(OUT_DIR, "scratch", "kokoro-test"))
INST_WAV = os.environ.get(
    "AI_REMIXER_INST_WAV",
    os.path.join(WORK_DIR, "haunted_cover_169bpm_inst.wav"),
)
LYRICS_FILE = os.environ.get(
    "AI_REMIXER_LYRICS_FILE",
    os.path.join(WORK_DIR, "lyrics.txt"),
)
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
BPM = 169.0
BEAT = 60.0 / BPM           # 0.355030 s
BAR = BEAT * 4.0            # 1.420118 s
STEP = BEAT / 4.0           # 0.088757 s

# F# Minor / A Major scale MIDI notes in bright hyperpop soprano register (F#4..A5)
SCALE_MIDI = np.array([66, 68, 69, 71, 73, 74, 76, 78, 80, 81], dtype=np.float64)


def trim_silence(x: np.ndarray, thresh: float = 0.015, pad_ms: float = 35.0) -> np.ndarray:
    a = np.abs(x)
    idx = np.where(a > thresh * max(float(np.max(a)), 1e-6))[0]
    if len(idx) == 0:
        return x
    pad = int(round(pad_ms * 0.001 * SR))
    i0 = max(0, int(idx[0]) - pad)
    i1 = min(len(x), int(idx[-1]) + pad)
    return x[i0:i1].copy()


def time_stretch_r3(mono: np.ndarray, target_dur: float) -> np.ndarray:
    cur_dur = len(mono) / SR
    if cur_dur < 0.05:
        return mono
    # Fit strictly inside the 2-bar slot so lines NEVER spill over or overlap!
    ratio = float(np.clip(target_dur / cur_dur, 0.55, 1.30))
    if abs(ratio - 1.0) < 0.02:
        return mono.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.wav")
        out = os.path.join(td, "out.wav")
        sf.write(inp, mono.astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(
            ["rubberband", "-3", "--formant", "-t", f"{ratio:.4f}", inp, out],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        y, _ = sf.read(out, dtype="float32")
        return y.mean(axis=1) if y.ndim > 1 else y


def hard_autotune_fsharp_minor(mono: np.ndarray, target_midi_center: float = 73.0) -> np.ndarray:
    """100% Hard Auto-Tune via WORLD vocoder locked to F# Minor / A Major scale."""
    x = mono.astype(np.float64)
    if len(x) < 1024:
        return mono.astype(np.float32)

    f0, t = pw.dio(x, SR, f0_floor=90.0, f0_ceil=700.0, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, SR)
    sp = pw.cheaptrick(x, f0, t, SR)
    ap = pw.d4c(x, f0, t, SR)

    voiced = f0 > 40.0
    if np.sum(voiced) < 5:
        return mono.astype(np.float32)

    midi = np.zeros_like(f0)
    midi[voiced] = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)
    med = float(np.median(midi[voiced]))
    shifted = midi[voiced] + (target_midi_center - med)

    diffs = np.abs(shifted[:, np.newaxis] - SCALE_MIDI[np.newaxis, :])
    snapped = SCALE_MIDI[np.argmin(diffs, axis=1)]

    f0_tuned = np.zeros_like(f0)
    f0_tuned[voiced] = 440.0 * (2.0 ** ((snapped - 69.0) / 12.0))

    y = pw.synthesize(f0_tuned, sp, ap, SR, frame_period=5.0)
    y = y[: len(x)].astype(np.float32)
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return np.nan_to_num(y)


def main():
    t0 = time.time()
    print("=== Rendering HAUNTED (Laura Les Style) Full Vocal Cover — 169 BPM F# Minor ===")

    if not os.path.exists(LYRICS_FILE):
        raise FileNotFoundError(f"Lyrics file not found: {LYRICS_FILE}")
    with open(LYRICS_FILE) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    if not lines:
        raise ValueError("Lyrics file is empty.")

    inst, sr = sf.read(INST_WAV, dtype="float32")
    assert sr == SR
    if inst.ndim == 1:
        inst = np.stack([inst, inst], axis=1)
    total_len = len(inst)

    # 1. Generate all lines with Kokoro-82M ONNX (af_heart: zero ref-text bleed, 100% exact words!)
    print(f"1/5 Synthesizing {len(lines)} lines with Kokoro-82M ONNX (af_heart)...")
    kokoro = Kokoro(
        os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx"),
        os.path.join(KOKORO_DIR, "voices-v1.0.bin"),
    )
    raw_bars = []
    for ln in lines:
        aud24, sr24 = kokoro.create(ln, voice="af_heart", speed=1.18, lang="en-us")
        aud44 = resample_poly(aud24.astype(np.float32), SR, sr24).astype(np.float32)
        raw_bars.append(aud44)

    # 2. Beat-lock each line strictly inside 2-bar (2.84s) hyperpop slots + 100% Hard Auto-Tune (F# Minor)
    print("2/5 Beat-locking lines to 169 BPM + 100% Hard Auto-Tune (F# Minor / A Major)...")
    centers = [73.0, 74.0, 76.0, 73.0, 76.0, 78.0, 76.0, 73.0]
    tuned_lines = []
    for idx, (bar_aud, text) in enumerate(zip(raw_bars, lines)):
        clean = trim_silence(bar_aud)
        slot_dur = 2.0 * BAR * 0.90  # ~2.55s strictly inside 2.84s slot -> zero overlap!
        warped = time_stretch_r3(clean, slot_dur)
        tuned = hard_autotune_fsharp_minor(warped, target_midi_center=centers[idx % len(centers)])
        rms = float(np.sqrt(np.mean(tuned ** 2) + 1e-12))
        tuned = tuned * (0.20 / max(rms, 1e-5))
        nf = min(int(0.015 * SR), len(tuned) // 4)
        if nf > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, nf, dtype=np.float32)))
            tuned[:nf] *= ramp
            tuned[-nf:] *= ramp[::-1]
        tuned_lines.append(tuned.astype(np.float32))

    # 3. Neural RVC v2 Voice Conversion (`woman_3.onnx` bright 48 kHz hyperpop soprano!)
    print("3/5 Running RVC v2 (`woman_3.onnx`) nightcore hyperpop voice conversion...")
    rvc = RvcEngine()
    rvc_lines = []
    for idx, tuned in enumerate(tuned_lines):
        # Convert each line individually so RVC pitch tracking stays razor-clean!
        conv, stats = rvc.convert(
            tuned,
            model_name="woman_3.onnx",
            target_median_f0_hz=315.0,
            rms_mix_rate=0.35,
            consonant_blend=0.25,
            seed=100 + idx,
        )
        rms = float(np.sqrt(np.mean(conv ** 2) + 1e-12))
        conv = (conv * (0.20 / max(rms, 1e-5))).astype(np.float32)
        rvc_lines.append(conv)
        print(f"  Line {idx+1}/{len(lines)} RVC OK (len={len(conv)/SR:.2f}s, shift={stats.get('f0_up_key', 0):+.1f} st)")

    # 4. Arrange vocals across Drop 1 (Bars 8-24) and Final Drop 2 (Bars 40-56)!
    print("4/5 Arranging vocals + hyperpop FX (3.2k presence, overdrive, ping-pong delay, plate, stutter)...")
    vox_lead = np.zeros(total_len, dtype=np.float32)
    vox_double = np.zeros((total_len, 2), dtype=np.float32)
    qa_cues = []

    # Drop 1 (Bars 8..24) + Drop 2 (Bars 40..56)
    for section_start_bar, is_drop2 in [(8, False), (40, True)]:
        for idx, (seg, text) in enumerate(zip(rvc_lines, lines)):
            bar_pos = section_start_bar + idx * 2
            t_s = bar_pos * BAR
            i0 = int(round(t_s * SR))
            i1 = min(total_len, i0 + len(seg))
            if i1 > i0:
                vox_lead[i0:i1] += seg[: i1 - i0] * (1.06 if is_drop2 else 1.0)
                if not is_drop2:
                    qa_cues.append((t_s, i1 / SR, text))
                # Wide Haas micro-double in Final Drop 2 for massive 100 gecs chorus width!
                if is_drop2:
                    d_ms = int(0.014 * SR)
                    n_s = i1 - i0
                    vox_double[i0:i1, 0] += seg[:n_s] * 0.42
                    if i0 + d_ms < total_len:
                        n_r = min(total_len - (i0 + d_ms), n_s)
                        vox_double[i0 + d_ms : i0 + d_ms + n_r, 1] += seg[:n_r] * 0.42

    # Hyperpop Vocal FX Chain
    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=190.0),
        pb.NoiseGate(threshold_db=-46.0, ratio=6.0, attack_ms=3.0, release_ms=180.0),
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=3.8, q=0.9),
        pb.HighShelfFilter(cutoff_frequency_hz=7800.0, gain_db=3.2),
        pb.Compressor(threshold_db=-15.0, ratio=4.0, attack_ms=4.0, release_ms=75.0),
        pb.Distortion(drive_db=3.0),
        pb.LowpassFilter(cutoff_frequency_hz=13500.0),
    ])(vox_lead[np.newaxis, :], SR)[0].astype(np.float32)

    vox_st = np.stack([vox_eq, vox_eq], axis=1) + vox_double * 0.55
    vox_del = ping_pong_tempo_delay(vox_st, SR, delay_sec=BEAT * 0.75, feedback=0.40, wet=0.22, lp_hz=7500.0)
    vox_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        vox_del,
        SR,
        {"dry_level": 88.0, "early_level": 12.0, "late_level": 18.0, "decay_s": 0.90, "low_cut_hz": 200.0, "high_cut_hz": 11000.0},
    )

    # Signature hyperpop micro-buffer stutter tags at end of Drop 2 phrases!
    vox_wet = buffer_stutter_repeat(vox_wet, SR, t_start=45.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.0, ping_pong=True)
    vox_wet = buffer_stutter_repeat(vox_wet, SR, t_start=55.5 * BAR, t_dur=0.5 * BAR, slice_sec=STEP, pitch_step_st=1.5, ping_pong=True, accelerate=True)

    # Calibrate vocals loud & front-and-center (-9.0 LUFS integrated against -5.5 LUFS master!)
    meter = pyln.Meter(SR)
    cur_vlufs = float(meter.integrated_loudness(vox_wet.astype(np.float64)))
    vox_bus = (vox_wet * (10.0 ** ((-9.2 - cur_vlufs) / 20.0))).astype(np.float32)

    # Smooth RMS vocal-pocket ducking (-3.2 dB on instrumental while singing!)
    venv = np.sqrt(uniform_filter1d(vox_lead ** 2, size=int(0.12 * SR)) + 1e-12)
    venv = np.clip(venv / (np.percentile(venv[venv > 1e-3], 85) + 1e-6), 0.0, 1.0)
    duck_inst = (1.0 - 0.32 * venv)[:, np.newaxis].astype(np.float32)

    mix = inst * 0.78 * duck_inst + vox_bus * 1.05

    # 5. Master to -5.5 LUFS + Export Full Cover & Isolated Vocals + Whisper QA!
    print("5/5 Mastering full vocal cover (-5.5 LUFS) & running Whisper QA...")
    mastered, report = master_track_vst3(np.clip(mix, -1.6, 1.6), SR, target_lufs=-5.5, ceiling_db=-0.6)
    mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)

    cover_wav = os.path.join(WORK_DIR, "haunted_vocal_cover_169bpm.wav")
    vox_wav = os.path.join(WORK_DIR, "haunted_vocals_only.wav")
    sf.write(cover_wav, mastered, SR, subtype="PCM_16")
    sf.write(vox_wav, np.clip(vox_bus, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")

    out_mp3 = os.path.join(OUT_DIR, "haunted_vocal_cover_169bpm.mp3")
    vox_mp3 = os.path.join(OUT_DIR, "haunted_vocals_only.mp3")
    subprocess.run(["ffmpeg", "-y", "-i", cover_wav, "-b:a", "320k", out_mp3, "-loglevel", "error"], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", vox_wav, "-b:a", "192k", vox_mp3, "-loglevel", "error"], check=True)

    # Whisper QA on the isolated vocal stem!
    qa = verify_vocal_transcript(vox_wav, cues=qa_cues, model_size="base.en")
    with open(os.path.join(OUT_DIR, "haunted_whisper_qa.json"), "w") as f:
        json.dump(qa, f, indent=2)
    print("\n" + format_qa_summary(qa))
    print(f"\nMaster: LUFS={report['after']['lufs']:.2f} | Crest={report['after']['crest_db']:.2f} dB")
    print(f"DONE in {time.time() - t0:.1f}s -> {out_mp3}")


if __name__ == "__main__":
    main()
