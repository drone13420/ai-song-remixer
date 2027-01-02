"""
"HAUNTED" v2 (Full Singing-Ref F5-TTS + Post-RVC Hyperpop FX Vocal Cover) — 169 BPM, F# Minor
=============================================================================================
Full upgraded hyperpop vocal cover pipeline:
  1. F5-TTS (`F5Engine`) zero-shot singing clone using a tight, exact-transcribed real pop
     singing reference (`AI_REMIXER_SING_REF_WAV` + `AI_REMIXER_SING_REF_TEXT`, 0% ref-text bleed!)
  2. Strict 2-bar `169 BPM` beat-lock (`2.55s` inside `2.84s` slot via `rubberband -3 --formant`)
  3. 100% Hard Auto-Tune (`WORLD` vocoder snapped to F# Minor / A Major scale)
  4. RVC v2 (`RvcEngine`, `woman_3.onnx`, 48 kHz, `310 Hz` soprano register + consonant recovery)
  5. Post-RVC Hyperpop Vocal FX (`glitch_fx.process_hyperpop_vocal`):
       - Drop 1 (Bars  8-24): `nightcore_pc` (+3.5 st bright formant lift, air shelf, chorus, Haas)
       - Drop 2 (Bars 40-56): `gecs_blown`   (+3.0 st formant lift, 8.5 dB clip, comb tube, wavefold, stutters!)
  6. Smooth RMS vocal-pocket ducking over the 169 BPM gothic-rave instrumental + `-5.5 LUFS`
     6-Stage Real Linux VST3 Master + built-in Whisper QA (`vocal_qa.verify_vocal_transcript`)
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import pyloudnorm as pyln
import pyworld as pw
import soundfile as sf
from scipy.ndimage import uniform_filter1d

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.f5_engine import F5Engine
from ai_song_remixer.glitch_fx import process_hyperpop_vocal
from ai_song_remixer.mastering import master_track_vst3
from ai_song_remixer.rvc_engine import RvcEngine
from ai_song_remixer.vocal_qa import verify_vocal_transcript, format_qa_summary

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
WORK_DIR = os.path.join(OUT_DIR, "scratch", "haunted_cover")
INST_WAV = os.environ.get(
    "AI_REMIXER_INST_WAV",
    os.path.join(WORK_DIR, "haunted_cover_169bpm_inst.wav"),
)
LYRICS_FILE = os.environ.get(
    "AI_REMIXER_LYRICS_FILE",
    os.path.join(WORK_DIR, "lyrics.txt"),
)
SING_REF_WAV = os.environ.get(
    "AI_REMIXER_SING_REF_WAV",
    os.path.join(OUT_DIR, "scratch", "sing_ref_lab", "sing_ref.wav"),
)
SING_REF_TEXT = os.environ.get(
    "AI_REMIXER_SING_REF_TEXT",
    "Save me, I'm running out of air.",
)
os.makedirs(WORK_DIR, exist_ok=True)

SR = 44100
BPM = 169.0
BEAT = 60.0 / BPM           # 0.355030 s
BAR = BEAT * 4.0            # 1.420118 s
STEP = BEAT / 4.0           # 0.088757 s

# F# Minor / A Major scale MIDI notes in bright hyperpop soprano register
SCALE_MIDI = np.array([66, 68, 69, 71, 73, 74, 76, 78, 80, 81], dtype=np.float64)


def trim_silence(x: np.ndarray, thresh: float = 0.03, pad_ms: float = 30.0) -> np.ndarray:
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
    ratio = float(np.clip(target_dur / cur_dur, 0.30, 1.35))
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
    """100% Hard Auto-Tune via WORLD vocoder locked strictly to F# Minor / A Major."""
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
    print("=== Rendering HAUNTED v2 (Singing-Ref F5-TTS + Post-RVC Hyperpop FX) — 169 BPM F# Minor ===")

    if not os.path.exists(LYRICS_FILE):
        raise FileNotFoundError(f"Lyrics file not found: {LYRICS_FILE}")
    with open(LYRICS_FILE) as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    inst, sr = sf.read(INST_WAV, dtype="float32")
    assert sr == SR
    if inst.ndim == 1:
        inst = np.stack([inst, inst], axis=1)
    total_len = len(inst)

    # 1. Zero-Shot Singing-Reference F5-TTS (reuses cached lines automatically!)
    print(f"1/5 Synthesizing {len(lines)} lines via F5-TTS Singing Reference ({os.path.basename(SING_REF_WAV)})...")
    f5 = F5Engine(
        ref_dir=os.path.dirname(SING_REF_WAV),
        cache_dir=os.path.join(OUT_DIR, "scratch", "sing_ref_lab", "cache_v2"),
        sr_out=SR,
    )
    raw_bars = f5.generate_bars(
        lines,
        ref_wav=SING_REF_WAV,
        ref_text=SING_REF_TEXT,
        speed=1.12,
        nfe_step=16,
        seed_base=169,
    )

    # 2. Strict 2-bar 169 BPM Beat-Lock + 100% Hard Auto-Tune (F# Minor / A Major)
    print("2/5 Beat-locking to 169 BPM (2-bar slots) + 100% Hard Auto-Tune (F# Minor)...")
    centers = [73.0, 74.0, 76.0, 73.0, 76.0, 78.0, 76.0, 73.0]
    tuned_lines = []
    for idx, bar_aud in enumerate(raw_bars):
        clean = trim_silence(bar_aud)
        slot_dur = 2.0 * BAR * 0.90  # 2.55s strictly inside 2.84s slot -> zero overlap!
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

    # 3. Neural RVC v2 Voice Conversion (`woman_3.onnx`, 310 Hz bright soprano!)
    print("3/5 Running RVC v2 (`woman_3.onnx`) voice conversion...")
    rvc = RvcEngine()
    rvc_lines = []
    for idx, tuned in enumerate(tuned_lines):
        conv, stats = rvc.convert(
            tuned,
            model_name="woman_3.onnx",
            target_median_f0_hz=310.0,
            rms_mix_rate=0.35,
            consonant_blend=0.25,
            seed=100 + idx,
        )
        rms = float(np.sqrt(np.mean(conv ** 2) + 1e-12))
        conv = (conv * (0.20 / max(rms, 1e-5))).astype(np.float32)
        rvc_lines.append(conv)
        print(f"  Line {idx+1}/{len(lines)} RVC OK (len={len(conv)/SR:.2f}s)", flush=True)

    # 4. Post-RVC Hyperpop Vocal FX (`nightcore_pc` in Drop 1, `gecs_blown` in Final Drop 2!)
    print("4/5 Applying Post-RVC Hyperpop FX (`nightcore_pc` in Drop 1 -> `gecs_blown` in Final Drop 2)...")
    vox_bus = np.zeros((total_len, 2), dtype=np.float32)
    vox_env_src = np.zeros(total_len, dtype=np.float32)
    qa_cues = []

    for idx, (rvc_seg, text) in enumerate(zip(rvc_lines, lines)):
        # Drop 1 (Bars 8..24): Crystalline PC Music Nightcore (`nightcore_pc`)
        hp_d1 = process_hyperpop_vocal(rvc_seg, sr=SR, preset="nightcore_pc", bpm=BPM)
        t1 = (8 + idx * 2) * BAR
        i0 = int(round(t1 * SR))
        i1 = min(total_len, i0 + len(hp_d1))
        if i1 > i0:
            vox_bus[i0:i1] += hp_d1[: i1 - i0] * 1.00
            vox_env_src[i0:i1] += hp_d1[: i1 - i0].mean(axis=1)
            qa_cues.append((t1, i1 / SR, text))

        # Final Drop 2 (Bars 40..56): Blown-Out 100 gecs / Laura Les (`gecs_blown`)
        hp_d2 = process_hyperpop_vocal(rvc_seg, sr=SR, preset="gecs_blown", bpm=BPM)
        t2 = (40 + idx * 2) * BAR
        j0 = int(round(t2 * SR))
        j1 = min(total_len, j0 + len(hp_d2))
        if j1 > j0:
            vox_bus[j0:j1] += hp_d2[: j1 - j0] * 1.05
            vox_env_src[j0:j1] += hp_d2[: j1 - j0].mean(axis=1)

    # Calibrate vocals loud & front-and-center (-9.0 LUFS against -5.5 LUFS master!)
    meter = pyln.Meter(SR)
    cur_vlufs = float(meter.integrated_loudness(vox_bus.astype(np.float64)))
    vox_bus = (vox_bus * (10.0 ** ((-9.0 - cur_vlufs) / 20.0))).astype(np.float32)

    # Smooth RMS vocal-pocket ducking (-3.2 dB on instrumental while singing)
    venv = np.sqrt(uniform_filter1d(vox_env_src ** 2, size=int(0.12 * SR)) + 1e-12)
    venv = np.clip(venv / (np.percentile(venv[venv > 1e-3], 85) + 1e-6), 0.0, 1.0)
    duck_inst = (1.0 - 0.32 * venv)[:, np.newaxis].astype(np.float32)

    mix = inst * 0.78 * duck_inst + vox_bus * 1.06

    # 5. Master (-5.5 LUFS) + Export Full v2 Cover, Isolated v2 Vocals & Whisper QA!
    print("5/5 Mastering Haunted v2 (-5.5 LUFS) & running Whisper QA...")
    mastered, report = master_track_vst3(np.clip(mix, -1.6, 1.6), SR, target_lufs=-5.5, ceiling_db=-0.6)
    mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)

    cover_wav = os.path.join(WORK_DIR, "haunted_v2_hyperpop_cover_169bpm.wav")
    vox_wav = os.path.join(WORK_DIR, "haunted_v2_vocals_only.wav")
    sf.write(cover_wav, mastered, SR, subtype="PCM_16")
    sf.write(vox_wav, np.clip(vox_bus, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")

    out_mp3 = os.path.join(OUT_DIR, "haunted_v2_hyperpop_cover_169bpm.mp3")
    vox_mp3 = os.path.join(OUT_DIR, "haunted_v2_vocals_only.mp3")
    subprocess.run(["ffmpeg", "-y", "-i", cover_wav, "-b:a", "320k", out_mp3, "-loglevel", "error"], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", vox_wav, "-b:a", "192k", vox_mp3, "-loglevel", "error"], check=True)

    qa = verify_vocal_transcript(vox_wav, cues=qa_cues, model_size="base.en")
    with open(os.path.join(OUT_DIR, "haunted_v2_whisper_qa.json"), "w") as f:
        json.dump(qa, f, indent=2)
    print("\n" + format_qa_summary(qa))
    print(f"\nMaster: LUFS={report['after']['lufs']:.2f} | Crest={report['after']['crest_db']:.2f} dB")
    print(f"DONE in {time.time() - t0:.1f}s -> {out_mp3}")


if __name__ == "__main__":
    main()
