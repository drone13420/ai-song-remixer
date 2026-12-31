"""
"PANELKA (BLOK 7) v3 — THESE ARE THE FACTS" — 142 BPM, A Minor (Soviet Post-Punk + Found English Speech)
========================================================================================================
Integrates public-domain 1960 Cold War Civil Defense English spoken-word narration
(Demucs-isolated from Internet Archive `StaySafe1960`) into our Demucs-calibrated
Soviet Post-Punk instrumental stems (`PANELKA v2`).

Vocal integration follows our measured Demucs `htdemucs_6s` Soviet Post-Punk vocal targets:
  - Active vocal level: ~-5.0 LUFS below master (~15-20% energy share)
  - Spectral pocket: Mid (300-800 Hz) + Up-Mid (800-2k Hz) vintage broadcast color
  - Stereo image: Widest element in the mix via dark concrete hall reverb (Mid S/M ~ -9.2 dB)
  - Smooth 120ms/250ms RMS vocal-pocket ducking (-2.2 dB on guitar/synths while speaking)
  - Zero clipped syllables: word-level timestamps + 25ms cosine fades + optional -1.0 st Rubberband R3 gravitas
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
from scipy.signal import butter, sosfiltfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import _run_vst3, process_hall_fx_vst3
from ai_song_remixer.stem_dissector import dissect_stems, compare_stem_dissections
from ai_song_remixer.vocal_qa import verify_vocal_transcript, format_qa_summary

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
STEM_DIR = os.path.join(OUT_DIR, "scratch", "postpunk_v2_stems")
VOX_SRC = os.environ.get(
    "AI_REMIXER_VOX_WAV",
    os.path.join(OUT_DIR, "scratch", "postpunk_vox", "staysafe_vox_denoised.wav"),
)
V3_STEM_DIR = os.path.join(OUT_DIR, "scratch", "postpunk_v3_stems")
os.makedirs(V3_STEM_DIR, exist_ok=True)

SR = 44100
BPM = 142.0
BEAT = 60.0 / BPM           # 0.422535 s
BAR = BEAT * 4.0            # 1.690141 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR
TOTAL_LEN = int(round(TOTAL_DUR * SR))


def to_stereo(x: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(x.astype(np.float32))
    return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]


def to_mono_stereo(x: np.ndarray) -> np.ndarray:
    st = to_stereo(x)
    m = 0.5 * (st[:, 0] + st[:, 1])
    return np.stack([m, m], axis=1).astype(np.float32)


def set_stereo_width_db(x: np.ndarray, target_side_vs_mid_db: float) -> np.ndarray:
    st = to_stereo(x)
    M = 0.5 * (st[:, 0] + st[:, 1])
    S = 0.5 * (st[:, 0] - st[:, 1])
    rms_m = float(np.sqrt(np.mean(M ** 2) + 1e-12))
    rms_s = float(np.sqrt(np.mean(S ** 2) + 1e-12))
    if rms_s < 1e-7:
        return st
    cur_ratio = rms_s / (rms_m + 1e-12)
    tgt_ratio = 10.0 ** (target_side_vs_mid_db / 20.0)
    scale = min(2.2, tgt_ratio / (cur_ratio + 1e-12))
    S_new = S * scale
    return np.stack([M + S_new, M - S_new], axis=1).astype(np.float32)


def pitch_shift_r3(mono: np.ndarray, semitones: float) -> np.ndarray:
    if abs(semitones) < 1e-3:
        return mono.astype(np.float32)
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.wav")
        out = os.path.join(td, "out.wav")
        sf.write(inp, mono.astype(np.float32), SR, subtype="PCM_16")
        subprocess.run(
            ["rubberband", "-3", "--formant", "-p", f"{semitones:.2f}", inp, out],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        y, _ = sf.read(out, dtype="float32")
        return y.mean(axis=1) if y.ndim > 1 else y


def slice_phrase(vox_mono: np.ndarray, t0: float, t1: float, semitones: float = -1.0, fade_ms: float = 25.0) -> np.ndarray:
    i0 = max(0, int(round(t0 * SR)))
    i1 = min(len(vox_mono), int(round(t1 * SR)))
    seg = vox_mono[i0:i1].copy()
    if len(seg) < 100:
        return np.zeros(0, dtype=np.float32)
    seg = pitch_shift_r3(seg, semitones)
    # Normalize each phrase's active RMS so soft/loud archival sentences sit evenly!
    rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
    seg = seg * (0.16 / max(rms, 1e-5))
    # Smooth cosine edge fades (zero clicks or harsh cuts!)
    nf = min(int(round(fade_ms * 0.001 * SR)), len(seg) // 4)
    if nf > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, nf, dtype=np.float32)))
        seg[:nf] *= ramp
        seg[-nf:] *= ramp[::-1]
    return seg.astype(np.float32)


def main():
    t0 = time.time()
    print("=== Rendering PANELKA (BLOK 7) v3 — THESE ARE THE FACTS (142 BPM Soviet Post-Punk + Cold War Vocals) ===")

    # 1. Load pre-calibrated PANELKA v2 stems
    stems = {}
    for s in ["drums", "bass", "guitar", "other"]:
        wav, sr = sf.read(os.path.join(STEM_DIR, f"{s}.wav"), dtype="float32")
        assert sr == SR
        stems[s] = to_stereo(wav)[:TOTAL_LEN]
        if len(stems[s]) < TOTAL_LEN:
            pad = np.zeros((TOTAL_LEN - len(stems[s]), 2), dtype=np.float32)
            stems[s] = np.vstack([stems[s], pad])

    vox_src, vsr = sf.read(VOX_SRC, dtype="float32")
    assert vsr == SR
    vox_mono = vox_src.mean(axis=1) if vox_src.ndim > 1 else vox_src

    # 2. Beat-locked Cold War English vocal arrangement (bar_pos, src_start, src_end, pitch_st, gain, expected_text)
    #    Every start/end uses exact word-level faster-whisper timestamps + generous 350-450ms consonant tails!
    cues = [
        # Intro (Bars 0-8)
        (1.5,   0.10,   5.05, -1.0, 0.95, "in minutes by enemy missiles in hours by enemy aircraft"),
        (5.75, 161.24, 163.40, -1.0, 1.05, "These are the facts"),
        # Verse 1 (Bars 8-24)
        (8.5,  54.14,  59.56, -1.0, 1.00, "To avoid surprise disaster some of our aircraft must always be in the sky"),
        (12.5, 59.42,  63.20, -1.0, 1.00, "or on the alert carrying nuclear weapons"),
        (16.0, 65.92,  68.55, -1.0, 1.00, "These weapons are always unarmed"),
        (19.5, 100.74, 104.20, -1.0, 1.00, "But we want to know the facts about one question"),
        # Chorus 1 (Bars 24-40)
        (24.25, 108.04, 114.70, -1.0, 1.08, "Do we live in danger of nuclear explosion and radioactive fallout if one of these airplanes should crash"),
        (29.5,  151.24, 155.20, -1.0, 1.06, "But airplanes just like it have crashed and burned"),
        (33.5,  155.88, 160.65, -1.0, 1.08, "There was no nuclear explosion no radioactive fallout"),
        (37.5,  161.24, 163.40, -1.0, 1.12, "These are the facts"),
        # Bridge (Bars 40-48) — bleak concrete spaciousness
        (41.0,   7.78,  15.35, -1.2, 1.02, "our cities our farms our factories"),
        # Final Chorus (Bars 48-60)
        (48.25, 173.15, 176.35, -1.0, 1.10, "But nuclear weapons have been dropped inadvertently"),
        (51.75, 176.92, 181.40, -1.0, 1.10, "There was no nuclear explosion no radioactive fallout"),
        (55.5,  181.74, 183.40, -1.0, 1.15, "These are the facts"),
        (57.5,  161.24, 163.40, -1.5, 0.94, "These are the facts"),
        # Outro (Bars 60-64)
        (60.5,  65.92,  68.55, -1.5, 0.85, "These weapons are always unarmed"),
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

    # 3. Soviet Post-Punk Broadcast Vocal FX Chain (DeepFilterNet3-clean + NoiseGate -> Mid/Up-Mid -> Wide Dark Hall!)
    vox_eq = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=185.0),
        pb.NoiseGate(threshold_db=-46.0, ratio=6.0, attack_ms=3.0, release_ms=180.0),
        pb.PeakFilter(cutoff_frequency_hz=620.0, gain_db=2.6, q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=2100.0, gain_db=3.2, q=1.0),
        pb.Compressor(threshold_db=-16.0, ratio=3.0, attack_ms=8.0, release_ms=95.0),
        pb.Distortion(drive_db=2.2),
        pb.LowpassFilter(cutoff_frequency_hz=6400.0),
    ])(vox_dry[np.newaxis, :], SR)[0].astype(np.float32)

    vox_st = to_mono_stereo(vox_eq)
    vox_del = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_st,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.30, "dry_wet": 0.18},
    )
    vox_wet = process_hall_fx_vst3(vox_del, SR, wet_pct=42.0)
    # Match Sudno/Tancevat wide dark-reverb vocal stereo width (Mid S/M = -9.2 dB)!
    vox_bus = set_stereo_width_db(vox_wet, -9.2)

    # Calibrate vocal stem to sit at -5.0 LUFS below the -5.8 LUFS master (i.e. ~-10.8 LUFS integrated!)
    meter = pyln.Meter(SR)
    cur_vlufs = float(meter.integrated_loudness(vox_bus.astype(np.float64)))
    vox_bus = (vox_bus * (10.0 ** ((-10.8 - cur_vlufs) / 20.0))).astype(np.float32)

    # 4. Smooth RMS Vocal-Pocket Ducking (-2.2 dB on guitar & synth while narrator speaks)
    vox_env = np.sqrt(uniform_filter1d(vox_dry ** 2, size=int(0.18 * SR)) + 1e-12)
    vox_env = np.clip(vox_env / (np.percentile(vox_env[vox_env > 1e-3], 85) + 1e-6), 0.0, 1.0)
    duck_gtr = (1.0 - 0.24 * vox_env)[:, np.newaxis].astype(np.float32)   # ~-2.4 dB while speaking
    duck_oth = (1.0 - 0.30 * vox_env)[:, np.newaxis].astype(np.float32)   # ~-3.1 dB while speaking

    # Combine stems (v2 stems already include the fade & pre-master balance; scale gently for headroom)
    d_mix = stems["drums"] * 0.86
    b_mix = stems["bass"] * 0.86
    g_mix = stems["guitar"] * 0.86 * duck_gtr
    o_mix = stems["other"] * 0.82 * duck_oth
    v_mix = vox_bus * 0.96

    f_end = int(3.5 * SR)
    fade = np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    v_mix[-f_end:] *= fade

    mix = d_mix + b_mix + g_mix + o_mix + v_mix

    # 5. Authentic Soviet Post-Punk Analog Master (-5.8 LUFS, mono <150 Hz)
    mix_sat = _run_vst3("/usr/lib/vst3/ZamAutoSat.vst3", mix, SR, {})
    lp150 = butter(3, 150.0, btype="low", fs=SR, output="sos")
    lo_band = sosfiltfilt(lp150, mix_sat, axis=0).astype(np.float32)
    mix_tight = to_mono_stereo(lo_band) + (mix_sat - lo_band)

    cur_lufs = float(meter.integrated_loudness(mix_tight.astype(np.float64)))
    drive = 10.0 ** ((-5.4 - cur_lufs) / 20.0)
    driven = np.tanh((mix_tight * drive) * 0.90) / np.tanh(0.90)
    limited = pb.Pedalboard([
        pb.Limiter(threshold_db=-0.8, release_ms=75.0),
    ])(driven.astype(np.float32).T, SR).T.astype(np.float32)
    fin_lufs = float(meter.integrated_loudness(limited.astype(np.float64)))
    mastered = np.clip(limited * (10.0 ** ((-5.8 - fin_lufs) / 20.0)), -0.98, 0.98).astype(np.float32)

    # Save 5 mix-level stems + master MP3 & WAV
    makeup = 10.0 ** ((-5.8 - cur_lufs) / 20.0)
    stem_files = {}
    for sname, sarr in [("drums", d_mix), ("bass", b_mix), ("guitar", g_mix), ("other", o_mix), ("vocals", v_mix)]:
        sp = os.path.join(V3_STEM_DIR, f"{sname}.wav")
        sf.write(sp, np.clip(sarr * makeup, -0.99, 0.99).astype(np.float32), SR, subtype="PCM_16")
        stem_files[sname] = sp

    master_wav = os.path.join(V3_STEM_DIR, "panelka_v3_coldwar_master.wav")
    out_mp3 = os.path.join(OUT_DIR, "panelka_v3_coldwar_vox_142bpm.mp3")
    sf.write(master_wav, mastered, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", master_wav, "-b:a", "320k", out_mp3, "-loglevel", "error"], check=True)

    # Also save solo vocal preview MP3 for quick inspection
    vox_mp3 = os.path.join(OUT_DIR, "panelka_v3_vocals_only.mp3")
    subprocess.run(["ffmpeg", "-y", "-i", stem_files["vocals"], "-b:a", "192k", vox_mp3, "-loglevel", "error"], check=True)

    # 6. Dissect all 5 stems and compare directly against Sudno!
    v3_report = dissect_stems(master_wav, stem_files)
    with open(os.path.join(OUT_DIR, "panelka_v3_stem_report.json"), "w") as f:
        json.dump(v3_report, f, indent=2)

    m = v3_report["mix"]["loudness"]
    ms = v3_report["mix"]["stereo"]
    print(f"\n=== PANELKA v3 MASTER: {m['lufs_int']:.2f} LUFS | Crest {m['crest_db']:.2f} dB | LRA {m['lra_lu']:.2f} LU ===")
    print(
        f"    Stereo S/M -> Low: {ms['low_lt150']['side_vs_mid_db']:+.1f} dB (corr {ms['low_lt150']['correlation']:.2f}) | "
        f"Mid: {ms['mid_150_2k']['side_vs_mid_db']:+.1f} dB (corr {ms['mid_150_2k']['correlation']:.2f}) | "
        f"Hi: {ms['high_gt2k']['side_vs_mid_db']:+.1f} dB (corr {ms['high_gt2k']['correlation']:.2f})"
    )
    print(f"\n{'Stem':8s} | {'LUFS':7s} | {'RelLUFS':7s} | {'Crest':5s} | {'MidS/M':6s} | {'HiS/M':6s} | {'Top2 Bands'}")
    print("-" * 82)
    for sname, sp in v3_report["stems"].items():
        ld = sp["loudness"]
        top2 = sorted(sp["spectral_pct"].items(), key=lambda x: -x[1])[:2]
        top2_str = ", ".join(f"{k.split('_')[0]}:{v:.0f}%" for k, v in top2)
        print(
            f"{sname:8s} | {ld['lufs_int']:7.2f} | {sp['rel_lufs_vs_mix']:+7.2f} | "
            f"{ld['crest_db']:5.1f} | {sp['stereo']['mid_150_2k']['side_vs_mid_db']:+6.1f} | "
            f"{sp['stereo']['high_gt2k']['side_vs_mid_db']:+6.1f} | {top2_str}"
        )

    ref_json = os.path.join(OUT_DIR, "postpunk_stem_dissection.json")
    if os.path.exists(ref_json):
        with open(ref_json) as f:
            refs = json.load(f)
        print("\n=== VOCALS DELTA vs SUDNO / TANCEVAT ===")
        print("  vs Sudno:   ", compare_stem_dissections(refs["sudno_45s"], v3_report).get("vocals"))
        print("  vs Tancevat:", compare_stem_dissections(refs["tancevat_45s"], v3_report).get("vocals"))

    # 7. Whisper Vocal Intelligibility & Word-Verification QA
    qa_report = verify_vocal_transcript(stem_files["vocals"], cues=qa_cues, model_size="base.en")
    with open(os.path.join(OUT_DIR, "panelka_v3_whisper_qa.json"), "w") as f:
        json.dump(qa_report, f, indent=2)
    print("\n" + format_qa_summary(qa_report))

    print(f"\nDONE in {time.time() - t0:.1f}s -> {out_mp3}")


if __name__ == "__main__":
    main()
