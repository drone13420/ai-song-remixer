"""
Multi-Source TTS Node Graph Lab (`render_tts_sources_lab.py`)
=============================================================
Benchmarks 4 initial TTS / vocal-source recipes inside our Blender-style `ChainGraph`
node viewer over the exact same 90 BPM swung MPC-60 boom-bap beat (-6.9 LUFS matched):
  A) Kokoro Baseline (`am_onyx`) -> VocalAligner -> Master
  B) Kokoro Style-Vector Blend (`0.55 * am_onyx + 0.45 * am_puck`) -> VocalAligner -> Master
  C) F5-TTS Zero-Shot Prosody Cloned (Direct, no RVC) -> VocalAligner -> Master
  D) F5-TTS Zero-Shot Prosody Cloned -> VocalAligner -> RvcEngine (woman_3 48 kHz) -> Master

Configure paths via environment variables (no hardcoded personal paths):
  - AI_REMIXER_OUT_DIR     (default: ./output)
  - AI_REMIXER_KOKORO_DIR  (default: ./models/kokoro)
  - AI_REMIXER_RVC_DIR     (default: ./models/rvc)
  - AI_REMIXER_F5_BARS_DIR (directory containing pre-rendered bar_0.wav..bar_7.wav from F5-TTS)
"""

import os
import subprocess
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from kokoro_onnx import Kokoro
from scipy.signal import resample_poly

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.graph import ChainGraph
from ai_song_remixer.mastering import master_track_vst3
from ai_song_remixer.rvc_engine import RvcEngine
from ai_song_remixer.vocal_align import VocalAligner, parse_beat_script

sys.path.insert(0, os.path.join(REPO_ROOT, "workflows", "vocal_fx"))
import render_vocal_align_demo as vad

sys.path.insert(0, os.path.join(REPO_ROOT, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
KOKORO_DIR = os.environ.get("AI_REMIXER_KOKORO_DIR", os.path.join(REPO_ROOT, "models", "kokoro"))
RVC_DIR = os.environ.get("AI_REMIXER_RVC_DIR", os.path.join(REPO_ROOT, "models", "rvc"))
F5_BARS_DIR = os.environ.get("AI_REMIXER_F5_BARS_DIR", os.path.join(OUT_DIR, "f5_bars"))
TAP_DIR = os.path.join(OUT_DIR, "tts_lab_taps")
os.makedirs(TAP_DIR, exist_ok=True)

SR = 44100
BPM = 90.0
BAR = (60.0 / BPM) * 4.0
N_BARS = 8
TOTAL_LEN = int(round(N_BARS * BAR * SR))


def save_mp3_tap(audio: np.ndarray, name: str, bitrate: str = "128k") -> str:
    wav_p = os.path.join(TAP_DIR, f"{name}.wav")
    mp3_p = os.path.join(TAP_DIR, f"{name}.mp3")
    sig = np.clip(np.nan_to_num(audio), -0.99, 0.99).astype(np.float32)
    sf.write(wav_p, sig, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", wav_p, "-b:a", bitrate, mp3_p, "-loglevel", "error"], check=True)
    return mp3_p


def trim_44k(wav: np.ndarray, sr_in: int) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    w44 = resample_poly(wav.astype(np.float64), SR, sr_in).astype(np.float32) if sr_in != SR else wav.astype(np.float32)
    nz = np.where(np.abs(w44) > 0.012)[0]
    if len(nz) > 200:
        w44 = w44[max(0, nz[0] - 250) : min(len(w44), nz[-1] + 550)]
    return w44


def align_bars_list(aligner: VocalAligner, raw_bars: list[np.ndarray], scripts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    raw_track = np.zeros(TOTAL_LEN, dtype=np.float32)
    aligned_track = np.zeros(TOTAL_LEN, dtype=np.float32)
    for bar, (w44, script) in enumerate(zip(raw_bars, scripts)):
        i0 = int(round(bar * BAR * SR))
        w_cap = mb.norm_rms(w44[: int(2.55 * SR)], -10.0)
        raw_track[i0 : min(TOTAL_LEN, i0 + len(w_cap))] += w_cap[: max(0, min(TOTAL_LEN, i0 + len(w_cap)) - i0)]

        ya, _ = aligner.align_audio_to_script(
            w44, beat_script=script, bpm=BPM, max_bar_steps=15.5,
            swing_pct=58.0, rap_cadence_inflection=True, snare_accent_db=2.0,
        )
        ya = mb.norm_rms(ya, -10.0)
        aligned_track[i0 : min(TOTAL_LEN, i0 + len(ya))] += ya[: max(0, min(TOTAL_LEN, i0 + len(ya)) - i0)]
    return raw_track, aligned_track


def main():
    t0 = time.time()
    print("=== Rendering Multi-Source TTS Node Graph Lab (Kokoro vs Blended vs F5-TTS vs F5+RVC) ===")
    kokoro = Kokoro(os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx"), os.path.join(KOKORO_DIR, "voices-v1.0.bin"))
    aligner = VocalAligner("base.en", sr=SR)
    rvc = RvcEngine(rvc_dir=RVC_DIR, sr=SR)
    bed = vad.build_8bar_boombap_bed()

    # Build blended Kokoro style embedding: 0.55 * am_onyx + 0.45 * am_puck
    v_onyx = kokoro.get_voice_style("am_onyx")
    v_puck = kokoro.get_voice_style("am_puck")
    v_blend = (0.55 * v_onyx + 0.45 * v_puck).astype(np.float32)

    bars_kokoro_base = []
    bars_kokoro_blend = []
    bars_f5 = []

    for i, script in enumerate(vad.BEAT_SCRIPT_BARS):
        plain, _ = parse_beat_script(script)
        w1, sr1 = kokoro.create(plain, voice="am_onyx", speed=1.06, lang="en-us")
        bars_kokoro_base.append(trim_44k(w1, sr1))

        w2, sr2 = kokoro.create(plain, voice=v_blend, speed=1.08, lang="en-us")
        bars_kokoro_blend.append(trim_44k(w2, sr2))

        f5_wav, f5_sr = sf.read(os.path.join(F5_BARS_DIR, f"bar_{i}.wav"), dtype="float32")
        bars_f5.append(trim_44k(f5_wav, f5_sr))

    # Align all 3 sources onto the exact same swung 90 BPM MPC-60 groove
    raw_k_base, al_k_base = align_bars_list(aligner, bars_kokoro_base, vad.BEAT_SCRIPT_BARS)
    raw_k_blend, al_k_blend = align_bars_list(aligner, bars_kokoro_blend, vad.BEAT_SCRIPT_BARS)
    raw_f5, al_f5 = align_bars_list(aligner, bars_f5, vad.BEAT_SCRIPT_BARS)

    # Convert F5-TTS aligned vocals through RvcEngine (woman_3 48 kHz)
    rvc_f5, rvc_meta = rvc.convert(
        al_f5, model_name="woman_3.onnx", target_median_f0_hz=205.0,
        rms_mix_rate=0.35, consonant_blend=0.22, seed=42,
    )
    print(f"  F5-TTS -> RvcEngine (woman_3 48 kHz): {rvc_meta}")

    # Save raw & aligned taps
    taps = {
        "raw_k_base":  save_mp3_tap(raw_k_base, "raw_k_base"),
        "raw_k_blend": save_mp3_tap(raw_k_blend, "raw_k_blend"),
        "raw_f5":      save_mp3_tap(raw_f5, "raw_f5"),
        "al_k_base":   save_mp3_tap(al_k_base, "al_k_base"),
        "al_k_blend":  save_mp3_tap(al_k_blend, "al_k_blend"),
        "al_f5":       save_mp3_tap(al_f5, "al_f5"),
        "rvc_f5":      save_mp3_tap(mb.norm_rms(rvc_f5, -10.5), "rvc_f5"),
        "beat_bed":    save_mp3_tap(mb.norm_rms(bed, -11.0), "beat_bed"),
    }

    v_chain = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=110.0),
        pb.PeakFilter(cutoff_frequency_hz=3100.0, gain_db=2.8, q=1.1),
        pb.Compressor(threshold_db=-17.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])

    fx_taps = {}
    master_taps = {}
    for rid, mono_sig in [
        ("k_base",  al_k_base),
        ("k_blend", al_k_blend),
        ("f5_dry",  al_f5),
        ("f5_rvc",  rvc_f5),
    ]:
        st = np.stack([mono_sig, mono_sig], axis=1)
        v_proc = mb.norm_rms(np.nan_to_num(v_chain(st.T, SR).T.astype(np.float32)), -9.2)
        fx_taps[rid] = save_mp3_tap(v_proc, f"fx_{rid}")
        mix = np.clip(bed + v_proc * 1.15, -1.5, 1.5).astype(np.float32)
        mastered, rep = master_track_vst3(mix, SR, target_lufs=-8.5, ceiling_db=-1.0)
        master_taps[rid] = save_mp3_tap(mastered, f"master_{rid}", bitrate="192k")
        print(f"  Mastered [{rid:8s}] -> {rep['after']['lufs']:.2f} LUFS")

    # Build Blender-style Multi-Source ChainGraph!
    g = ChainGraph(
        title="Initial TTS Source Lab — Kokoro vs. Style Blend vs. F5-TTS Prosody Clone",
        subtitle="Switch Recipes A–D mid-bar · Click 🎧 Probe on any Source, Aligner, RVC, or Master node",
    )

    # 3 Parallel Source Nodes
    g.add_node(
        "src_k_base", "source", "Kokoro Baseline", "kokoro-v1.0.onnx", x=20, y=15,
        params={"voice": "am_onyx", "speed": "1.06x"},
        outputs=[("audio", "Audio", "audio")],
        tap_audio_path=taps["raw_k_base"],
    )
    g.add_node(
        "src_k_blend", "source", "Kokoro Style Blend", "Embedding Mix", x=20, y=165,
        params={"mix": "55% onyx + 45% puck", "speed": "1.08x"},
        outputs=[("audio", "Audio", "audio")],
        tap_audio_path=taps["raw_k_blend"],
    )
    g.add_node(
        "src_f5", "source", "F5-TTS Prosody Clone", "F5TTS_v1_Base", x=20, y=315,
        params={"ref": "1955 Dramatic Radio", "nfe_step": "16"},
        outputs=[("audio", "Audio", "audio")],
        tap_audio_path=taps["raw_f5"],
    )

    # Downstream shared pipeline
    g.add_node(
        "aligner", "timing", "VocalAligner", "Whisper + RB R2", x=290, y=155,
        params={"engine": "R2 --crisp 6", "swing": "58% MPC-60"},
        inputs=[("audio", "Source In", "audio")],
        outputs=[("audio", "Aligned", "audio")],
        tap_audio_path=taps["al_f5"],
    )
    g.add_node(
        "rvc", "rvc", "RvcEngine v2", "RMVPE + CV-768", x=555, y=75,
        params={"model": "woman_3.onnx", "sr_rvc": "48 kHz", "cons_blend": "0.22"},
        inputs=[("audio", "Aligned", "audio")],
        outputs=[("audio", "RVC Vox", "audio")],
        tap_audio_path=taps["rvc_f5"],
    )
    g.add_node(
        "vox_fx", "fx", "Studio Vocal FX", "Pedalboard", x=820, y=155,
        params={"hpf": "110 Hz", "presence": "+2.8 dB @ 3.1k"},
        inputs=[("audio", "Vocal In", "audio")],
        outputs=[("audio", "Vox Bus", "audio")],
        tap_audio_path=fx_taps["f5_dry"],
    )
    g.add_node(
        "beat_bed", "instrument", "90 BPM Boom-Bap", "FluidSynth + DSP", x=555, y=285,
        params={"drums": "12-bit MPC-60", "chords": "Rhodes Fm7"},
        outputs=[("audio", "Beat Stereo", "audio")],
        tap_audio_path=taps["beat_bed"],
    )
    g.add_node(
        "master", "master", "6-Stage VST3 Master", "Zam + Multiband", x=1085, y=195,
        params={"lufs": "-6.9 LUFS", "ceiling": "-1.0 dBTP"},
        inputs=[("vox", "Vox Bus", "audio"), ("bed", "Beat Bus", "audio")],
        outputs=[("audio", "Final MP3", "audio")],
        tap_audio_path=master_taps["f5_dry"],
    )

    # Wires
    g.add_edge("src_k_base", "audio", "aligner", "audio", "audio")
    g.add_edge("src_k_blend", "audio", "aligner", "audio", "audio")
    g.add_edge("src_f5", "audio", "aligner", "audio", "audio")
    g.add_edge("aligner", "audio", "rvc", "audio", "f0")
    g.add_edge("aligner", "audio", "vox_fx", "audio", "timemap")
    g.add_edge("rvc", "audio", "vox_fx", "audio", "audio")
    g.add_edge("vox_fx", "audio", "master", "vox", "audio")
    g.add_edge("beat_bed", "audio", "master", "bed", "audio")

    # 4 Switchable Source Recipes
    g.add_recipe(
        "k_base", "A: Kokoro Base", "am_onyx · Neutral TTS", "Kokoro",
        active_nodes=["src_k_base", "aligner", "vox_fx", "beat_bed", "master"],
        overrides={"rvc": {"model": "BYPASSED"}},
        master_audio_path=master_taps["k_base"],
        node_tap_overrides={"aligner": taps["al_k_base"], "vox_fx": fx_taps["k_base"], "master": master_taps["k_base"]},
    )
    g.add_recipe(
        "k_blend", "B: Kokoro Blend", "55% onyx + 45% puck", "Blended",
        active_nodes=["src_k_blend", "aligner", "vox_fx", "beat_bed", "master"],
        overrides={"rvc": {"model": "BYPASSED"}},
        master_audio_path=master_taps["k_blend"],
        node_tap_overrides={"aligner": taps["al_k_blend"], "vox_fx": fx_taps["k_blend"], "master": master_taps["k_blend"]},
    )
    g.add_recipe(
        "f5_dry", "C: F5-TTS Direct", "Zero-Shot Dramatic Prosody", "F5-TTS",
        active_nodes=["src_f5", "aligner", "vox_fx", "beat_bed", "master"],
        overrides={"rvc": {"model": "BYPASSED"}},
        master_audio_path=master_taps["f5_dry"],
        node_tap_overrides={"aligner": taps["al_f5"], "vox_fx": fx_taps["f5_dry"], "master": master_taps["f5_dry"]},
    )
    g.add_recipe(
        "f5_rvc", "D: F5-TTS + RVC", "F5 Prosody -> woman_3 48kHz", "F5 + RVC",
        active_nodes=["src_f5", "aligner", "rvc", "vox_fx", "beat_bed", "master"],
        overrides={"rvc": {"model": "woman_3.onnx", "sr_rvc": "48 kHz"}},
        master_audio_path=master_taps["f5_rvc"],
        node_tap_overrides={"aligner": taps["al_f5"], "rvc": taps["rvc_f5"], "vox_fx": fx_taps["f5_rvc"], "master": master_taps["f5_rvc"]},
    )

    out_html = os.path.join(OUT_DIR, "tts_sources_node_viewer.html")
    g.render_html(out_html, default_recipe_idx=2)
    print(f"DONE in {time.time() - t0:.1f}s -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
