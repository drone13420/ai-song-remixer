"""
Toolchain Node Graph & Multi-Recipe Viewer Demo (`render_graph_viewer_demo.py`)
===============================================================================
Builds a complete Blender-style interactive node graph HTML viewer wired to real
intermediate audio taps at every stage of the pipeline:
  Kokoro TTS -> VocalAligner (@step) -> RvcEngine (RMVPE + woman_1/2/3) ->
  Studio Vocal FX + Beat Bed -> 6-Stage Linux VST3 Master

Configure paths via environment variables (no hardcoded personal paths):
  - AI_REMIXER_OUT_DIR    (default: ./output)
  - AI_REMIXER_KOKORO_DIR (default: ./models/kokoro)
  - AI_REMIXER_RVC_DIR    (default: ./models/rvc)
"""

import os
import subprocess
import sys
import tempfile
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
TAP_DIR = os.path.join(OUT_DIR, "taps")
os.makedirs(TAP_DIR, exist_ok=True)

SR = 44100
BPM = 90.0
BAR = (60.0 / BPM) * 4.0
N_BARS = 8
TOTAL_LEN = int(round(N_BARS * BAR * SR))


def save_mp3_tap(audio: np.ndarray, name: str, bitrate: str = "128k") -> str:
    """Save a compact MP3 tap for interactive node probing."""
    wav_p = os.path.join(TAP_DIR, f"{name}.wav")
    mp3_p = os.path.join(TAP_DIR, f"{name}.mp3")
    sig = np.clip(np.nan_to_num(audio), -0.99, 0.99).astype(np.float32)
    sf.write(wav_p, sig, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", wav_p, "-b:a", bitrate, mp3_p, "-loglevel", "error"], check=True)
    return mp3_p


def main():
    t0 = time.time()
    print("=== Rendering Blender-Style Toolchain Node Graph Viewer + Real Stage Taps ===")
    kokoro = Kokoro(os.path.join(KOKORO_DIR, "kokoro-v1.0.onnx"), os.path.join(KOKORO_DIR, "voices-v1.0.bin"))
    aligner = VocalAligner("base.en", sr=SR)
    rvc = RvcEngine(rvc_dir=RVC_DIR, sr=SR)
    bed = vad.build_8bar_boombap_bed()

    # 1. Record Raw Kokoro TTS (unaligned) & Post-VocalAligner taps
    raw_tts_track = np.zeros(TOTAL_LEN, dtype=np.float32)
    aligned_track = np.zeros(TOTAL_LEN, dtype=np.float32)

    for bar, script in enumerate(vad.BEAT_SCRIPT_BARS):
        plain, _ = parse_beat_script(script)
        wav, sr_k = kokoro.create(plain, voice="am_onyx", speed=1.06, lang="en-us")
        w44 = resample_poly(wav.astype(np.float64), SR, sr_k).astype(np.float32)
        nz = np.where(np.abs(w44) > 0.012)[0]
        if len(nz) > 200:
            w44 = w44[max(0, nz[0] - 250) : min(len(w44), nz[-1] + 550)]

        i0 = int(round(bar * BAR * SR))
        w_cap = mb.norm_rms(w44[: int(2.55 * SR)], -10.0)
        raw_tts_track[i0 : min(TOTAL_LEN, i0 + len(w_cap))] += w_cap[: max(0, min(TOTAL_LEN, i0 + len(w_cap)) - i0)]

        ya, _ = aligner.align_audio_to_script(
            w44, beat_script=script, bpm=BPM, max_bar_steps=15.5,
            swing_pct=58.0, rap_cadence_inflection=True, snare_accent_db=2.0,
        )
        ya = mb.norm_rms(ya, -10.0)
        aligned_track[i0 : min(TOTAL_LEN, i0 + len(ya))] += ya[: max(0, min(TOTAL_LEN, i0 + len(ya)) - i0)]

    tap_raw = save_mp3_tap(raw_tts_track, "tap_raw_kokoro")
    tap_aligned = save_mp3_tap(aligned_track, "tap_aligned")
    tap_bed = save_mp3_tap(mb.norm_rms(bed, -11.0), "tap_beat_bed")

    v_chain = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=110.0),
        pb.PeakFilter(cutoff_frequency_hz=3100.0, gain_db=2.8, q=1.1),
        pb.Compressor(threshold_db=-17.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])

    # 2. Render Solo Vocal FX taps + Mastered mixes for all 4 recipes
    recipe_defs = [
        ("dry_aligned", "Recipe A: Dry Aligned",   "Kokoro am_onyx -> VocalAligner (no RVC)", None,           "Dry -6.9 LUFS"),
        ("rvc_w1",      "Recipe B: RVC woman_1",   "RMVPE + woman_1 (40 kHz) + Consonants",   "woman_1.onnx", "40 kHz RVC"),
        ("rvc_w2",      "Recipe C: RVC woman_2",   "RMVPE + woman_2 (40 kHz) + Consonants",   "woman_2.onnx", "40 kHz RVC"),
        ("rvc_w3",      "Recipe D: RVC woman_3",   "RMVPE + woman_3 (48 kHz Studio Hi-Res)",  "woman_3.onnx", "48 kHz Hi-Res"),
    ]

    rvc_taps = {}
    fx_taps = {}
    master_taps = {}
    metas = {}

    for rid, _, _, model_file, _ in recipe_defs:
        if model_file is None:
            vox_mono = aligned_track.copy()
            metas[rid] = {"sr_rvc": "44.1 kHz", "f0_up_key_st": "0 st"}
        else:
            vox_mono, meta = rvc.convert(
                aligned_track, model_name=model_file, target_median_f0_hz=205.0,
                rms_mix_rate=0.35, consonant_blend=0.20, seed=42,
            )
            metas[rid] = meta
            rvc_taps[rid] = save_mp3_tap(mb.norm_rms(vox_mono, -10.5), f"tap_rvc_{rid}")

        vox_st = np.stack([vox_mono, vox_mono], axis=1)
        v_proc = mb.norm_rms(np.nan_to_num(v_chain(vox_st.T, SR).T.astype(np.float32)), -9.2)
        fx_taps[rid] = save_mp3_tap(v_proc, f"tap_fx_{rid}")

        mix = np.clip(bed + v_proc * 1.15, -1.5, 1.5).astype(np.float32)
        mastered, rep = master_track_vst3(mix, SR, target_lufs=-8.5, ceiling_db=-1.0)
        master_taps[rid] = save_mp3_tap(mastered, f"tap_master_{rid}", bitrate="192k")
        metas[rid]["lufs"] = f"{rep['after']['lufs']:.1f} LUFS"
        print(f"  Built recipe [{rid}] -> {metas[rid]['lufs']}")

    # 3. Assemble Blender-Style ChainGraph
    g = ChainGraph(
        title="AI Song Remixer — Audio Toolchain & Multi-Recipe Node Viewer",
        subtitle="Click any Recipe tab to switch chains & highlight diffs · Click 🎧 Probe on any node to audition intermediate audio mid-bar",
    )

    g.add_node(
        "kokoro", "source", "Kokoro TTS Guide", "kokoro-v1.0.onnx", x=20, y=30,
        params={"voice": "am_onyx", "speed": "1.06x", "bars": "8 @ 90 BPM"},
        outputs=[("audio", "Raw Audio", "audio")],
        tap_audio_path=tap_raw,
    )
    g.add_node(
        "aligner", "timing", "VocalAligner", "Whisper + RB R2", x=275, y=30,
        params={"engine": "R2 --crisp 6", "swing": "58% MPC-60", "cadence": "+1.2 st @4/@12"},
        inputs=[("audio", "Raw Audio", "audio")],
        outputs=[("audio", "Aligned Audio", "audio"), ("tmap", "Timemap", "timemap")],
        tap_audio_path=tap_aligned,
    )
    g.add_node(
        "rmvpe", "timing", "RMVPE Neural F0", "rmvpe.onnx", x=275, y=220,
        params={"rate": "100 Hz", "despike": "medfilt(3)", "target_f0": "205 Hz"},
        inputs=[("audio", "Guide", "audio")],
        outputs=[("f0", "Pitch F0", "f0")],
    )
    g.add_node(
        "rvc", "rvc", "RvcEngine v2", "ContentVec-768", x=535, y=30,
        params={"model": "woman_3.onnx", "sr_rvc": "48 kHz", "rms_mix": "0.35", "cons_blend": "0.20"},
        inputs=[("audio", "Guide", "audio"), ("f0", "Pitch F0", "f0")],
        outputs=[("audio", "RVC Audio", "audio")],
        tap_audio_path=rvc_taps["rvc_w3"],
    )
    g.add_node(
        "vox_fx", "fx", "Studio Vocal FX", "Pedalboard", x=795, y=30,
        params={"hpf": "110 Hz", "presence": "+2.8 dB @ 3.1k", "comp": "4:1 @ -17 dB"},
        inputs=[("audio", "Vocal In", "audio")],
        outputs=[("audio", "Processed Vox", "audio")],
        tap_audio_path=fx_taps["rvc_w3"],
    )
    g.add_node(
        "beat_bed", "instrument", "90 BPM Boom-Bap", "FluidSynth + DSP", x=535, y=235,
        params={"drums": "12-bit MPC-60", "chords": "Rhodes Fm7", "bass": "Upright Bass"},
        outputs=[("audio", "Beat Stereo", "audio")],
        tap_audio_path=tap_bed,
    )
    g.add_node(
        "mixer", "mix", "Vocal + Beat Bus", "Mix + Pocket", x=1055, y=115,
        params={"vox_gain": "+1.2 dB", "bed_gain": "0.0 dB"},
        inputs=[("vox", "Vocal Bus", "audio"), ("bed", "Beat Bus", "audio")],
        outputs=[("audio", "Pre-Master", "audio")],
    )
    g.add_node(
        "master", "master", "6-Stage VST3 Master", "Zam + Multiband", x=1315, y=115,
        params={"m/s": "Mono <125 Hz", "sat": "ZamAutoSat 20%", "lufs": "-6.9 LUFS"},
        inputs=[("audio", "Stereo Mix", "audio")],
        outputs=[("audio", "320k MP3", "audio")],
        tap_audio_path=master_taps["rvc_w3"],
    )

    # Signal Routing Wires
    g.add_edge("kokoro", "audio", "aligner", "audio", "audio")
    g.add_edge("aligner", "audio", "rvc", "audio", "audio")
    g.add_edge("aligner", "audio", "rmvpe", "audio", "audio")
    g.add_edge("rmvpe", "f0", "rvc", "f0", "f0")
    g.add_edge("aligner", "audio", "vox_fx", "audio", "timemap")  # bypass wire when RVC is off
    g.add_edge("rvc", "audio", "vox_fx", "audio", "audio")
    g.add_edge("vox_fx", "audio", "mixer", "vox", "audio")
    g.add_edge("beat_bed", "audio", "mixer", "bed", "audio")
    g.add_edge("mixer", "audio", "master", "audio", "audio")

    # Add 4 Switchable Recipes with parameter diffs & per-node tap overrides!
    g.add_recipe(
        "dry_aligned", "A: Dry Aligned", "Kokoro am_onyx · No RVC", "Dry Guide",
        active_nodes=["kokoro", "aligner", "vox_fx", "beat_bed", "mixer", "master"],
        overrides={"rvc": {"model": "BYPASSED", "sr_rvc": "—"}},
        master_audio_path=master_taps["dry_aligned"],
        node_tap_overrides={"vox_fx": fx_taps["dry_aligned"], "master": master_taps["dry_aligned"]},
    )
    g.add_recipe(
        "rvc_w1", "B: RVC woman_1", "RMVPE + 40 kHz · +14 st", "40 kHz",
        active_nodes=["kokoro", "aligner", "rmvpe", "rvc", "vox_fx", "beat_bed", "mixer", "master"],
        overrides={"rvc": {"model": "woman_1.onnx", "sr_rvc": "40 kHz"}},
        master_audio_path=master_taps["rvc_w1"],
        node_tap_overrides={"rvc": rvc_taps["rvc_w1"], "vox_fx": fx_taps["rvc_w1"], "master": master_taps["rvc_w1"]},
    )
    g.add_recipe(
        "rvc_w2", "C: RVC woman_2", "RMVPE + 40 kHz · +14 st", "40 kHz",
        active_nodes=["kokoro", "aligner", "rmvpe", "rvc", "vox_fx", "beat_bed", "mixer", "master"],
        overrides={"rvc": {"model": "woman_2.onnx", "sr_rvc": "40 kHz"}},
        master_audio_path=master_taps["rvc_w2"],
        node_tap_overrides={"rvc": rvc_taps["rvc_w2"], "vox_fx": fx_taps["rvc_w2"], "master": master_taps["rvc_w2"]},
    )
    g.add_recipe(
        "rvc_w3", "D: RVC woman_3", "RMVPE + 48 kHz Hi-Res", "48 kHz",
        active_nodes=["kokoro", "aligner", "rmvpe", "rvc", "vox_fx", "beat_bed", "mixer", "master"],
        overrides={"rvc": {"model": "woman_3.onnx", "sr_rvc": "48 kHz"}},
        master_audio_path=master_taps["rvc_w3"],
        node_tap_overrides={"rvc": rvc_taps["rvc_w3"], "vox_fx": fx_taps["rvc_w3"], "master": master_taps["rvc_w3"]},
    )

    out_html = os.path.join(OUT_DIR, "toolchain_node_viewer.html")
    out_json = os.path.join(OUT_DIR, "toolchain_graph.json")
    g.save_json(out_json)
    g.render_html(out_html, default_recipe_idx=3)
    print(f"DONE in {time.time() - t0:.1f}s -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
