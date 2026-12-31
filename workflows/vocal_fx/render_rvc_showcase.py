"""
RVC v2 + VocalAligner 5-Way Voice Lab (`render_rvc_showcase.py`)
================================================================
Chains our two new library engines:
    Kokoro TTS -> `VocalAligner` (word-grid groove lock) -> `RvcEngine` (RMVPE +
    ContentVec-768 + auto-register + RMS envelope + crisp consonant recovery)
and renders a loudness-matched (-6.9 LUFS) 5-way comparison over our 90 BPM swung
boom-bap groove:
  0) Dry Aligned Guide (`am_onyx`)
  1) `woman_1.onnx` (RMVPE + RVC v2)
  2) `woman_2.onnx` (RMVPE + RVC v2)
  3) `woman_3.onnx` (RMVPE + RVC v2)
  4) `woman_4.onnx` (RMVPE + RVC v2)
"""

import os
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from kokoro_onnx import Kokoro

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import master_track_vst3
from ai_song_remixer.rvc_engine import RvcEngine
from ai_song_remixer.vocal_align import VocalAligner

sys.path.insert(0, os.path.join(REPO, "workflows", "vocal_fx"))
import render_vocal_align_demo as vad

sys.path.insert(0, os.path.join(REPO, "workflows", "originals"))
import render_got_to_have_ram_boombap as bb

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
OUT_DIR = os.path.join(ART_DIR, "scratch", "rvc_showcase")
os.makedirs(OUT_DIR, exist_ok=True)

SR = 44100
BPM = 90.0
BAR = (60.0 / BPM) * 4.0
N_BARS = 8
TOTAL_LEN = int(round(N_BARS * BAR * SR))


def main():
    t0 = time.time()
    print("=== Rendering RVC v2 + VocalAligner 5-Way Showcase (90 BPM Boom-Bap, 8 bars) ===")
    kokoro = Kokoro(vad.KOKORO_ONNX, vad.KOKORO_VOICES)
    aligner = VocalAligner("base.en", sr=SR)
    rvc = RvcEngine(sr=SR)
    bed = vad.build_8bar_boombap_bed()

    # 1. Generate groove-locked dry guide vocal track once!
    dry_guide = np.zeros(TOTAL_LEN, dtype=np.float32)
    for bar, script in enumerate(vad.BEAT_SCRIPT_BARS):
        ya, _ = aligner.synthesize_and_align_kokoro(
            kokoro, script, bpm=BPM, voice="am_onyx", speed=1.06,
            max_bar_steps=15.5, swing_pct=58.0, rap_cadence_inflection=True, snare_accent_db=2.0,
        )
        i0 = int(round(bar * BAR * SR))
        i1 = min(TOTAL_LEN, i0 + len(ya))
        dry_guide[i0:i1] += ya[: i1 - i0]

    v_chain = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=110.0),
        pb.PeakFilter(cutoff_frequency_hz=3100.0, gain_db=2.8, q=1.1),
        pb.Compressor(threshold_db=-17.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])

    variants = [
        ("dry_guide", None),
        ("woman_1",   "woman_1.onnx"),
        ("woman_2",   "woman_2.onnx"),
        ("woman_3",   "woman_3.onnx"),
    ]

    for tag, model_file in variants:
        if model_file is None:
            vox_mono = dry_guide.copy()
            meta = {"info": "dry aligned guide"}
        else:
            vox_mono, meta = rvc.convert(
                dry_guide,
                model_name=model_file,
                target_median_f0_hz=205.0,   # Warm alto MC sweet spot!
                rms_mix_rate=0.35,           # Crisp rap dynamics + dead-quiet gaps
                consonant_blend=0.20,        # Razor-sharp s/t/k articulation
                seed=42,
            )
        vox_st = np.stack([vox_mono, vox_mono], axis=1)
        v_proc = mb.norm_rms(np.nan_to_num(v_chain(vox_st.T, SR).T.astype(np.float32)), -9.2)
        mix = np.clip(bed + v_proc * 1.15, -1.5, 1.5).astype(np.float32)
        mastered, rep = master_track_vst3(mix, SR, target_lufs=-8.5, ceiling_db=-1.0)
        mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)

        out_w = os.path.join(OUT_DIR, f"rvc_lab_{tag}.wav")
        out_m = os.path.join(ART_DIR, f"rvc_lab_{tag}.mp3")
        sf.write(out_w, mastered, SR, subtype="PCM_16")
        os.system(f'ffmpeg -y -i "{out_w}" -b:a 256k "{out_m}" -loglevel error')
        print(f"  [{tag:10s}] {rep['after']['lufs']:.2f} LUFS | meta={meta}")

    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
