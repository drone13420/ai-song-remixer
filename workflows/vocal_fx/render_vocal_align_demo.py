"""
Phoneme/Word-Timed Vocal Alignment A/B Demo (`render_vocal_align_demo.py`)
==========================================================================
Demonstrates `ai_song_remixer.vocal_align.VocalAligner` over a 90 BPM swung MPC-60
boom-bap beat (8 bars = 21.33s each) so you can hear the exact difference:
  A) BEFORE: Naive uniform bar stretching (words drift off the snare/kick pocket)
  B) AFTER:  `VocalAligner` word/syllable-grid warping (`@0 / @4 / @8 / @12` locked to
             the 58%-swung 16th-note groove + `--pitchmap` MC cadence inflection + snare accent)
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
from scipy.signal import butter, resample_poly, sosfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.mastering import master_track_vst3
from ai_song_remixer.vocal_align import VocalAligner, parse_beat_script, step_to_sec

sys.path.insert(0, os.path.join(REPO, "workflows", "originals"))
import render_got_to_have_ram_boombap as bb

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
OUT_DIR = os.path.join(ART_DIR, "scratch", "vocal_align_demo")
os.makedirs(OUT_DIR, exist_ok=True)

KOKORO_ONNX = os.path.join(ART_DIR, "scratch", "kokoro-test", "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(ART_DIR, "scratch", "kokoro-test", "voices-v1.0.bin")

SR = 44100
BPM = 90.0
BEAT = 60.0 / BPM
BAR = BEAT * 4.0
N_BARS = 8
TOTAL_DUR = N_BARS * BAR   # 21.33 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

# 8-bar boom-bap verse annotated with exact @step beat-grid anchors!
# Notice @4 (Beat 2 snare!) and @12 (Beat 4 snare / end-rhyme!)
BEAT_SCRIPT_BARS = [
    "@0 Step @2 out the @4 crib, @7 with my @8 cash @10 folded @12:+1.2 neat!",
    "@0 Down @2 to the @4 shop, @7 on the @8 Mass @10 Ave @12:+1.2 street!",
    "@0 Got a @2 brand new @4 board, @7 and the @8 chip @10 in the @12:+1.2 bag!",
    "@0 Just @2 need two @4 sticks, @7 so the @8 rig @10 don't @12:+1.5 lag!",
    "@0 Clerk @2 shook his @4 head, @7 said @8 bro you're @10 out of @12:+1.2 luck!",
    "@0 Thirty @2 two @4 gigs, @7 cost @8 three @10 hundred @12:+1.5 bucks!",
    "@0 Fabs @2 shifted @4 over, @7 to the @8 high @10 bandwidth @12:+1.2 stack!",
    "@0 Left the @2 everyday @4 builder, @7 with his @8 back @10 on the @12:+1.5 mat!",
]


def build_8bar_boombap_bed() -> np.ndarray:
    """Render clean 8-bar 90 BPM swung MPC-60 boom-bap beat (drums + Rhodes + upright bass)."""
    drums = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick = bb.synth_boombap_kick()
    snare = bb.synth_boombap_snare(ghost=False)
    ghost = bb.synth_boombap_snare(dur=0.14, ghost=True)
    hat_c = bb.synth_dusty_hat(0.065, False)
    hat_o = bb.synth_dusty_hat(0.20, True)

    for bar in range(N_BARS):
        k_steps = [0, 7, 10] if (bar % 2 == 0) else [0, 3, 7, 10, 14]
        for ks in k_steps:
            bb.add_stereo(drums, kick, bar * BAR + step_to_sec(ks, BPM, 58.0), gain=1.08)
        bb.add_stereo(drums, snare, bar * BAR + step_to_sec(4, BPM, 58.0), gain=1.10)
        bb.add_stereo(drums, snare, bar * BAR + step_to_sec(12, BPM, 58.0), gain=1.12)
        if bar % 2 == 1:
            bb.add_stereo(drums, ghost, bar * BAR + step_to_sec(9, BPM, 58.0), gain=0.40)
        for st in range(16):
            th = bar * BAR + step_to_sec(st, BPM, 58.0)
            if st % 2 == 0:
                bb.add_stereo(drums, hat_o if (st == 6 and bar % 2 == 0) else hat_c, th, gain=0.38 if st % 4 == 0 else 0.25, pan=0.18)

    chords = [[53, 56, 60, 63], [58, 61, 65, 68], [51, 55, 58, 61], [56, 60, 63, 67]]
    bass_seq = [
        [(0, 41, 3.5), (6, 44, 2.0), (10, 48, 2.5), (14, 46, 2.0)],
        [(0, 46, 3.5), (6, 49, 2.0), (10, 53, 2.5), (14, 51, 2.0)],
        [(0, 39, 3.5), (6, 43, 2.0), (10, 46, 2.5), (14, 43, 2.0)],
        [(0, 44, 3.5), (6, 48, 2.0), (10, 51, 2.5), (14, 43, 2.0)],
    ]
    rh_ev, bs_ev = [], []
    for bar in range(N_BARS):
        ch = chords[bar % 4]
        for st, d in [(0, 4.5), (6, 3.0), (10, 3.5)]:
            t = bar * BAR + step_to_sec(st, BPM, 58.0)
            for nm in ch:
                rh_ev.append((0, 4, t, d * (BEAT / 4.0), nm, 80))
        for st, nm, d in bass_seq[bar % 4]:
            bs_ev.append((1, 32, bar * BAR + step_to_sec(st, BPM, 58.0), d * (BEAT / 4.0), nm, 102))

    rh = render_fluidsynth_events(rh_ev, TOTAL_DUR, bpm=BPM, sr=SR)
    bs = render_fluidsynth_events(bs_ev, TOTAL_DUR, bpm=BPM, sr=SR)
    rh = mb.norm_rms(np.nan_to_num(rh), -16.2)
    bs = mb.norm_rms(np.nan_to_num(bs), -12.0)
    drums = mb.norm_rms(np.nan_to_num(drums), -10.4)
    return (drums + bs + rh).astype(np.float32)


def main():
    t0 = time.time()
    print("=== Rendering Vocal Alignment A/B Demo (90 BPM Boom-Bap, 8 bars) ===")
    kokoro = Kokoro(KOKORO_ONNX, KOKORO_VOICES)
    aligner = VocalAligner("base.en", sr=SR)
    bed = build_8bar_boombap_bed()
    tmp = tempfile.mkdtemp(prefix="va_ab_")

    vox_naive = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_aligned = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    for bar, script in enumerate(BEAT_SCRIPT_BARS):
        plain, _ = parse_beat_script(script)
        wav, sr_k = kokoro.create(plain, voice="am_onyx", speed=1.06, lang="en-us")
        w44 = resample_poly(wav.astype(np.float64), SR, sr_k).astype(np.float32)
        nz = np.where(np.abs(w44) > 0.012)[0]
        if len(nz) > 200:
            w44 = w44[max(0, nz[0] - 250) : min(len(w44), nz[-1] + 550)]

        # A) Naive uniform stretch to fit 2.45s
        p_in = os.path.join(tmp, f"n_{bar}.wav")
        p_out = os.path.join(tmp, f"n_{bar}_out.wav")
        sf.write(p_in, w44, SR)
        ratio = float(np.clip(2.45 / (len(w44) / SR), 0.72, 1.25))
        subprocess.run(["rubberband", "-2", "--formant", "-t", f"{ratio:.4f}", "-q", p_in, p_out], check=True)
        yn, _ = sf.read(p_out, dtype="float32")
        if yn.ndim > 1:
            yn = yn.mean(axis=1)
        yn = mb.norm_rms(np.nan_to_num(yn[: int(2.55 * SR)]), -9.5)
        bb.add_stereo(vox_naive, yn, bar * BAR, gain=1.05)

        # B) VocalAligner syllable/word-grid warped!
        ya, rep = aligner.align_audio_to_script(
            w44,
            beat_script=script,
            bpm=BPM,
            max_bar_steps=15.5,
            swing_pct=58.0,
            rap_cadence_inflection=True,
            snare_accent_db=2.2,
        )
        ya = mb.norm_rms(ya, -9.5)
        bb.add_stereo(vox_aligned, ya, bar * BAR, gain=1.05)
        print(f"  Bar {bar}: {rep['matched']}/{rep['total_anchors']} anchors locked | dur={rep['out_dur_s']}s")

    # Identical crisp studio vocal chain on BOTH A and B for a 100% fair A/B comparison!
    v_chain = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=100.0),
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=3.0, q=1.1),
        pb.Compressor(threshold_db=-17.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])

    for tag, vox in [("before_naive", vox_naive), ("after_aligned", vox_aligned)]:
        v_proc = mb.norm_rms(np.nan_to_num(v_chain(vox.T, SR).T.astype(np.float32)), -9.2)
        mix = np.clip(bed + v_proc * 1.15, -1.5, 1.5).astype(np.float32)
        mastered, rep = master_track_vst3(mix, SR, target_lufs=-8.5, ceiling_db=-1.0)
        mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)
        out_w = os.path.join(OUT_DIR, f"vocal_align_{tag}.wav")
        out_m = os.path.join(ART_DIR, f"vocal_align_{tag}.mp3")
        sf.write(out_w, mastered, SR, subtype="PCM_16")
        os.system(f'ffmpeg -y -i "{out_w}" -b:a 320k "{out_m}" -loglevel error')
        print(f"Saved {tag} -> {out_m} ({rep['after']['lufs']:.2f} LUFS)")

    print(f"DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
