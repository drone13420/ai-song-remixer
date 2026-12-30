"""
"Wrong Number (Op. 69)" — 100% Original Plunderphonics / French-House / Electro-Bounce (128 BPM)
================================================================================================
Built using real free sample resources from `drone13420/awesome-audio-software`:
  - Spoken-word vocal samples: Internet Archive Prank Call Archive (`YouHitMyCarPrankGrandpa`)
  - Classical piano chops    : Musopen Public Domain (`Chopin - Waltz in Ab Major, Op. 69 No. 1`)
  - Synthesizers             : 4× Real Vital (`vitalium.vst3`) patches (Pluck, Supersaw, Bass, Lead)
  - Audio FX & Mastering     : Real Linux VST3 (`ZamPhono`, `ZamDelay`, `DragonflyPlate`,
                               `DragonflyHall`, `ZamAutoSat`, `ZaMultiCompX2`, `ZamEQ2`, `Pedalboard`)

Key: F Minor / Ab Major (`Fm9 -> DbMaj7 -> AbMaj7 -> Eb7sus4`, 64 bars @ 128 BPM = 2:00)
"""

import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.mastering import (
    _run_vst3,
    master_track_vst3,
    process_hall_fx_vst3,
    process_vocal_fx_vst3,
)
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "original_samples")

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM          # 0.46875 s
BAR = BEAT * 4.0           # 1.875 s
STEP = BEAT / 4.0          # 0.1171875 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR   # 120.00 s (2:00)
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(69)


def slice_clean(audio: np.ndarray, t0: float, t1: float, fade_ms: float = 12.0, target_db: float = -12.0) -> np.ndarray:
    s0, s1 = int(round(t0 * SR)), int(round(t1 * SR))
    seg = audio[max(0, s0) : min(len(audio), s1)].copy()
    if seg.ndim == 1:
        seg = np.stack([seg, seg], axis=1)
    f = min(len(seg) // 4, int(round((fade_ms / 1000.0) * SR)))
    if f > 0:
        seg[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
        seg[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)[:, None]
    return mb.norm_rms(seg, target_db)


def synth_phone_ring(dur: float = 1.1) -> np.ndarray:
    """Classic North American dual-tone telephone ring (440 Hz + 480 Hz @ 20 Hz warble)."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    tone = (np.sin(2.0 * np.pi * 440.0 * t) + np.sin(2.0 * np.pi * 480.0 * t)) * 0.5
    mod = 0.5 + 0.5 * np.sin(2.0 * np.pi * 20.0 * t)
    sig = tone * mod * 0.45
    bp = butter(2, [350, 2600], btype="bandpass", fs=SR, output="sos")
    sig = sosfiltfilt(bp, sig)
    f = int(0.015 * SR)
    sig[:f] *= np.linspace(0, 1, f)
    sig[-f:] *= np.linspace(1, 0, f)
    return sig.astype(np.float32)


def main():
    t0 = time.time()
    print('Building Original Track: "Wrong Number (Op. 69)" (128 BPM, F Minor / Ab Major, 64 bars)...')

    # 1. Load real samples from Internet Archive Prank Call Archive & Musopen!
    prank_raw, _ = sf.read(os.path.join(SAMP_DIR, "prank", "grandpa.wav"), dtype="float32")
    chopin_raw, _ = sf.read(os.path.join(SAMP_DIR, "musopen", "chopin_ab_major.wav"), dtype="float32")

    # Clean vocal band-pass on prank call for crisp telephone clarity
    bp_tel = butter(2, [320, 3800], btype="bandpass", fs=SR, output="sos")
    prank_clean = np.stack([sosfiltfilt(bp_tel, prank_raw[:, 0]), sosfiltfilt(bp_tel, prank_raw[:, 1])], axis=1).astype(np.float32)

    # Exact faster-whisper timestamped vocal samples from YouHitMyCarPrankGrandpa:
    v_hello      = slice_clean(prank_clean, 0.58, 1.32, target_db=-12.0)   # "Hello?"
    v_hit_car    = slice_clean(prank_clean, 10.45, 12.05, target_db=-11.5) # "Hit your car?!"
    v_windshield = slice_clean(prank_clean, 12.10, 14.55, target_db=-12.0) # "Well, you left your phone number on my windshield"
    v_yes_did    = slice_clean(prank_clean, 23.20, 25.40, target_db=-11.5) # "Yes, you did!"
    v_dont_lie   = slice_clean(prank_clean, 32.08, 33.85, target_db=-11.0) # "Yeah, don't lie to me!"
    v_listen_pal = slice_clean(prank_clean, 34.70, 37.30, target_db=-12.0) # "Listen pal, I don't know what you're talking about"
    v_no_note    = slice_clean(prank_clean, 39.12, 41.30, target_db=-12.0) # "I did not leave a note on your car"
    v_where_full = slice_clean(prank_clean, 65.80, 67.75, target_db=-11.0) # "Where are you?!"
    v_where_hit  = slice_clean(prank_clean, 65.85, 66.25, target_db=-11.0) # "Where—" stutter slice!

    # Slice 4 lush 1-bar classical piano phrases from Musopen Chopin Waltz in Ab Major
    hp_chop = butter(2, 240, btype="highpass", fs=SR, output="sos")
    chopin_hp = np.stack([sosfiltfilt(hp_chop, chopin_raw[:, 0]), sosfiltfilt(hp_chop, chopin_raw[:, 1])], axis=1).astype(np.float32)
    chopin_chops = [
        slice_clean(chopin_hp, 2.2, 2.2 + BAR * 0.96, fade_ms=20.0, target_db=-14.0),
        slice_clean(chopin_hp, 6.4, 6.4 + BAR * 0.96, fade_ms=20.0, target_db=-14.0),
        slice_clean(chopin_hp, 11.0, 11.0 + BAR * 0.96, fade_ms=20.0, target_db=-14.0),
        slice_clean(chopin_hp, 15.5, 15.5 + BAR * 0.96, fade_ms=20.0, target_db=-14.0),
    ]

    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    chopin_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick = mb.synth_melbourne_kick(0.30)
    clap = mb.synth_club_clap(0.19)
    snare_b = mb.synth_snare_build(0.14)
    hat_c = patch_metallic_909_hat(0.048, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.16, open_hat=True, rng=rng)
    ring = synth_phone_ring(1.05)

    # Original F Minor / Ab Major 4-bar chord progression (harmonically locked to Chopin Op. 69 No. 1!)
    # Bar 0: Fm9 (F-Ab-C-Eb-G) | Bar 1: DbMaj7 (Db-F-Ab-C) | Bar 2: AbMaj7 (Ab-C-Eb-G) | Bar 3: Eb7sus4 (Eb-Ab-Bb-Db)
    bass_roots = [41, 37, 44, 39]  # F2, Db2, Ab2, Eb2
    saw_chords = [
        [53, 56, 60, 63, 67],  # Fm9
        [49, 53, 56, 60, 65],  # DbMaj7
        [56, 60, 63, 67, 72],  # AbMaj7
        [51, 56, 58, 63, 67],  # Eb6/sus
    ]
    pluck_arps = [
        [65, 68, 72, 75, 79, 75, 72, 68],  # Fm9
        [61, 65, 68, 72, 77, 72, 68, 65],  # DbMaj7
        [68, 72, 75, 79, 84, 79, 75, 72],  # AbMaj7
        [63, 67, 70, 75, 79, 75, 70, 67],  # Eb
    ]
    # Catchy original French-House / Electro-Bounce lead melody!
    lead_hooks = [
        [(0, 72, 1.5), (3, 75, 1.5), (6, 77, 1.8), (10, 75, 1.5), (14, 72, 1.5)],
        [(0, 77, 1.5), (3, 75, 1.5), (6, 72, 1.8), (10, 68, 1.8), (14, 72, 1.5)],
        [(0, 75, 1.5), (3, 79, 1.5), (6, 80, 1.8), (10, 79, 1.5), (14, 75, 1.5)],
        [(0, 79, 1.5), (3, 77, 1.5), (6, 75, 1.6), (10, 72, 1.5), (13, 74, 1.2), (15, 75, 1.0)],
    ]

    pluck_notes, saw_notes, bass_notes, lead_notes = [], [], [], []
    pre_drop_bars = [15, 43]

    # Place iconic Prank Call vocal skit & drop callouts!
    mb.add_stereo(fx_bus, ring, int(0.10 * SR), gain=0.45)
    mb.add_stereo(vox_bus, v_hello, int(round(1.0 * BAR * SR)), gain=1.0)
    mb.add_stereo(vox_bus, v_hit_car, int(round(4.0 * BAR * SR)), gain=1.05)
    mb.add_stereo(vox_bus, v_windshield, int(round(6.0 * BAR * SR)), gain=1.0)
    mb.add_stereo(vox_bus, v_yes_did, int(round(11.0 * BAR * SR)), gain=1.05)
    # Pre-Drop 1 Punchline (Bar 15, beats 1-4): "Yeah, don't lie to me!" -> DROP 1!
    mb.add_stereo(vox_bus, v_dont_lie, int(round((15.0 * BAR + 0.35 * BEAT) * SR)), gain=1.22)
    # Drop 1 rhythmic vocal adlibs
    mb.add_stereo(vox_bus, v_hit_car, int(round(23.2 * BAR * SR)), gain=0.95, pan=-0.25)
    mb.add_stereo(vox_bus, v_yes_did, int(round(31.2 * BAR * SR)), gain=0.95, pan=0.25)
    # Breakdown skit (Bars 32-40)
    mb.add_stereo(vox_bus, v_listen_pal, int(round(33.0 * BAR * SR)), gain=1.05)
    mb.add_stereo(vox_bus, v_no_note, int(round(37.0 * BAR * SR)), gain=1.05)
    # Pre-Drop 2 Stutter Build (Bar 43): "WHERE—WHERE—WHERE—WHERE ARE YOU?!" -> FINAL DROP!
    for k in range(4):
        mb.add_stereo(vox_bus, v_where_hit, int(round((42.5 * BAR + k * 0.5 * BEAT) * SR)), gain=1.05, pan=-0.3 if k % 2 == 0 else 0.3)
    mb.add_stereo(vox_bus, v_where_full, int(round((43.0 * BAR + 0.1 * BEAT) * SR)), gain=1.25)
    # Outro callback
    mb.add_stereo(vox_bus, v_hello, int(round(62.0 * BAR * SR)), gain=0.85)

    for bar in range(N_BARS):
        t_bar = bar * BAR
        b0 = int(round(t_bar * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        # Section map:
        # 0-8: Intro | 8-16: Groove & Build 1 | 16-32: Drop 1 | 32-40: Breakdown | 40-44: Build 2 | 44-60: Final Drop | 60-64: Outro
        if bar < 8:
            # Intro: Musopen Chopin piano chops + Vital Crystal Pluck!
            mb.add_stereo(chopin_bus, chopin_chops[c_idx], b0, gain=0.95)
            for k in range(8):
                pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, pluck_arps[c_idx][k], 90))
            if bar >= 4:
                for beat in range(4):
                    mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.78)
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.35)
                    bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.44, root, 92))

        elif bar < 16:
            # Verse Groove (8-11) + Build 1 (12-15)
            is_build = bar >= 12
            is_last = bar == 15
            mb.add_stereo(chopin_bus, chopin_chops[c_idx], b0, gain=0.85)
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * (0.25 if is_last else 0.92), m, 92 if not is_build else 106))
            if not is_build:
                for beat in range(4):
                    mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.90)
                    if beat in (1, 3):
                        mb.add_stereo(drums_bus, clap, b0 + int(round(beat * BEAT * SR)), gain=0.68)
                    mb.add_stereo(drums_bus, hat_c, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.44)
                    bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.46, root, 102))
            else:
                b_idx = bar - 12
                div = 4 if b_idx == 0 else (8 if b_idx == 1 else (16 if b_idx == 2 else 32))
                for k in range(div):
                    if is_last and k >= int(div * 0.25):
                        continue  # Leave Bar 15 open for "Yeah, don't lie to me!" pre-drop!
                    mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.40 + 0.50 * (b_idx / 3.0))
                if b_idx == 0:
                    n_r = int(round(3.15 * BAR * SR))
                    t_r = np.linspace(0.0, 1.0, n_r)
                    wn = sosfiltfilt(butter(2, [1000, 9000], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                    mb.add_stereo(fx_bus, (wn * (t_r ** 2.0) * 0.28).astype(np.float32), b0, gain=0.85)

        elif bar < 32 or (44 <= bar < 60):
            # DROP 1 (16-31) & FINAL DROP (44-59)!
            is_final = bar >= 44
            energy = 1.06 if is_final else 0.98
            vel = int(min(127, 108 * energy))

            # Filtered Chopin piano chops riding behind the French-House supersaws!
            mb.add_stereo(chopin_bus, chopin_chops[c_idx], b0, gain=0.68 * energy)
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.92, m, vel))
            for k in (1, 3, 5, 7):
                pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.2, pluck_arps[c_idx][k], int(90 * energy)))

            for beat in range(4):
                bt = b0 + int(round(beat * BEAT * SR))
                off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                mb.add_stereo(drums_bus, kick, bt, gain=1.05 * energy)
                if beat in (1, 3):
                    mb.add_stereo(drums_bus, clap, bt, gain=0.88 * energy)
                mb.add_stereo(drums_bus, hat_o, off_t, gain=0.58 * energy, pan=0.25 if beat % 2 == 0 else -0.25)
                mb.add_stereo(drums_bus, hat_c, bt + int(round(STEP * SR)), gain=0.25 * energy, pan=-0.35)
                mb.add_stereo(drums_bus, hat_c, bt + int(round(3 * STEP * SR)), gain=0.28 * energy, pan=0.35)

                note_b = root + (12 if (is_final and beat == 3) else (7 if (c_idx == 3 and beat == 3) else 0))
                bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.46, note_b, vel))
            if c_idx == 3:
                bass_notes.append((t_bar + 15 * STEP, STEP * 0.90, root + 12, vel))

            for st_idx, m_note, d_steps in lead_hooks[c_idx]:
                lead_notes.append((t_bar + st_idx * STEP, d_steps * STEP, m_note, vel))

        elif bar < 40:
            # Breakdown (32-39): Dreamy Musopen Chopin Waltz + Vital Crystal Pluck + Prank Call Skit!
            mb.add_stereo(chopin_bus, chopin_chops[c_idx], b0, gain=1.05)
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * 0.94, m, 76))
            for k in range(8):
                pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, pluck_arps[c_idx][k], 94))

        elif bar < 44:
            # Build 2 (40-43): Rising snare roll + "WHERE-WHERE-WHERE ARE YOU?!"
            b_idx = bar - 40
            is_last = bar == 43
            mb.add_stereo(chopin_bus, chopin_chops[c_idx], b0, gain=0.75)
            for m in saw_chords[c_idx]:
                saw_notes.append((t_bar, BAR * (0.15 if is_last else 0.92), m, 104))
            div = 4 if b_idx == 0 else (8 if b_idx == 1 else (16 if b_idx == 2 else 32))
            for k in range(div):
                if is_last and k >= int(div * 0.15):
                    continue
                mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.38 + 0.54 * (b_idx / 3.0))
            if b_idx == 0:
                n_r = int(round(3.10 * BAR * SR))
                t_r = np.linspace(0.0, 1.0, n_r)
                wn = sosfiltfilt(butter(2, [1000, 9000], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                mb.add_stereo(fx_bus, (wn * (t_r ** 2.0) * 0.30).astype(np.float32), b0, gain=0.90)

        else:
            # Outro (60-63): Chopin Waltz + Vital Pluck fade-out
            fade_o = max(0.20, 1.0 - ((bar - 60) / 4.0))
            mb.add_stereo(chopin_bus, chopin_chops[c_idx], b0, gain=0.95 * fade_o)
            for k in (0, 2, 4, 6):
                pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, pluck_arps[c_idx][k], int(88 * fade_o)))

    # 2. Render all 4 real Vital VST3 tracks!
    print("1. Rendering 4 real Vital (vitalium.vst3) original synth tracks...")
    t_v = time.time()
    v_pluck = render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_saw = render_vital_track("vital_hyper_supersaw", saw_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_bass = render_vital_track("vital_bounce_bass", bass_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_lead = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    print(f"   Vital VST3 rendered in {time.time() - t_v:.1f}s")

    hp_syn = butter(2, 220, btype="highpass", fs=SR, output="sos")
    for bus in (v_saw, v_lead, v_pluck):
        bus[:, 0] = sosfiltfilt(hp_syn, bus[:, 0])
        bus[:, 1] = sosfiltfilt(hp_syn, bus[:, 1])

    # Clear instrumental buses cleanly during the 2 comedic pre-drop vocal punchlines!
    for pb_bar in pre_drop_bars:
        sil0 = int(round((pb_bar * BAR + 0.20 * BAR) * SR))
        sil1 = int(round((pb_bar + 1) * BAR * SR))
        for bus in (chopin_bus, v_saw, v_bass, v_lead, v_pluck, drums_bus):
            bus[sil0:sil1] = 0.0

    # Sidechain pumping on Chopin piano chops & Vital synths during active kick bars
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in list(range(8, 12)) + list(range(16, 32)) + list(range(44, 60)):
        depth = 0.78 if bar >= 16 else 0.45
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
            sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.8)

    chopin_bus *= (0.32 + 0.68 * sc_env)[:, None]
    v_saw *= (0.20 + 0.80 * sc_env)[:, None]
    v_lead *= (0.28 + 0.72 * sc_env)[:, None]
    v_pluck *= (0.35 + 0.65 * sc_env)[:, None]

    # 3. Apply Real VST3 FX on Prank Call Vocals & Chopin Piano!
    print("2. Applying VST3 FX (ZamPhono + ZamDelay + DragonflyPlate on Vocals, DragonflyHall on Chopin)...")
    vox_phono = _run_vst3("ZamPhono.vst3", vox_bus, SR, params={"reproduction_production": 0.0, "phono_filter_type": 2.0})
    vox_fx = process_vocal_fx_vst3(0.65 * vox_bus + 0.35 * vox_phono, sr=SR, bpm=BPM)
    chopin_fx = process_hall_fx_vst3(chopin_bus, sr=SR, wet_pct=24.0)

    # 4. Sum & Master through 6-Stage VST3 Studio Mastering Chain!
    print("3. Running 6-Stage VST3 Club Mastering Chain...")
    mix_sum = (
        mb.norm_rms(drums_bus, -14.8)
        + mb.norm_rms(v_bass, -14.8)
        + mb.norm_rms(chopin_fx, -16.6)
        + mb.norm_rms(vox_fx, -14.4)
        + mb.norm_rms(v_saw, -16.2)
        + mb.norm_rms(v_lead, -15.8)
        + mb.norm_rms(v_pluck, -18.2)
        + mb.norm_rms(fx_bus, -22.0)
    )
    fade_start = int(round(61.5 * BAR * SR))
    mix_sum[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    mastered, report = master_track_vst3(mix_sum, sr=SR, target_lufs=-8.5, ceiling_db=-1.0)
    out_mp3 = os.path.join(ART_DIR, "wrong_number_op69_original.mp3")
    sf.write(out_mp3, mastered, SR, format="MP3", compression_level=0.8)
    print(f'\nSaved Original Track "Wrong Number (Op. 69)": {out_mp3} ({TOTAL_DUR:.1f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time() - t0:.1f}s')
    print("Master metrics:", report["after"])


if __name__ == "__main__":
    main()
