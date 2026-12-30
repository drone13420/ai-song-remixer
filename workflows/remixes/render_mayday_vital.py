"""
TheFatRat — MAYDAY (Real Vital VST3 Wavetable Remix @ 128 BPM)
==============================================================
Every single synthesizer layer in this remix is rendered headlessly by real **Vital**
(`vitalium.vst3`, 772 parameters hosted via Spotify `Pedalboard`):
  1. `vital_crystal_pluck`  — Intro & breakdown sparkling unison plucks
  2. `vital_hyper_supersaw` — Massive 16-voice stacked unison EDM supersaw chords (OTT + Chorus)
  3. `vital_bounce_bass`    — Off-beat punchy distorted wavetable bounce bass
  4. `vital_future_lead`    — Portamento-gliding 7-voice + octave drop lead

Layered with WSOLA-calibrated 128 BPM real MAYDAY stems (`KEY_1-4`, `VOX_HOOK_LEAD`, `VOX_ADLIB`),
`ZamDelay.vst3` + `DragonflyPlateReverb.vst3` vocal FX, and our 6-stage VST3 Studio Mastering Chain.

Outputs:
  - vital_patches_showcase.mp3  (16s solo audition of all 4 real Vital VST3 patches)
  - mayday_vital_128bpm.mp3     (72-bar 128 BPM full Vital remix)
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
    master_track_vst3,
    process_hall_fx_vst3,
    process_vocal_fx_vst3,
)
from ai_song_remixer.sync import measure_grid_error_ms
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM
BAR = BEAT * 4.0
STEP = BEAT / 4.0
N_BARS = 72
TOTAL_DUR = N_BARS * BAR
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(772)


def render_vital_showcase() -> str:
    """Render a 16-second solo showcase of all 4 real Vital VST3 patches."""
    dur = 16.0

    # 0-4s: Vital Crystal Pluck
    pluck_ev = [(0.10 + i * 0.28, 0.22, m, 102) for i, m in enumerate([62, 66, 69, 73, 74, 78, 81, 85, 81, 78, 74, 73])]
    # 4-8s: Vital Hyper Supersaw
    saw_ev = []
    for t_s, ch in [(4.05, [50, 57, 61, 66, 69]), (5.35, [47, 54, 57, 62, 66]), (6.65, [54, 58, 61, 66, 70])]:
        for m in ch:
            saw_ev.append((t_s, 1.15, m, 100))
    # 8-12s: Vital Bounce Bass
    bass_ev = [(8.15 + i * 0.45, 0.24, m, 112) for i, m in enumerate([38, 38, 50, 35, 42, 42, 54, 49])]
    # 12-16s: Vital Future Lead
    lead_ev = [
        (12.10, 0.30, 74, 108), (12.48, 0.30, 78, 110), (12.90, 0.45, 81, 112),
        (13.50, 0.28, 78, 108), (13.88, 0.38, 82, 112), (14.38, 0.90, 85, 115),
    ]

    p_sig = render_vital_track("vital_crystal_pluck", pluck_ev, dur, bpm=BPM, sr=SR)
    s_sig = render_vital_track("vital_hyper_supersaw", saw_ev, dur, bpm=BPM, sr=SR)
    b_sig = render_vital_track("vital_bounce_bass", bass_ev, dur, bpm=BPM, sr=SR)
    l_sig = render_vital_track("vital_future_lead", lead_ev, dur, bpm=BPM, sr=SR)

    mix = (
        mb.norm_rms(p_sig, -15.0)
        + mb.norm_rms(s_sig, -15.0)
        + mb.norm_rms(b_sig, -14.5)
        + mb.norm_rms(l_sig, -15.0)
    )
    mastered, _ = master_track_vst3(mix, sr=SR, target_lufs=-10.0, ceiling_db=-1.0)
    out_path = os.path.join(mb.ART_DIR, "vital_patches_showcase.mp3")
    sf.write(out_path, mastered, SR, format="MP3", compression_level=0.8)
    print(f"Saved Real Vital Showcase: {out_path} ({dur:.1f}s)")
    return out_path


def main():
    t0 = time.time()
    print("0. Rendering solo Real Vital VST3 Patch Showcase...")
    render_vital_showcase()

    print("\n1. Calibrating & stretching real MAYDAY stems (128.0 BPM)...")
    wsola_ms = mb.calibrate_wsola_latency_ms()

    stems_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    for dst_b, src_b, nb, sec in mb.ARRANGEMENT:
        pos = int(round(dst_b * BAR * SR))
        for fname, g in [("KEY_1_STEM_PM.wav", 0.90), ("KEY_2_STEM_PM.wav", 0.78), ("KEY_3_STEM_PM.wav", 0.85), ("KEY_4_STEM_PM.wav", 0.88)]:
            mb.add_stereo(stems_bus, mb.stretch_stem_section(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)
        for fname, g in [("VOX_HOOK_LEAD_STEM_PM.wav", 1.18), ("VOX_ADLIB_STEM_PM.wav", 0.95)]:
            mb.add_stereo(vox_bus, mb.stretch_stem_section(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)

    res_err = measure_grid_error_ms(stems_bus[: int(8 * BAR * SR)], SR, BPM, subdiv=2, max_seconds=8.0)
    print(f"   Stems ready ({res_err:+.2f} ms residual sync)")

    hp_keys = butter(2, 220, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])
    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    vox_bus[:, 0] = sosfiltfilt(hp_vox, vox_bus[:, 0])
    vox_bus[:, 1] = sosfiltfilt(hp_vox, vox_bus[:, 1])

    # 2. Build MIDI note sequences for all 4 real Vital VST3 instances!
    kick = mb.synth_melbourne_kick(0.30)
    clap = mb.synth_club_clap(0.19)
    snare_b = mb.synth_snare_build(0.14)
    hat_c = patch_metallic_909_hat(0.048, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.16, open_hat=True, rng=rng)

    bass_roots = [38, 35, 42, 42]
    saw_chords = [
        [50, 57, 61, 66, 69],  # Dmaj7
        [47, 54, 57, 62, 66],  # Bm7
        [54, 58, 61, 66, 70],  # F# Major
        [54, 58, 61, 66, 70],  # F# Major
    ]
    pluck_arps = [
        [74, 78, 81, 85, 81, 78, 74, 81],
        [71, 74, 78, 83, 78, 74, 71, 78],
        [73, 78, 82, 85, 82, 78, 73, 82],
        [73, 78, 82, 85, 87, 85, 82, 78],
    ]
    lead_patterns = [
        [(2, 74, 1.6), (6, 78, 1.6), (10, 81, 1.9), (14, 78, 1.5)],
        [(2, 71, 1.6), (6, 74, 1.6), (10, 78, 1.9), (14, 74, 1.5)],
        [(2, 73, 1.6), (6, 78, 1.6), (10, 82, 1.9), (14, 85, 1.6)],
        [(2, 85, 1.6), (6, 82, 1.6), (10, 78, 1.6), (13, 80, 1.3), (15, 78, 1.1)],
    ]

    pluck_notes, saw_notes, bass_notes, lead_notes = [], [], [], []
    pre_drop_bars = [23, 55]

    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        for local_b in range(nb):
            bar = dst_b + local_b
            t_bar = bar * BAR
            b0 = int(round(t_bar * SR))
            c_idx = bar % 4
            root = bass_roots[c_idx]

            if sec == "intro":
                for k in range(8):
                    pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, pluck_arps[c_idx][k], 96))
                if local_b >= 4:
                    for beat in range(4):
                        mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.80)
                        mb.add_stereo(drums_bus, hat_o, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.38)
                        bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.44, root, 96))

            elif sec in ("hook_1", "hook_2"):
                is_build = (sec == "hook_1" and local_b >= 12) or (sec == "hook_2" and local_b >= 4)
                is_last = (bar in pre_drop_bars)
                dur_ch = BAR * 0.72 if is_last else BAR * 0.92
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, dur_ch, m, 92 if not is_build else 104))
                if not is_build:
                    for beat in range(4):
                        mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.88)
                        if beat in (1, 3):
                            mb.add_stereo(drums_bus, clap, b0 + int(round(beat * BEAT * SR)), gain=0.66)
                        mb.add_stereo(drums_bus, hat_c, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.42)
                        bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.44, root, 102))
                else:
                    b_idx = (local_b - 12) if sec == "hook_1" else (local_b - 4)
                    prog = b_idx / 4.0
                    div = 4 if b_idx == 0 else (8 if b_idx == 1 else (16 if b_idx == 2 else 32))
                    for k in range(div):
                        if is_last and k >= int(div * 0.75):
                            continue
                        mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.36 + 0.52 * prog)
                    if b_idx == 0:
                        n_r = int(round(3.75 * BAR * SR))
                        t_r = np.linspace(0.0, 1.0, n_r)
                        wn = sosfiltfilt(butter(2, [1100, 9500], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                        mb.add_stereo(fx_bus, (wn * (t_r ** 2.0) * 0.25).astype(np.float32), b0, gain=0.85)
                if is_last:
                    t_stab = t_bar + 3.25 * BEAT
                    lead_notes.append((t_stab, STEP * 1.6, 78, 120))
                    mb.add_stereo(drums_bus, clap, int(round(t_stab * SR)), gain=0.85)

            elif sec in ("drop_1", "final_drop"):
                energy = 1.05 if sec == "final_drop" else 0.96
                vel_e = int(min(127, 106 * energy))
                # Massive Vital Hyper Supersaw chords!
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.92, m, vel_e))
                # Sparkling Vital Crystal Pluck off-beats
                for k in (1, 3, 5, 7):
                    pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.2, pluck_arps[c_idx][k], int(88 * min(1.1, energy))))

                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    mb.add_stereo(drums_bus, kick, bt, gain=1.05 * energy)
                    if beat in (1, 3):
                        mb.add_stereo(drums_bus, clap, bt, gain=0.88 * energy)
                    mb.add_stereo(drums_bus, hat_o, off_t, gain=0.58 * energy, pan=0.25 if beat % 2 == 0 else -0.25)
                    mb.add_stereo(drums_bus, hat_c, bt + int(round(STEP * SR)), gain=0.24 * energy, pan=-0.35)
                    mb.add_stereo(drums_bus, hat_c, bt + int(round(3 * STEP * SR)), gain=0.28 * energy, pan=0.35)

                    note_b = root + (12 if (sec == "final_drop" and beat == 3) else (7 if (c_idx == 3 and beat == 3) else 0))
                    bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.46, note_b, vel_e))
                if c_idx == 3:
                    bass_notes.append((t_bar + 15 * STEP, STEP * 0.90, root + 12, vel_e))

                for st_idx, m_note, d_steps in lead_patterns[c_idx]:
                    lead_notes.append((t_bar + st_idx * STEP, d_steps * STEP, m_note, vel_e))

            elif sec == "breakdown":
                for m in saw_chords[c_idx]:
                    saw_notes.append((t_bar, BAR * 0.94, m, 80))
                for k in range(8):
                    pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, pluck_arps[c_idx][k], 96))
                if local_b >= 4:
                    prog = (local_b - 4) / 4.0
                    div = 4 if local_b < 6 else 8
                    for k in range(div):
                        mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.22 + 0.36 * prog)

            elif sec == "outro":
                fade_o = max(0.25, 1.0 - (local_b / 4.0))
                for k in (0, 2, 4, 6):
                    pluck_notes.append((t_bar + k * 2 * STEP, STEP * 1.4, pluck_arps[c_idx][k], int(92 * fade_o)))
                for beat in range(4):
                    mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.75 * fade_o)
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.38 * fade_o)
                    bass_notes.append((t_bar + (beat + 0.5) * BEAT, BEAT * 0.44, root, int(92 * fade_o)))

    print("2. Rendering 4 real Vital VST3 instances (Pluck, Hyper Supersaw, Bounce Bass, Future Lead)...")
    t_v = time.time()
    v_pluck = render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_saw = render_vital_track("vital_hyper_supersaw", saw_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_bass = render_vital_track("vital_bounce_bass", bass_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    v_lead = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, bpm=BPM, sr=SR)
    print(f"   All 4 Vital VST3 tracks rendered in {time.time() - t_v:.1f}s!")

    # Clean HPF on Vital supersaws/lead/plucks so Vital bass + kick stay razor tight
    hp_syn = butter(2, 220, btype="highpass", fs=SR, output="sos")
    for bus in (v_saw, v_lead, v_pluck):
        bus[:, 0] = sosfiltfilt(hp_syn, bus[:, 0])
        bus[:, 1] = sosfiltfilt(hp_syn, bus[:, 1])

    # Pre-drop dead-air silences
    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil1 = int(round((pb * BAR + 3.25 * BEAT) * SR))
        sil_end = int(round((pb + 1) * BAR * SR))
        for bus in (stems_bus, vox_bus, v_bass, v_saw, v_pluck, drums_bus):
            bus[sil0:sil1] = 0.0
        stems_bus[sil0:sil_end] = 0.0
        vox_bus[sil0:sil_end] = 0.0
        v_saw[sil0:sil_end] = 0.0

    # Sidechain pumping on Vital supersaws, plucks, lead & stems
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        if sec in ("drop_1", "final_drop", "hook_1", "hook_2"):
            for local_b in range(nb):
                bar = dst_b + local_b
                if bar in pre_drop_bars:
                    continue
                depth = 0.80 if sec in ("drop_1", "final_drop") else 0.48
                for beat in range(4):
                    s0 = int(round((bar * BAR + beat * BEAT) * SR))
                    s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
                    sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.8)

    stems_bus *= (0.35 + 0.65 * sc_env)[:, None]
    v_saw *= (0.20 + 0.80 * sc_env)[:, None]
    v_lead *= (0.28 + 0.72 * sc_env)[:, None]
    v_pluck *= (0.35 + 0.65 * sc_env)[:, None]

    # 3. Apply VST3 Bus FX on vocals & stems, then run 6-Stage VST3 Studio Mastering!
    print("3. Applying VST3 Bus FX & 6-Stage VST3 Mastering Chain...")
    vox_fx = process_vocal_fx_vst3(vox_bus, sr=SR, bpm=BPM)
    stems_fx = process_hall_fx_vst3(stems_bus, sr=SR, wet_pct=15.0)
    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil_end = int(round((pb + 1) * BAR * SR))
        vox_fx[sil0:sil_end] = 0.0
        stems_fx[sil0:sil_end] = 0.0

    mix_sum = (
        mb.norm_rms(drums_bus, -14.8)
        + mb.norm_rms(v_bass, -15.0)
        + mb.norm_rms(stems_fx, -16.8)
        + mb.norm_rms(vox_fx, -15.2)
        + mb.norm_rms(v_saw, -16.2)
        + mb.norm_rms(v_lead, -16.0)
        + mb.norm_rms(v_pluck, -18.0)
        + mb.norm_rms(fx_bus, -22.5)
    )

    fade_start = int(round(70.0 * BAR * SR))
    mix_sum[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    mastered, report = master_track_vst3(mix_sum, sr=SR, target_lufs=-8.5, ceiling_db=-1.0)
    out_mp3 = os.path.join(mb.ART_DIR, "mayday_vital_128bpm.mp3")
    sf.write(out_mp3, mastered, SR, format="MP3", compression_level=0.8)
    print(f"\nSaved Real Vital MAYDAY Remix: {out_mp3} ({TOTAL_DUR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time() - t0:.1f}s")
    print("Master metrics:", report["after"])


if __name__ == "__main__":
    main()
