"""
TheFatRat — MAYDAY (Studio VST3 FX & Mastering A/B Pipeline, 128 BPM)
=====================================================================
Demonstrates real Linux VST3 audio effects and multi-stage mastering from
`drone13420/awesome-audio-software` hosted headlessly via Spotify `Pedalboard`:

  Bus FX:
    - Vocals: `ZamDelay.vst3` (dotted-8th synced) + `DragonflyPlateReverb.vst3`
    - Piano / Strings / Synths: `DragonflyHallReverb.vst3`

  Mastering Chain (`ai_song_remixer.mastering.master_track_vst3`):
    1. 30 Hz Subsonic HPF
    2. Mid/Side Imaging (Mono sub <125 Hz, +22% Side air >1.8 kHz)
    3. Parallel `ZamAutoSat.vst3` analog harmonic saturation
    4. `ZaMultiCompX2.vst3` 3-band mastering multiband compression
    5. `ZamEQ2.vst3` mastering tonal polish
    6. ITU-R BS.1770-4 LUFS calibration (`-9.0 LUFS`) + Pedalboard Limiter (`-1.0 dBTP`)

Outputs:
  - mayday_vst3_raw_mix.mp3        (unprocessed dry bus sum, peak-normalized)
  - mayday_vst3_pro_master.mp3     (full VST3 bus FX + 6-stage VST3 club master)
  - mayday_vst3_master_report.json (exact Before/After LUFS, Peak, Crest & Spectrum)
"""

import json
import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO_SRC = "/home/antigravity/drone13420/ai-song-remixer/src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_csound_score, render_fluidsynth_events
from ai_song_remixer.mastering import (
    master_track_vst3,
    measure_audio_metrics,
    process_hall_fx_vst3,
    process_vocal_fx_vst3,
)
from ai_song_remixer.sync import measure_grid_error_ms
from ai_song_remixer.synth import patch_metallic_909_hat

sys.path.insert(0, "/home/antigravity/drone13420/ai-song-remixer/workflows/remixes")
import render_mayday_melbourne_bounce as mb

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM
BAR = BEAT * 4.0
STEP = BEAT / 4.0
N_BARS = 72
TOTAL_DUR = N_BARS * BAR
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(777)


def main():
    t0 = time.time()
    print("1. Stretching & calibrating MAYDAY stems (128.0 BPM)...")
    wsola_ms = mb.calibrate_wsola_latency_ms()

    stems_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    for dst_b, src_b, nb, sec in mb.ARRANGEMENT:
        pos = int(round(dst_b * BAR * SR))
        for fname, g in [("KEY_1_STEM_PM.wav", 0.92), ("KEY_2_STEM_PM.wav", 0.78), ("KEY_3_STEM_PM.wav", 0.85), ("KEY_4_STEM_PM.wav", 0.88)]:
            mb.add_stereo(stems_bus, mb.stretch_stem_section(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)
        for fname, g in [("VOX_HOOK_LEAD_STEM_PM.wav", 1.18), ("VOX_ADLIB_STEM_PM.wav", 0.95)]:
            mb.add_stereo(vox_bus, mb.stretch_stem_section(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)

    res_err = measure_grid_error_ms(stems_bus[: int(8 * BAR * SR)], SR, BPM, subdiv=2, max_seconds=8.0)
    print(f"   Stems ready ({res_err:+.2f} ms residual sync)")

    hp_keys = butter(2, 210, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])

    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    vox_bus[:, 0] = sosfiltfilt(hp_vox, vox_bus[:, 0])
    vox_bus[:, 1] = sosfiltfilt(hp_vox, vox_bus[:, 1])

    # 2. Generate Csound 6.18 & FluidSynth FluidR3_GM.sf2 buses
    print("2. Rendering Csound 6.18 & FluidSynth instrument buses...")
    kick = mb.synth_melbourne_kick(0.30)
    clap = mb.synth_club_clap(0.19)
    snare_b = mb.synth_snare_build(0.14)
    hat_c = patch_metallic_909_hat(0.048, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.16, open_hat=True, rng=rng)

    bass_roots = [38, 35, 42, 42]
    pad_chords = [[50, 57, 61, 66], [47, 54, 57, 62], [54, 58, 61, 66], [54, 58, 61, 66]]
    piano_chords = [[50, 62, 66, 69, 73], [47, 59, 62, 66, 71], [54, 61, 66, 70, 73], [54, 61, 66, 70, 73]]
    pluck_arps = [
        [74, 78, 81, 85, 81, 78, 74, 81],
        [71, 74, 78, 83, 78, 74, 71, 78],
        [73, 78, 82, 85, 82, 78, 73, 82],
        [73, 78, 82, 85, 87, 85, 82, 78],
    ]
    lead_patterns = [
        [(2, 74, 1.6, 0), (6, 78, 1.6, 74), (10, 81, 1.9, 78), (14, 78, 1.5, 0)],
        [(2, 71, 1.6, 0), (6, 74, 1.6, 71), (10, 78, 1.9, 74), (14, 74, 1.5, 0)],
        [(2, 73, 1.6, 0), (6, 78, 1.6, 73), (10, 82, 1.9, 78), (14, 85, 1.6, 82)],
        [(2, 85, 1.6, 0), (6, 82, 1.6, 85), (10, 78, 1.6, 82), (13, 80, 1.3, 0), (15, 78, 1.1, 0)],
    ]

    cs_bass_lines, cs_synth_lines, fs_events = [], [], []
    pre_drop_bars = [23, 55]

    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        for local_b in range(nb):
            bar = dst_b + local_b
            t_bar = bar * BAR
            b0 = int(round(t_bar * SR))
            c_idx = bar % 4
            root = bass_roots[c_idx]

            if sec == "intro":
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BAR * 0.92, m, 86))
                for k in range(8):
                    cs_synth_lines.append(f"i 3 {t_bar + k * 2 * STEP:.4f} 0.45 {pluck_arps[c_idx][k]} 0.42 {0.25 if k % 2 == 0 else 0.75:.2f}")
                if local_b >= 4:
                    for beat in range(4):
                        mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.80)
                        mb.add_stereo(drums_bus, hat_o, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.38)
                        cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.46:.4f} {root} 0.55 2600")

            elif sec in ("hook_1", "hook_2"):
                is_build = (sec == "hook_1" and local_b >= 12) or (sec == "hook_2" and local_b >= 4)
                is_last = (bar in pre_drop_bars)
                dur_ch = BAR * 0.72 if is_last else BAR * 0.94
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BEAT * 1.8, m, 88))
                    if not is_last:
                        fs_events.append((0, 0, t_bar + 2 * BEAT, BEAT * 1.8, m, 76))
                for m in pad_chords[c_idx]:
                    fs_events.append((1, 48, t_bar, dur_ch, m, 68))
                    cs_synth_lines.append(f"i 4 {t_bar:.4f} {dur_ch:.4f} {m} 0.22")
                if not is_build:
                    for beat in range(4):
                        mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.88)
                        if beat in (1, 3):
                            mb.add_stereo(drums_bus, clap, b0 + int(round(beat * BEAT * SR)), gain=0.66)
                        mb.add_stereo(drums_bus, hat_c, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.42)
                        cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.46:.4f} {root} 0.68 3000")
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
                        f_sw = 185.0 * (2.0 ** (t_r * 3.0))
                        saw_r = 2.0 * ((np.cumsum(f_sw) / SR) % 1.0) - 1.0
                        wn = sosfiltfilt(butter(2, [1100, 9500], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                        mb.add_stereo(fx_bus, ((saw_r * 0.16 + wn * 0.24) * (t_r ** 1.8)).astype(np.float32), b0, gain=0.85)
                if is_last:
                    t_stab = t_bar + 3.25 * BEAT
                    cs_synth_lines.append(f"i 2 {t_stab:.4f} {STEP * 1.6:.4f} 78 0.85 73")
                    for m in pad_chords[c_idx]:
                        fs_events.append((2, 61, t_stab, STEP * 1.5, m + 12, 108))
                    mb.add_stereo(drums_bus, clap, int(round(t_stab * SR)), gain=0.85)

            elif sec in ("drop_1", "final_drop"):
                energy = 1.05 if sec == "final_drop" else 0.96
                for m in pad_chords[c_idx]:
                    cs_synth_lines.append(f"i 4 {t_bar:.4f} {BAR * 0.92:.4f} {m} {0.16 * energy:.3f}")
                    fs_events.append((2, 61, t_bar, BEAT * 0.65, m + 12, int(86 * min(1.0, energy))))
                for k in (1, 3, 5, 7):
                    cs_synth_lines.append(f"i 3 {t_bar + k * 2 * STEP:.4f} 0.36 {pluck_arps[c_idx][k]} {0.30 * energy:.3f} {0.22 if k in (1, 5) else 0.78:.2f}")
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
                    cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.48:.4f} {note_b} {0.92 * energy:.3f} {int(3800 * energy)}")
                if c_idx == 3:
                    cs_bass_lines.append(f"i 1 {t_bar + 15 * STEP:.4f} {STEP * 0.92:.4f} {root + 12} {0.82 * energy:.3f} 4200")
                for st_idx, m_note, d_steps, g_from in lead_patterns[c_idx]:
                    cs_synth_lines.append(f"i 2 {t_bar + st_idx * STEP:.4f} {d_steps * STEP:.4f} {m_note} {0.62 * energy:.3f} {g_from}")

            elif sec == "breakdown":
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BAR * 0.95, m, 92))
                for m in pad_chords[c_idx]:
                    fs_events.append((1, 48, t_bar, BAR * 0.96, m, 84))
                    cs_synth_lines.append(f"i 4 {t_bar:.4f} {BAR * 0.95:.4f} {m} 0.24")
                for k in range(8):
                    cs_synth_lines.append(f"i 3 {t_bar + k * 2 * STEP:.4f} 0.48 {pluck_arps[c_idx][k]} 0.42 {0.25 if k % 2 == 0 else 0.75:.2f}")
                if local_b >= 4:
                    prog = (local_b - 4) / 4.0
                    div = 4 if local_b < 6 else 8
                    for k in range(div):
                        mb.add_stereo(drums_bus, snare_b, b0 + int(round((k / div) * BAR * SR)), gain=0.22 + 0.36 * prog)

            elif sec == "outro":
                fade_o = max(0.15, 1.0 - (local_b / 4.0))
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BAR * 0.92, m, int(80 * fade_o)))
                for beat in range(4):
                    mb.add_stereo(drums_bus, kick, b0 + int(round(beat * BEAT * SR)), gain=0.75 * fade_o)
                    mb.add_stereo(drums_bus, hat_o, b0 + int(round((beat + 0.5) * BEAT * SR)), gain=0.38 * fade_o)
                    cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.44:.4f} {root} {0.60 * fade_o:.3f} 2600")

    cs_bass_bus = render_csound_score(cs_bass_lines, total_dur=TOTAL_DUR, sr=SR)
    cs_synth_bus = render_csound_score(cs_synth_lines, total_dur=TOTAL_DUR, sr=SR)
    fs_bus = render_fluidsynth_events(fs_events, total_dur=TOTAL_DUR, bpm=BPM, sr=SR)
    hp_fs = butter(2, 160, btype="highpass", fs=SR, output="sos")
    fs_bus[:, 0] = sosfiltfilt(hp_fs, fs_bus[:, 0])
    fs_bus[:, 1] = sosfiltfilt(hp_fs, fs_bus[:, 1])

    # Clean pre-drop cuts
    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil1 = int(round((pb * BAR + 3.25 * BEAT) * SR))
        sil_end = int(round((pb + 1) * BAR * SR))
        for bus in (stems_bus, vox_bus, cs_bass_bus, cs_synth_bus, fs_bus, drums_bus):
            bus[sil0:sil1] = 0.0
        stems_bus[sil0:sil_end] = 0.0
        vox_bus[sil0:sil_end] = 0.0

    # Sidechain envelope
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        if sec in ("drop_1", "final_drop", "hook_1", "hook_2"):
            for local_b in range(nb):
                bar = dst_b + local_b
                if bar in pre_drop_bars:
                    continue
                depth = 0.78 if sec in ("drop_1", "final_drop") else 0.46
                for beat in range(4):
                    s0 = int(round((bar * BAR + beat * BEAT) * SR))
                    s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
                    sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.8)

    stems_sc = stems_bus * (0.35 + 0.65 * sc_env)[:, None]
    cs_synth_sc = cs_synth_bus * (0.28 + 0.72 * sc_env)[:, None]
    fs_sc = fs_bus * (0.32 + 0.68 * sc_env)[:, None]

    fade_start = int(round(70.0 * BAR * SR))
    outro_fade = np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    # ==================== TRACK A: RAW UNMASTERED MIX ====================
    print("3. Exporting Track A (Raw Unmastered Dry Mix)...")
    raw_mix = (
        mb.norm_rms(drums_bus, -15.5)
        + mb.norm_rms(cs_bass_bus, -15.5)
        + mb.norm_rms(stems_sc, -17.2)
        + mb.norm_rms(vox_bus, -16.0)
        + mb.norm_rms(cs_synth_sc, -17.0)
        + mb.norm_rms(fs_sc, -17.6)
        + mb.norm_rms(fx_bus, -23.5)
    )
    raw_mix[fade_start:] *= outro_fade
    # Peak-safe scaling without any compression/limiting so A/B dynamics are honest
    raw_peak = float(np.max(np.abs(raw_mix)) + 1e-12)
    if raw_peak > 0.89:
        raw_mix = (raw_mix * (0.89 / raw_peak)).astype(np.float32)

    raw_metrics = measure_audio_metrics(raw_mix, sr=SR)
    out_raw = os.path.join(mb.ART_DIR, "mayday_vst3_raw_mix.mp3")
    sf.write(out_raw, raw_mix, SR, format="MP3", compression_level=0.8)

    # ==================== TRACK B: FULL VST3 FX + 6-STAGE CLUB MASTER ====================
    print("4. Applying Studio VST3 Bus FX (ZamDelay + DragonflyPlateReverb + DragonflyHallReverb)...")
    vox_fx = process_vocal_fx_vst3(vox_bus, sr=SR, bpm=BPM)
    fs_fx = process_hall_fx_vst3(fs_sc, sr=SR, wet_pct=24.0)
    stems_fx = process_hall_fx_vst3(stems_sc, sr=SR, wet_pct=14.0)

    # Re-clear dead-air pre-drop silences so reverb tails drop to dead silence!
    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil_end = int(round((pb + 1) * BAR * SR))
        vox_fx[sil0:sil_end] = 0.0
        stems_fx[sil0:sil_end] = 0.0
        fs_fx[sil0 : int(round((pb * BAR + 3.25 * BEAT) * SR))] = 0.0

    fx_sum = (
        mb.norm_rms(drums_bus, -15.5)
        + mb.norm_rms(cs_bass_bus, -15.5)
        + mb.norm_rms(stems_fx, -17.2)
        + mb.norm_rms(vox_fx, -15.6)
        + mb.norm_rms(cs_synth_sc, -17.0)
        + mb.norm_rms(fs_fx, -17.4)
        + mb.norm_rms(fx_bus, -23.5)
    )
    fx_sum[fade_start:] *= outro_fade

    print("5. Running 6-stage VST3 Studio Mastering Chain (ZamAutoSat -> ZaMultiCompX2 -> ZamEQ2 -> LUFS -> Limiter)...")
    mastered, report = master_track_vst3(fx_sum, sr=SR, target_lufs=-9.0, ceiling_db=-1.0)
    report["raw_dry"] = raw_metrics

    out_master = os.path.join(mb.ART_DIR, "mayday_vst3_pro_master.mp3")
    sf.write(out_master, mastered, SR, format="MP3", compression_level=0.8)

    report_path = os.path.join(mb.ART_DIR, "mayday_vst3_master_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s!")
    print("  RAW MIX   :", raw_metrics)
    print("  PRO MASTER:", report["after"])


if __name__ == "__main__":
    main()
