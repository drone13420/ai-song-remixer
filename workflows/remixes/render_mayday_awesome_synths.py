"""
TheFatRat — MAYDAY (Awesome Audio Software Engines Remix, 128 BPM)
==================================================================
Orchestrates 3 real open-source engines from `drone13420/awesome-audio-software`:
  1. Csound 6.18     — Huovilainen Moog 24dB ladder bounce bass (`moogladder`),
                       7-voice ZDF-ladder supersaw brass lead (`zdf_ladder`),
                       physical-modeling waveguide pluck (`wgpluck2`), analog PWM pad,
                       and Sean Costello stereo reverb (`reverbsc`).
  2. FluidSynth      — Multi-instrument sampled `FluidR3_GM.sf2` SoundFont tracks
                       (Concert Grand Piano, String Ensemble, Orchestral Brass Section).
  3. Pedalboard      — Spotify's C++ studio mastering & bus FX chain.

Outputs:
  - awesome_synths_showcase.mp3     (16s solo audition of Csound & FluidSynth instruments)
  - mayday_awesome_synths_128bpm.mp3 (72-bar 128 BPM remix with WSOLA-synced MAYDAY stems)
"""

import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO_SRC = "/home/antigravity/drone13420/ai-song-remixer/src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import (
    apply_pedalboard_master,
    render_csound_score,
    render_fluidsynth_events,
)
from ai_song_remixer.sync import measure_grid_error_ms
from ai_song_remixer.synth import patch_metallic_909_hat

sys.path.insert(0, "/home/antigravity/drone13420/ai-song-remixer/workflows/remixes")
import render_mayday_melbourne_bounce as mb

SR = 44100
BPM = 128.0
BEAT = 60.0 / BPM          # 0.46875 s
BAR = BEAT * 4.0           # 1.875 s
STEP = BEAT / 4.0          # 0.1171875 s
N_BARS = 72
TOTAL_DUR = N_BARS * BAR   # 135.0 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(618)


def render_engines_showcase() -> str:
    """Render a 16-second solo showcase of Csound 6.18 & FluidSynth engines."""
    dur = 16.0
    cs_lines = []

    # 0.0 - 4.0s: Csound `moogladder` + `vco2` Melbourne Bounce Bass
    for t_s, note, peak in [
        (0.15, 38, 3200), (0.62, 38, 3600), (1.09, 50, 4000), (1.56, 35, 3200),
        (2.03, 42, 3600), (2.50, 42, 3800), (2.97, 54, 4200), (3.44, 49, 3600),
    ]:
        cs_lines.append(f"i 1 {t_s:.4f} 0.30 {note} 0.80 {peak}")

    # 4.0 - 8.0s: Csound `zdf_ladder` 7-Voice Supersaw Brass Lead + `reverbsc`
    for t_s, d, note, gf in [
        (4.10, 0.32, 74, 0), (4.50, 0.32, 78, 74), (4.92, 0.45, 81, 78),
        (5.52, 0.32, 78, 0), (5.92, 0.38, 82, 78), (6.40, 0.85, 85, 82),
    ]:
        cs_lines.append(f"i 2 {t_s:.4f} {d:.4f} {note} 0.72 {gf}")

    # 8.0 - 12.0s: Csound `wgpluck2` Physical-Modeling Waveguide Pluck + `reverbsc`
    for idx, note in enumerate([62, 66, 69, 73, 74, 78, 81, 85, 81, 78, 74, 73]):
        pan = 0.25 if idx % 2 == 0 else 0.75
        cs_lines.append(f"i 3 {8.10 + idx * 0.28:.4f} 0.65 {note} 0.75 {pan:.2f}")

    cs_audio = render_csound_score(cs_lines, total_dur=dur, sr=SR)

    # 12.0 - 16.0s: FluidSynth `FluidR3_GM.sf2` Concert Grand Piano + Strings + Brass
    fs_events = []
    # Grand Piano (ch 0, prog 0) + Strings (ch 1, prog 48) + Brass (ch 2, prog 61)
    for t_s, ch_notes in [
        (12.05, [50, 57, 62, 66, 69, 73]),  # Dmaj7
        (13.30, [47, 54, 59, 62, 66, 71]),  # Bm7
        (14.55, [54, 58, 61, 66, 70, 73]),  # F# Major
    ]:
        for m in ch_notes:
            fs_events.append((0, 0, t_s, 1.15, m, 98))      # Grand Piano
            fs_events.append((1, 48, t_s, 1.20, m, 76))     # String Ensemble
        for m in ch_notes[:4]:
            fs_events.append((2, 61, t_s, 0.45, m, 88))     # Brass Section stab

    fs_audio = render_fluidsynth_events(fs_events, total_dur=dur, bpm=BPM, sr=SR)

    mix = mb.norm_rms(cs_audio, -13.0) + mb.norm_rms(fs_audio, -13.0)
    mix = apply_pedalboard_master(mix, sr=SR)
    out_path = os.path.join(mb.ART_DIR, "awesome_synths_showcase.mp3")
    sf.write(out_path, mix, SR, format="MP3", compression_level=0.8)
    print(f"Saved Awesome-Synths Showcase: {out_path} ({dur:.1f}s)")
    return out_path


def main():
    t0 = time.time()
    print("0. Rendering solo Csound + FluidSynth + Pedalboard Engine Showcase...")
    render_engines_showcase()

    print(f"\n1. Calibrating & stretching real MAYDAY stems to {BPM:.1f} BPM...")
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
    print(f"   Stems ready in {time.time() - t0:.1f}s (WSOLA trim={wsola_ms:+.2f} ms -> residual={res_err:+.2f} ms)")

    hp_keys = butter(2, 210, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])

    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    air_vox = butter(2, 4200, btype="highpass", fs=SR, output="sos")
    for ch in (0, 1):
        vox_bus[:, ch] = sosfiltfilt(hp_vox, vox_bus[:, ch])
        vox_bus[:, ch] += 0.22 * sosfiltfilt(air_vox, vox_bus[:, ch])

    # 2. Build Csound score (bass, brass lead, waveguide pluck, analog pad) + FluidSynth MIDI events!
    print("2. Generating Csound 6.18 & FluidSynth FluidR3_GM scores...")
    kick = mb.synth_melbourne_kick(0.30)
    clap = mb.synth_club_clap(0.19)
    snare_b = mb.synth_snare_build(0.14)
    hat_c = patch_metallic_909_hat(0.048, open_hat=False, rng=rng)
    hat_o = patch_metallic_909_hat(0.16, open_hat=True, rng=rng)

    bass_roots = [38, 35, 42, 42]  # D2, B1, F#2, F#2
    pad_chords = [
        [50, 57, 61, 66],  # Dmaj7
        [47, 54, 57, 62],  # Bm7
        [54, 58, 61, 66],  # F# Major
        [54, 58, 61, 66],  # F# Major
    ]
    piano_chords = [
        [50, 62, 66, 69, 73],  # Dmaj7
        [47, 59, 62, 66, 71],  # Bm7
        [54, 61, 66, 70, 73],  # F# Major
        [54, 61, 66, 70, 73],  # F# Major
    ]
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

    cs_bass_lines = []
    cs_synth_lines = []
    fs_events = []  # (ch, prog, t_start, dur, note, vel)
    pre_drop_bars = [23, 55]

    for dst_b, _, nb, sec in mb.ARRANGEMENT:
        for local_b in range(nb):
            bar = dst_b + local_b
            t_bar = bar * BAR
            b0 = int(round(t_bar * SR))
            c_idx = bar % 4
            root = bass_roots[c_idx]

            if sec == "intro":
                # FluidSynth Grand Piano chords + Csound waveguide pluck arpeggios!
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BAR * 0.92, m, 86))
                for k in range(8):
                    pan = 0.25 if k % 2 == 0 else 0.75
                    cs_synth_lines.append(f"i 3 {t_bar + k * 2 * STEP:.4f} 0.45 {pluck_arps[c_idx][k]} 0.42 {pan:.2f}")
                if local_b >= 4:
                    for beat in range(4):
                        bt = b0 + int(round(beat * BEAT * SR))
                        off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                        mb.add_stereo(drums_bus, kick, bt, gain=0.80)
                        mb.add_stereo(drums_bus, hat_o, off_t, gain=0.38)
                        cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.46:.4f} {root} 0.55 2600")

            elif sec in ("hook_1", "hook_2"):
                is_build = (sec == "hook_1" and local_b >= 12) or (sec == "hook_2" and local_b >= 4)
                is_last = (bar in pre_drop_bars)
                # FluidSynth Grand Piano + String Ensemble + Csound analog PWM pad!
                dur_ch = BAR * 0.72 if is_last else BAR * 0.94
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BEAT * 1.8, m, 88))
                    if not is_last:
                        fs_events.append((0, 0, t_bar + 2 * BEAT, BEAT * 1.8, m, 76))
                for m in pad_chords[c_idx]:
                    fs_events.append((1, 48, t_bar, dur_ch, m, 68))   # FluidSynth Strings
                    cs_synth_lines.append(f"i 4 {t_bar:.4f} {dur_ch:.4f} {m} 0.22")

                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    if not is_build:
                        mb.add_stereo(drums_bus, kick, bt, gain=0.88)
                        if beat in (1, 3):
                            mb.add_stereo(drums_bus, clap, bt, gain=0.66)
                        mb.add_stereo(drums_bus, hat_c, off_t, gain=0.42)
                        cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.46:.4f} {root} 0.68 3000")

                if is_build:
                    b_idx = (local_b - 12) if sec == "hook_1" else (local_b - 4)
                    prog = b_idx / 4.0
                    div = 4 if b_idx == 0 else (8 if b_idx == 1 else (16 if b_idx == 2 else 32))
                    for k in range(div):
                        if is_last and k >= int(div * 0.75):
                            continue
                        st = b0 + int(round((k / div) * BAR * SR))
                        mb.add_stereo(drums_bus, snare_b, st, gain=0.36 + 0.52 * prog)
                    if b_idx == 0:
                        n_r = int(round(3.75 * BAR * SR))
                        t_r = np.linspace(0.0, 1.0, n_r)
                        f_sw = 185.0 * (2.0 ** (t_r * 3.0))
                        saw_r = 2.0 * ((np.cumsum(f_sw) / SR) % 1.0) - 1.0
                        wn = sosfiltfilt(butter(2, [1100, 9500], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                        mb.add_stereo(fx_bus, ((saw_r * 0.16 + wn * 0.24) * (t_r ** 1.8)).astype(np.float32), b0, gain=0.85)

                if is_last:
                    # Pre-drop Csound brass stab + FluidSynth orchestral brass hit!
                    t_stab = t_bar + 3.25 * BEAT
                    cs_synth_lines.append(f"i 2 {t_stab:.4f} {STEP * 1.6:.4f} 78 0.85 73")
                    for m in pad_chords[c_idx]:
                        fs_events.append((2, 61, t_stab, STEP * 1.5, m + 12, 108))
                    mb.add_stereo(drums_bus, clap, int(round(t_stab * SR)), gain=0.85)

            elif sec in ("drop_1", "final_drop"):
                energy = 1.05 if sec == "final_drop" else 0.96
                # Csound analog pad + FluidSynth Brass Section downbeat stabs!
                for m in pad_chords[c_idx]:
                    cs_synth_lines.append(f"i 4 {t_bar:.4f} {BAR * 0.92:.4f} {m} {0.16 * energy:.3f}")
                    fs_events.append((2, 61, t_bar, BEAT * 0.65, m + 12, int(86 * min(1.0, energy))))
                # Csound waveguide off-beat counter sparkles
                for k in (1, 3, 5, 7):
                    pan = 0.22 if k in (1, 5) else 0.78
                    cs_synth_lines.append(f"i 3 {t_bar + k * 2 * STEP:.4f} 0.36 {pluck_arps[c_idx][k]} {0.30 * energy:.3f} {pan:.2f}")

                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    mb.add_stereo(drums_bus, kick, bt, gain=1.05 * energy)
                    if beat in (1, 3):
                        mb.add_stereo(drums_bus, clap, bt, gain=0.88 * energy)
                    mb.add_stereo(drums_bus, hat_o, off_t, gain=0.58 * energy, pan=0.25 if beat % 2 == 0 else -0.25)
                    mb.add_stereo(drums_bus, hat_c, bt + int(round(STEP * SR)), gain=0.24 * energy, pan=-0.35)
                    mb.add_stereo(drums_bus, hat_c, bt + int(round(3 * STEP * SR)), gain=0.28 * energy, pan=0.35)

                    # Csound 24dB/oct Moog Ladder off-beat Melbourne Bounce bass!
                    note_b = root + (12 if (sec == "final_drop" and beat == 3) else (7 if (c_idx == 3 and beat == 3) else 0))
                    cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.48:.4f} {note_b} {0.92 * energy:.3f} {int(3800 * energy)}")

                if c_idx == 3:
                    cs_bass_lines.append(f"i 1 {t_bar + 15 * STEP:.4f} {STEP * 0.92:.4f} {root + 12} {0.82 * energy:.3f} 4200")

                # Csound 7-Voice ZDF-Ladder Supersaw Brass Lead!
                for st_idx, m_note, d_steps, g_from in lead_patterns[c_idx]:
                    cs_synth_lines.append(f"i 2 {t_bar + st_idx * STEP:.4f} {d_steps * STEP:.4f} {m_note} {0.62 * energy:.3f} {g_from}")

            elif sec == "breakdown":
                # Lush FluidSynth Grand Piano + String Ensemble + Csound Waveguide Pluck!
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BAR * 0.95, m, 92))
                for m in pad_chords[c_idx]:
                    fs_events.append((1, 48, t_bar, BAR * 0.96, m, 84))
                    cs_synth_lines.append(f"i 4 {t_bar:.4f} {BAR * 0.95:.4f} {m} 0.24")
                for k in range(8):
                    pan = 0.25 if k % 2 == 0 else 0.75
                    cs_synth_lines.append(f"i 3 {t_bar + k * 2 * STEP:.4f} 0.48 {pluck_arps[c_idx][k]} 0.42 {pan:.2f}")
                if local_b >= 4:
                    prog = (local_b - 4) / 4.0
                    div = 4 if local_b < 6 else 8
                    for k in range(div):
                        st = b0 + int(round((k / div) * BAR * SR))
                        mb.add_stereo(drums_bus, snare_b, st, gain=0.22 + 0.36 * prog)

            elif sec == "outro":
                fade_o = max(0.15, 1.0 - (local_b / 4.0))
                for m in piano_chords[c_idx]:
                    fs_events.append((0, 0, t_bar, BAR * 0.92, m, int(80 * fade_o)))
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    mb.add_stereo(drums_bus, kick, bt, gain=0.75 * fade_o)
                    mb.add_stereo(drums_bus, hat_o, off_t, gain=0.38 * fade_o)
                    cs_bass_lines.append(f"i 1 {t_bar + (beat + 0.5) * BEAT:.4f} {BEAT * 0.44:.4f} {root} {0.60 * fade_o:.3f} 2600")

    print("3. Rendering Csound 6.18 buses (Moog bass + ZDF brass/pluck/pad/reverbsc)...")
    t_cs = time.time()
    cs_bass_bus = render_csound_score(cs_bass_lines, total_dur=TOTAL_DUR, sr=SR)
    cs_synth_bus = render_csound_score(cs_synth_lines, total_dur=TOTAL_DUR, sr=SR)
    print(f"   Csound rendered in {time.time() - t_cs:.1f}s")

    print("4. Rendering FluidSynth FluidR3_GM.sf2 bus (Grand Piano, Strings, Brass)...")
    t_fs = time.time()
    fs_bus = render_fluidsynth_events(fs_events, total_dur=TOTAL_DUR, bpm=BPM, sr=SR)
    hp_fs = butter(2, 160, btype="highpass", fs=SR, output="sos")
    fs_bus[:, 0] = sosfiltfilt(hp_fs, fs_bus[:, 0])
    fs_bus[:, 1] = sosfiltfilt(hp_fs, fs_bus[:, 1])
    print(f"   FluidSynth rendered in {time.time() - t_fs:.1f}s")

    # Clean 1-beat dead-air pre-drop silence cuts before Drop 1 & Final Drop
    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil1 = int(round((pb * BAR + 3.25 * BEAT) * SR))
        for bus in (stems_bus, vox_bus, cs_bass_bus, cs_synth_bus, fs_bus, drums_bus):
            bus[sil0:sil1] = 0.0
        # Keep the stab at 3.25, silence stems/vox cleanly through beat 4
        sil_end = int(round((pb + 1) * BAR * SR))
        stems_bus[sil0:sil_end] = 0.0
        vox_bus[sil0:sil_end] = 0.0

    # Sidechain pumping on stems, Csound synths & FluidSynth bus during kick sections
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

    stems_bus *= (0.35 + 0.65 * sc_env)[:, None]
    cs_synth_bus *= (0.28 + 0.72 * sc_env)[:, None]
    fs_bus *= (0.32 + 0.68 * sc_env)[:, None]

    # 5. Mix buses and run Spotify Pedalboard C++ Studio Mastering!
    print("5. Mixing & running Spotify Pedalboard C++ mastering chain...")
    mix = (
        mb.norm_rms(drums_bus, -11.4)
        + mb.norm_rms(cs_bass_bus, -11.4)
        + mb.norm_rms(stems_bus, -13.2)
        + mb.norm_rms(vox_bus, -12.0)
        + mb.norm_rms(cs_synth_bus, -13.0)
        + mb.norm_rms(fs_bus, -13.6)
        + mb.norm_rms(fx_bus, -19.5)
    )

    fade_start = int(round(70.0 * BAR * SR))
    mix[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    mix = mb.norm_rms(mix, -10.5)
    mix = apply_pedalboard_master(mix, sr=SR)

    out_mp3 = os.path.join(mb.ART_DIR, "mayday_awesome_synths_128bpm.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    mono = mix[:fade_start].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved Awesome-Synths MAYDAY Remix: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance:")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
