"""
"PANELKA (BLOK 7)" — 142 BPM, A Minor (Soviet Post-Punk / Coldwave / Doomerwave)
================================================================================
Pure instrumental Soviet Post-Punk in the style of Molchat Doma, Kino, and Ploho:
  - Cold 1980s LinnDrum / TR-707 style drum machine with gated-plate Beat-2/4 snare,
    driving 1/8th metallic hats, and vintage 80s tom fills
  - Relentless driving 8th-note chorused post-punk picked bass (`FluidR3_GM.sf2` Prog 34)
    in melancholic A Minor (`Am -> F -> C -> G` & `Dm -> Am -> F -> E7`)
  - Haunting JC-120 chorus + cold hall-reverb post-punk lead guitar (`FluidR3_GM.sf2` Prog 27)
  - Real Vital (`vitalium.vst3`) bleak Soviet string-machine pad & icy Molchat Doma synth lead
  - Subtle Svema cassette tape warmth + 6-Stage Real Linux VST3 Master (-8.0 LUFS)
  - Automatically exports a Blender-style `ChainGraph` interactive node viewer with
    click-to-probe audio taps on every instrument bus!

Structure (64 bars @ 142 BPM = 108.17s / 1:48):
  0-8 Cold Drum & Bass Intro -> 8-24 Verse 1 (Haunting Guitar Riff) ->
  24-40 Chorus 1 (Icy Soviet Synth Lead + Full Wall) -> 40-48 Bleak Pad & Guitar Bridge ->
  48-60 Final Chorus (Max Coldwave Lift) -> 60-64 Cassette Fade Outro
"""

import os
import subprocess
import sys
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO_SRC = os.path.join(REPO_ROOT, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.graph import ChainGraph
from ai_song_remixer.mastering import (
    _run_vst3,
    master_track_vst3,
    process_hall_fx_vst3,
)
from ai_song_remixer.synth import patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO_ROOT, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

OUT_DIR = os.environ.get("AI_REMIXER_OUT_DIR", os.path.join(REPO_ROOT, "output"))
TAP_DIR = os.path.join(OUT_DIR, "scratch", "postpunk_taps")
os.makedirs(TAP_DIR, exist_ok=True)

SR = 44100
BPM = 142.0
BEAT = 60.0 / BPM           # 0.422535 s
BAR = BEAT * 4.0            # 1.690141 s
STEP = BEAT / 4.0           # 0.105634 s (1/16th note)
EIGHTH = BEAT / 2.0         # 0.211268 s (1/8th note)
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 108.17 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1988)


def add_stereo(buf: np.ndarray, sig: np.ndarray, t_sec: float, gain: float = 1.0, pan: float = 0.0):
    i0 = int(round(t_sec * SR))
    if i0 >= len(buf) or len(sig) == 0:
        return
    if sig.ndim == 1:
        gL = np.cos((pan + 1.0) * np.pi / 4.0) * gain
        gR = np.sin((pan + 1.0) * np.pi / 4.0) * gain
        st = np.stack([sig * gL, sig * gR], axis=1)
    else:
        st = sig * gain
    i1 = min(len(buf), i0 + len(st))
    if i0 < 0:
        st = st[-i0:]
        i0 = 0
        i1 = min(len(buf), len(st))
    if i1 > i0:
        buf[i0:i1] += st[: i1 - i0]


def synth_linn_kick(dur: float = 0.22) -> np.ndarray:
    """Cold, punchy 1980s LinnDrum / TR-707 post-punk drum machine kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 58.0 + 135.0 * np.exp(-t / 0.014)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.078)
    click = np.sin(2.0 * np.pi * 1750.0 * t) * np.exp(-t / 0.003) * 0.42
    k = np.tanh((body + click) * 2.1).astype(np.float32)
    lp = butter(2, 5200.0, btype="low", fs=SR, output="sos")
    return sosfilt(lp, k).astype(np.float32)


def synth_707_snare(dur: float = 0.26) -> np.ndarray:
    """Cold, metallic 1980s TR-707 / LinnDrum post-punk snare (ready for gated plate reverb!)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (210.0 + 90.0 * np.exp(-t / 0.010)) * t) * np.exp(-t / 0.042)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [950.0, 8800.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / 0.088)
    sig = np.tanh((0.55 * tone + 1.05 * snap) * 2.0).astype(np.float32)
    return sig


def synth_80s_tom(f_start: float = 195.0, f_end: float = 105.0, dur: float = 0.28) -> np.ndarray:
    """Classic 80s coldwave electronic tom fill."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = f_end + (f_start - f_end) * np.exp(-t / 0.045)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    return (np.tanh(np.sin(phase) * 1.9) * np.exp(-t / 0.11)).astype(np.float32)


def make_svema_tape_hiss(n_samples: int) -> np.ndarray:
    """Subtle late-80s Soviet Svema cassette tape hiss bed."""
    w = rng.standard_normal((n_samples, 2)).astype(np.float32)
    bp = butter(2, [550.0, 6200.0], btype="bandpass", fs=SR, output="sos")
    return (sosfilt(bp, w, axis=0) * 0.0085).astype(np.float32)


def save_mp3_tap(audio: np.ndarray, name: str, out_dir: str = TAP_DIR, bitrate: str = "160k") -> str:
    wav_p = os.path.join(TAP_DIR, f"{name}.wav")
    mp3_p = os.path.join(out_dir, f"{name}.mp3")
    sig = np.clip(np.nan_to_num(audio), -0.99, 0.99).astype(np.float32)
    sf.write(wav_p, sig, SR, subtype="PCM_16")
    subprocess.run(["ffmpeg", "-y", "-i", wav_p, "-b:a", bitrate, mp3_p, "-loglevel", "error"], check=True)
    return mp3_p


def main():
    t0 = time.time()
    print(f"=== Rendering PANELKA (BLOK 7) — 142 BPM, A Minor Soviet Post-Punk ({N_BARS} bars / {TOTAL_DUR:.1f}s) ===")

    # 1. Cold 1980s LinnDrum / TR-707 Drum Machine + Gated-Plate Beat-2/4 Snare
    print("1/5 Programming 142 BPM LinnDrum / TR-707 drums & gated-plate snare...")
    drums_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    snare_only = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_h = synth_linn_kick()
    snare_h = synth_707_snare()
    tom_hi = synth_80s_tom(220.0, 125.0)
    tom_mid = synth_80s_tom(165.0, 95.0)
    tom_lo = synth_80s_tom(125.0, 72.0)

    for bar in range(N_BARS):
        bt = bar * BAR
        is_intro = 0 <= bar < 8
        is_verse = 8 <= bar < 24
        is_chorus1 = 24 <= bar < 40
        is_bridge = 40 <= bar < 48
        is_chorus2 = 48 <= bar < 60
        is_outro = 60 <= bar < 64

        if is_outro:
            # Sparse cold kick/hat fade in outro
            if bar < 62:
                add_stereo(drums_dry, kick_h, bt, gain=0.82)
                for e in range(8):
                    h = patch_metallic_909_hat(dur=0.042, open_hat=False)
                    add_stereo(drums_dry, h, bt + e * EIGHTH, gain=0.22, pan=0.14)
            continue

        # Classic Post-Punk motorik kick pattern (Beat 1, 2.5, 3; driving 4x4 + 2.5 on Chorus!)
        if is_bridge:
            k_steps = [0, 8]
        elif is_chorus1 or is_chorus2:
            k_steps = [0, 4, 8, 10, 12] if (bar % 2 == 1) else [0, 6, 8, 12]
        else:
            k_steps = [0, 6, 8] if (bar % 2 == 0) else [0, 6, 8, 14]

        for ks in k_steps:
            tk = bt + ks * STEP
            add_stereo(drums_dry, kick_h, tk, gain=1.05 if (is_chorus1 or is_chorus2) else 0.96)
            kick_env_hits.append(tk)

        # Beat-2 & Beat-4 Cold 80s Snare (enters bar 4 of intro!)
        if not (is_intro and bar < 4) and not (is_bridge and bar < 44):
            add_stereo(snare_only, snare_h, bt + 1.0 * BEAT, gain=1.05)
            add_stereo(snare_only, snare_h, bt + 3.0 * BEAT, gain=1.08)

        # Relentless 8th-note cold drum-machine hi-hat
        for e in range(8):
            th = bt + e * EIGHTH
            is_open = (e == 7) and (is_chorus1 or is_chorus2) and (bar % 2 == 1)
            h = patch_metallic_909_hat(dur=0.14 if is_open else 0.042, open_hat=is_open)
            add_stereo(drums_dry, h, th, gain=0.36 if (e % 2 == 0) else 0.24, pan=0.18)

        # Iconic 1980s coldwave tom fills at 8-bar section boundaries!
        if bar in (7, 23, 39, 47):
            add_stereo(snare_only, tom_hi,  bt + 10 * STEP, gain=0.88, pan=-0.25)
            add_stereo(snare_only, tom_mid, bt + 12 * STEP, gain=0.92, pan=0.0)
            add_stereo(snare_only, tom_lo,  bt + 14 * STEP, gain=0.98, pan=+0.25)

    # Cold 80s Gated-Plate Reverb on Snare & Toms!
    snare_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        snare_only,
        SR,
        {"dry_level": 82.0, "early_level": 18.0, "late_level": 34.0, "decay_s": 1.25, "low_cut_hz": 200.0, "high_cut_hz": 7200.0},
    )
    drums_bus = mb.norm_rms(np.nan_to_num(drums_dry + snare_wet), -10.4)

    # 2. Driving 8th-Note Chorused Post-Punk Bass & Jangly JC-120 Lead Guitar (FluidSynth!)
    print("2/5 Rendering driving 8th-note chorused post-punk bass & haunting JC-120 lead guitar...")
    # Verse: Am -> F -> C -> G | Chorus: Dm -> Am -> F -> E7
    verse_roots = [33, 29, 36, 31]   # A1, F1, C2, G1
    chorus_roots = [38, 33, 29, 28]  # D2, A1, F1, E1

    bass_events = []    # Program 34: Electric Bass (pick)
    guitar_events = []  # Program 27: Electric Guitar (clean)

    # Haunting Kino / Molchat Doma melancholic guitar melody (A Minor: A4=69, B4=71, C5=72, D5=74, E5=76, F5=77, G4=67, G#4=68)
    gtr_verse_4bar = [
        [(0, 76, 2.0), (2, 72, 1.5), (4, 71, 2.0), (6, 69, 2.0), (8, 76, 2.0), (10, 72, 1.5), (12, 71, 2.0), (14, 69, 2.0)],
        [(0, 76, 2.0), (2, 77, 1.5), (4, 76, 2.0), (6, 74, 2.0), (8, 72, 2.0), (10, 74, 1.5), (12, 72, 2.0), (14, 69, 2.0)],
        [(0, 72, 2.0), (2, 71, 1.5), (4, 69, 2.0), (6, 67, 2.0), (8, 72, 2.0), (10, 71, 1.5), (12, 69, 2.0), (14, 67, 2.0)],
        [(0, 71, 2.0), (2, 74, 1.5), (4, 71, 2.0), (6, 67, 2.0), (8, 71, 2.0), (10, 74, 1.5), (12, 76, 3.5)],
    ]
    gtr_chorus_4bar = [
        [(0, 74, 2.0), (2, 77, 1.5), (4, 81, 2.0), (6, 77, 2.0), (8, 74, 2.0), (10, 77, 1.5), (12, 76, 2.0), (14, 74, 2.0)],
        [(0, 76, 2.0), (2, 72, 1.5), (4, 69, 2.0), (6, 72, 2.0), (8, 76, 2.0), (10, 72, 1.5), (12, 71, 2.0), (14, 69, 2.0)],
        [(0, 77, 2.0), (2, 76, 1.5), (4, 72, 2.0), (6, 69, 2.0), (8, 77, 2.0), (10, 76, 1.5), (12, 72, 2.0), (14, 71, 2.0)],
        [(0, 76, 2.0), (2, 71, 1.5), (4, 68, 2.0), (6, 71, 2.0), (8, 76, 2.0), (10, 79, 1.5), (12, 76, 3.5)],
    ]

    for bar in range(N_BARS):
        bt = bar * BAR
        is_chorus = (24 <= bar < 40) or (48 <= bar < 60)
        is_bridge = 40 <= bar < 48
        is_outro = 60 <= bar < 64
        root = chorus_roots[bar % 4] if is_chorus else verse_roots[bar % 4]

        # Driving 8th-note Peter Hook / Molchat Doma picked bass!
        if not is_outro or bar < 62:
            for e in range(8):
                # Classic octave jump on offbeat 5th eighth & final passing tone
                n_b = root + 12 if (e == 5) else (root + 7 if (e == 7 and bar % 2 == 1) else root)
                vel = 104 if (e % 2 == 0) else 88
                if is_bridge and e % 2 == 1:
                    continue
                bass_events.append((0, 34, bt + e * EIGHTH, EIGHTH * 0.88, n_b + 12, vel))

        # Jangly Post-Punk Clean Lead Guitar (enters bar 8!)
        if bar >= 8 and not (is_outro and bar >= 62):
            riff = gtr_chorus_4bar[bar % 4] if is_chorus else gtr_verse_4bar[bar % 4]
            for st, nm, d_st in riff:
                guitar_events.append((1, 27, bt + st * STEP, d_st * STEP * 1.15, nm, 94 if is_chorus else 84))

    bass_raw = render_fluidsynth_events(bass_events, TOTAL_DUR, bpm=BPM, sr=SR)
    # Classic thick post-punk chorused picked bass + warm grit!
    bass_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=45.0),
        pb.PeakFilter(cutoff_frequency_hz=850.0, gain_db=2.8, q=1.0),
        pb.Distortion(drive_db=5.5),
        pb.Chorus(rate_hz=1.2, depth=0.35, mix=0.38),
        pb.LowpassFilter(cutoff_frequency_hz=3600.0),
    ])(bass_raw.T, SR).T.astype(np.float32)
    bass_bus = mb.norm_rms(np.nan_to_num(bass_fx), -10.8)

    gtr_raw = render_fluidsynth_events(guitar_events, TOTAL_DUR, bpm=BPM, sr=SR)
    # Iconic Roland JC-120 Heavy Stereo Chorus + Cold Dotted-8th Delay + Concrete Hall Reverb!
    gtr_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=220.0),
        pb.PeakFilter(cutoff_frequency_hz=2400.0, gain_db=2.5, q=1.0),
        pb.Distortion(drive_db=3.5),
        pb.Chorus(rate_hz=1.65, depth=0.48, mix=0.55),
    ])(gtr_raw.T, SR).T.astype(np.float32)
    gtr_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        gtr_fx,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.34, "dry_wet": 0.28},
    )
    gtr_wet = process_hall_fx_vst3(gtr_wet, SR, wet_pct=42.0)
    gtr_bus = mb.norm_rms(np.nan_to_num(gtr_wet), -13.2)

    # 3. Real Vital (vitalium.vst3) Bleak Soviet String-Machine Pad & Icy Molchat Doma Synth Lead
    print("3/5 Rendering Real Vital (vitalium.vst3) Soviet string-machine pad & icy coldwave lead...")
    verse_chords = [
        [45, 48, 52, 57],  # Am
        [41, 45, 48, 53],  # F
        [48, 52, 55, 60],  # C
        [43, 47, 50, 55],  # G
    ]
    chorus_chords = [
        [50, 53, 57, 62],  # Dm
        [45, 48, 52, 57],  # Am
        [41, 45, 48, 53],  # F
        [40, 44, 47, 52],  # E
    ]
    # Iconic icy Molchat Doma / Sudno-style synth lead hook in Choruses!
    synth_lead_4bar = [
        [(0, 81, 3.0), (4, 77, 2.0), (6, 74, 2.0), (8, 76, 3.0), (12, 77, 4.0)],
        [(0, 76, 3.0), (4, 72, 2.0), (6, 69, 2.0), (8, 71, 3.0), (12, 72, 4.0)],
        [(0, 77, 3.0), (4, 76, 2.0), (6, 72, 2.0), (8, 74, 3.0), (12, 76, 4.0)],
        [(0, 76, 4.0), (4, 71, 4.0), (8, 68, 4.0), (12, 71, 4.0)],
    ]

    pad_notes = []
    lead_notes = []
    for bar in range(N_BARS):
        bt = bar * BAR
        is_chorus = (24 <= bar < 40) or (48 <= bar < 60)
        ch = chorus_chords[bar % 4] if is_chorus else verse_chords[bar % 4]
        if bar >= 4:
            for nm in ch:
                pad_notes.append((bt, BAR * 0.96, nm + 12, 82 if is_chorus else 70))
        if is_chorus:
            for st, nm, d_st in synth_lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.92, nm, 92))

    pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    lp_pad = butter(3, 1450.0, btype="low", fs=SR, output="sos")
    pad_dark = sosfiltfilt(lp_pad, pad_raw, axis=0).astype(np.float32)
    pad_bus = process_hall_fx_vst3(pad_dark, SR, wet_pct=44.0)
    pad_bus = mb.norm_rms(np.nan_to_num(pad_bus), -17.8)

    lead_raw = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, sr=SR)
    lead_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=320.0),
        pb.LowpassFilter(cutoff_frequency_hz=6400.0),
        pb.Chorus(rate_hz=1.4, depth=0.35, mix=0.40),
    ])(lead_raw.T, SR).T.astype(np.float32)
    lead_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        lead_fx,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.36, "dry_wet": 0.30},
    )
    lead_wet = process_hall_fx_vst3(lead_wet, SR, wet_pct=38.0)
    lead_bus = mb.norm_rms(np.nan_to_num(lead_wet), -14.8)

    # 4. Gentle Post-Punk Mix, Svema Cassette Warmth & 6-Stage VST3 Master (-8.0 LUFS)
    print("4/5 Mixing stems with Svema cassette warmth & running 6-Stage VST3 Master (-8.0 LUFS)...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.115 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.8, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    bass_sc = bass_bus * (0.52 + 0.48 * sc_env)[:, np.newaxis]
    pad_sc = pad_bus * (0.65 + 0.35 * sc_env)[:, np.newaxis]
    tape_hiss = make_svema_tape_hiss(TOTAL_LEN)

    mix = drums_bus + bass_sc * 1.08 + gtr_bus * 1.06 + pad_sc + lead_bus * 1.02 + tape_hiss

    # Warm vintage Soviet cassette high-end rolloff (11.5 kHz)
    lp_tape = butter(2, 11500.0, btype="low", fs=SR, output="sos")
    mix = sosfiltfilt(lp_tape, mix, axis=0).astype(np.float32)

    # Smooth 3.5s melancholic fade-out
    f_end = int(3.5 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.clip(np.nan_to_num(mix), -1.5, 1.5).astype(np.float32)

    mastered, report = master_track_vst3(mix, SR, target_lufs=-8.0, ceiling_db=-1.0)
    mastered = np.clip(np.nan_to_num(mastered), -0.99, 0.99).astype(np.float32)

    out_mp3 = save_mp3_tap(mastered, "panelka_soviet_postpunk_142bpm", out_dir=OUT_DIR, bitrate="320k")

    # 5. Export Stem Taps (first 40s preview taps for lightweight inline viewer) & Blender Node Graph!
    print("5/5 Exporting stem taps & compiling Blender-style ChainGraph node viewer...")
    n_prev = int(42.0 * SR)
    tap_drums = save_mp3_tap(drums_bus[:n_prev], "tap_pp_drums", bitrate="112k")
    tap_bass  = save_mp3_tap(bass_bus[:n_prev],  "tap_pp_bass",  bitrate="112k")
    tap_gtr   = save_mp3_tap(gtr_bus[:n_prev],   "tap_pp_gtr",   bitrate="112k")
    tap_synth = save_mp3_tap(mb.norm_rms(pad_bus[:n_prev] + lead_bus[:n_prev], -13.5), "tap_pp_synth", bitrate="112k")

    g = ChainGraph(
        title="PANELKA (BLOK 7) — 142 BPM Soviet Post-Punk / Coldwave",
        subtitle="A Minor (Am -> F -> C -> G / Dm -> Am -> F -> E7) · Click 🎧 Probe on any node to solo that instrument bus",
    )
    g.add_node(
        "drums", "instrument", "LinnDrum / TR-707", "DSP + Plate", x=20, y=15,
        params={"bpm": "142", "snare": "Gated Plate 1.25s", "fills": "80s Cold Toms"},
        outputs=[("audio", "Drums", "audio"), ("sc", "Kick SC", "sidechain")],
        tap_audio_path=tap_drums,
    )
    g.add_node(
        "bass", "instrument", "Post-Punk Pick Bass", "FluidSynth P34", x=20, y=175,
        params={"pattern": "Driving 8ths", "fx": "Drive + Chorus 38%"},
        outputs=[("audio", "Bass", "audio")],
        tap_audio_path=tap_bass,
    )
    g.add_node(
        "guitar", "instrument", "JC-120 Lead Guitar", "FluidSynth P27", x=20, y=335,
        params={"chorus": "48% Stereo", "delay": "ZamDelay 3/16", "hall": "42% Concrete"},
        outputs=[("audio", "Guitar", "audio")],
        tap_audio_path=tap_gtr,
    )
    g.add_node(
        "vital", "instrument", "Soviet Synth & Pad", "Vital VST3 x2", x=310, y=245,
        params={"pad": "LP 1.45k Strings", "lead": "Icy Coldwave Hook"},
        outputs=[("audio", "Synths", "audio")],
        tap_audio_path=tap_synth,
    )
    g.add_node(
        "tape_mix", "mix", "Svema Cassette Mix", "LP 11.5k + Hiss", x=615, y=135,
        params={"hiss": "Svema Tape", "rolloff": "11.5 kHz"},
        inputs=[("d", "Drums", "audio"), ("b", "Bass", "audio"), ("g", "Guitar", "audio"), ("s", "Synths", "audio"), ("sc", "Sidechain", "sidechain")],
        outputs=[("audio", "Pre-Master", "audio")],
    )
    g.add_node(
        "master", "master", "6-Stage VST3 Master", "Zam + Multiband", x=900, y=155,
        params={"lufs": f"{report['after']['lufs']:.1f} LUFS", "crest": f"{report['after']['crest_db']:.1f} dB"},
        inputs=[("audio", "Mix Bus", "audio")],
        outputs=[("audio", "320k MP3", "audio")],
        tap_audio_path=out_mp3,
    )

    g.add_edge("drums", "audio", "tape_mix", "d", "audio")
    g.add_edge("drums", "sc", "tape_mix", "sc", "sidechain")
    g.add_edge("bass", "audio", "tape_mix", "b", "audio")
    g.add_edge("guitar", "audio", "tape_mix", "g", "audio")
    g.add_edge("vital", "audio", "tape_mix", "s", "audio")
    g.add_edge("tape_mix", "audio", "master", "audio", "audio")

    g.add_recipe(
        "full_mix", "Full Track (1:48)", "142 BPM A Minor · Complete Master", f"{report['after']['lufs']:.1f} LUFS",
        active_nodes=["drums", "bass", "guitar", "vital", "tape_mix", "master"],
        master_audio_path=out_mp3,
    )
    g.add_recipe(
        "rhythm_only", "Solo: Drums + Bass", "Probe 707 Drums or Chorused Bass", "Stems",
        active_nodes=["drums", "bass", "tape_mix"],
        master_audio_path=tap_bass,
    )
    g.add_recipe(
        "melody_only", "Solo: Guitar + Synth", "Probe JC-120 Guitar or Vital Synth", "Stems",
        active_nodes=["guitar", "vital", "tape_mix"],
        master_audio_path=tap_gtr,
    )

    out_html = os.path.join(OUT_DIR, "panelka_soviet_postpunk_viewer.html")
    g.render_html(out_html, default_recipe_idx=0)
    print(f"DONE in {time.time() - t0:.1f}s -> {out_mp3}")
    print(f"Viewer -> {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
