"""
"WAFER ALLOCATION (NO DDR5)" — 92 BPM, C Minor (Silicon Trap / Hip-Hop Rap)
===========================================================================
A hard-hitting rap track about the DDR5 RAM shortage caused by HBM2/HBM high-bandwidth
memory eating up wafer starts, cleanroom capacity, and CoWoS/TSV packaging allocation:
  - Bar-locked Kokoro (`am_fenrir`) lead rap verses & double-tracked stereo hook,
    gently time-aligned onto the 92 BPM pocket via Rubberband R3 (`rubberband -3 --formant`)
  - Stereo L/R hype ad-libs (`am_onyx`) with ZamDelay & DragonflyPlateReverb throws
  - Dark C Minor Trap instrumental (`Cm -> Ab -> Fm -> G7`):
    FluidSynth Grand Piano + Real Vital (`vitalium.vst3`) eerie bells & dark pad +
    sub-shaking gliding 808 bass + snappy Beat-2/4 trap snare + 1/16th & 1/32nd hat rolls
  - Dynamic 600 Hz–4.2 kHz vocal-pocket ducking + 6-Stage Real Linux VST3 Master (-7.5 LUFS)

Structure (48 bars @ 92 BPM = 125.22s / 2:05):
  0-4 Intro -> 4-12 Hook 1 -> 12-24 Verse 1 (The Fab Bottleneck) ->
  24-32 Hook 2 -> 32-40 Verse 2 (Margins & AI Clusters) -> 40-48 Final Hook & Outro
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
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_fluidsynth_events
from ai_song_remixer.mastering import (
    _run_vst3,
    master_track_vst3,
    process_hall_fx_vst3,
)
from ai_song_remixer.synth import midi_hz, patch_metallic_909_hat
from ai_song_remixer.vital_engine import render_vital_track

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "ram_rap_samples")
os.makedirs(SAMP_DIR, exist_ok=True)

KOKORO_ONNX = os.path.join(ART_DIR, "scratch", "kokoro-test", "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(ART_DIR, "scratch", "kokoro-test", "voices-v1.0.bin")

SR = 44100
BPM = 92.0
BEAT = 60.0 / BPM           # 0.652174 s
BAR = BEAT * 4.0            # 2.608696 s
STEP = BEAT / 4.0           # 0.163043 s (1/16th note)
N_BARS = 48
TOTAL_DUR = N_BARS * BAR    # 125.22 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(5090)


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


def synth_rap_line(kokoro: Kokoro, tmp_dir: str, idx: int, text: str, target_dur: float, voice: str = "am_fenrir", speed: float = 1.18, pitch_st: float = 0.0, target_db: float = -10.5) -> np.ndarray:
    """Generate a single bar of rap with Kokoro and smoothly lock its duration via Rubberband R3."""
    wav, sr_k = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    wav44 = resample_poly(wav.astype(np.float32), SR, sr_k).astype(np.float32)

    # Trim silence cleanly
    nz = np.where(np.abs(wav44) > 0.012)[0]
    if len(nz) > 200:
        wav44 = wav44[max(0, nz[0] - 400) : min(len(wav44), nz[-1] + 900)]

    cur_dur = len(wav44) / SR
    stretch = float(np.clip(target_dur / max(0.25, cur_dur), 0.78, 1.24))

    p_in = os.path.join(tmp_dir, f"line_{idx}_in.wav")
    p_out = os.path.join(tmp_dir, f"line_{idx}_out.wav")
    sf.write(p_in, wav44, SR)
    cmd = ["rubberband", "-3", "--formant", "-t", f"{stretch:.4f}", "-p", f"{pitch_st:.3f}", "-q", p_in, p_out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    y, _ = sf.read(p_out, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f_in = min(len(y) // 8, int(0.010 * SR))
    f_out = min(len(y) // 6, int(0.035 * SR))
    if f_in > 0:
        y[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        y[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.3
    return mb.norm_rms(np.nan_to_num(y), target_db)


def synth_trap_kick(dur: float = 0.28) -> np.ndarray:
    """Hard-hitting modern trap sub-kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 48.0 + 160.0 * np.exp(-t / 0.019)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.105)
    click = np.sin(2.0 * np.pi * 1850.0 * t) * np.exp(-t / 0.003) * 0.35
    k = np.tanh((body + click) * 2.5).astype(np.float32)
    f_out = int(0.012 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return k


def synth_trap_snare(dur: float = 0.22) -> np.ndarray:
    """Crisp, snappy trap snare/clap hybrid."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (215.0 + 115.0 * np.exp(-t / 0.010)) * t) * np.exp(-t / 0.048)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1100.0, 9600.0], btype="bandpass", fs=SR, output="sos")
    clap = (
        0.55 * np.exp(-t / 0.010)
        + 0.45 * np.exp(-np.maximum(0.0, t - 0.011) / 0.014) * (t >= 0.011)
        + 0.48 * np.exp(-t / 0.080)
    )
    snap = sosfilt(bp, noise).astype(np.float32) * clap
    return np.tanh((0.52 * tone + 1.05 * snap) * 2.1).astype(np.float32)


def synth_trap_808(midi_start: float, midi_end: float, dur: float, drive: float = 2.6) -> np.ndarray:
    """Sub-shaking gliding C Minor trap 808 with warm tube saturation."""
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f0 = midi_hz(midi_start)
    f1 = midi_hz(midi_end)
    g_n = max(1, int(n * 0.25))
    f_c = np.full(n, f1, dtype=np.float32)
    if abs(midi_end - midi_start) > 0.05:
        f_c[:g_n] = np.geomspace(f0, f1, g_n)
    else:
        f_c[:] = f0
    f_c += f0 * 1.6 * np.exp(-t / 0.016)
    phase = 2.0 * np.pi * np.cumsum(f_c) / SR
    raw = np.sin(phase) + 0.16 * np.sin(2.0 * phase)
    sig = np.tanh(raw * drive + 0.08) - 0.07
    lp = butter(3, 320.0, btype="low", fs=SR, output="sos")
    sig = sosfilt(lp, sig).astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    att = max(1, int(0.005 * SR))
    rel = min(n // 4, int(0.040 * SR))
    env[:att] = np.linspace(0.0, 1.0, att)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    env *= np.exp(-t * 0.45)
    return (sig * env).astype(np.float32)


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.72) -> np.ndarray:
    """Carve a dynamic 600 Hz - 4.2 kHz vocal pocket in the piano/pads while rapping."""
    bp = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    mid = sosfiltfilt(bp, bed, axis=0).astype(np.float32)
    rest = bed - mid
    win = int(0.032 * SR)
    sq = vocal_mono.astype(np.float32) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak = max(float(np.percentile(env, 98)), 1e-4)
    norm_env = np.clip(env / peak, 0.0, 1.0)
    duck = (1.0 - depth * norm_env)[:, np.newaxis]
    return (rest + mid * duck).astype(np.float32)


def main():
    t_start = time.time()
    print(f"=== Rendering WAFER ALLOCATION (NO DDR5) — 92 BPM, C Minor ({N_BARS} bars / {TOTAL_DUR:.1f}s) ===")

    # 1. Generate Bar-Locked Rap Vocals + Hook Doubles + Ad-Libs via Kokoro + Rubberband R3
    print("1/5 Synthesizing bar-locked rap vocals & stereo ad-libs (Kokoro + Rubberband R3)...")
    kokoro = Kokoro(KOKORO_ONNX, KOKORO_VOICES)
    tmp_dir = tempfile.mkdtemp(prefix="ram_rap_")

    # (bar_idx, beat_offset, target_dur_beats, text, is_hook, adlib_text_or_None)
    hook_lines = [
        (0, 0.0, 3.6, "H B M two stacked tall on the wafer,", True, "Stacked!"),
        (1, 0.0, 3.6, "All the fab lines booked by the data center paper.", True, "Cash!"),
        (2, 0.0, 3.6, "Tryna buy D D R five, every kit is sold out,", True, "Sold out!"),
        (3, 0.0, 3.6, "Three hundred bucks for thirty two gigs, no doubt.", True, None),
        (4, 0.0, 3.6, "Through silicon vias eating up the whole floor,", True, None),
        (5, 0.0, 3.6, "High bandwidth stacks leaving gamers on the floor.", True, "No RAM!"),
        (6, 0.0, 3.6, "Wafer allocation got the whole market dry,", True, None),
        (7, 0.0, 3.6, "H B M two got the D D R five prices high!", True, "Too high!"),
    ]

    script_bars = [
        # Intro (0-4)
        (0, 0.5, 3.2, "Yeah... check the fab yield... zero D D R five on the shelf.", False, None),
        (2, 0.2, 3.5, "S K Hynix, Samsung, Micron... wafer allocation... let's go!", False, "Let's go!"),
    ]
    # Hook 1 (4-12)
    for off, bo, dur_b, txt, is_h, ad in hook_lines:
        script_bars.append((4 + off, bo, dur_b, txt, is_h, ad))

    # Verse 1 — The Fab Bottleneck (12-24)
    verse1 = [
        (12, "Walk in Micro Center with a brand new board,", None),
        (13, "A M five socket ready, got the C P U scored.", None),
        (14, "Hit the memory aisle and the glass case bare,", None),
        (15, "Just a dusty stick of D D R four sitting there.", "Damn!"),
        (16, "Why the shortage hitting harder than a scalper bot?", None),
        (17, "Cause H B M two took every cleanroom slot!", "Every slot!"),
        (18, "Die size triple what a normal D RAM takes,", None),
        (19, "Four, eight, twelve dies stacked like wedding cakes.", "Stacked up!"),
        (20, "CoWoS packaging backed up for a year,", None),
        (21, "T S V bonding got the yields in fear.", None),
        (22, "Every wafer start going straight to the rack,", None),
        (23, "While my custom P C build getting pushed way back!", "Way back!"),
    ]
    for b, txt, ad in verse1:
        script_bars.append((b, 0.0, 3.6, txt, False, ad))

    # Hook 2 (24-32)
    for off, bo, dur_b, txt, is_h, ad in hook_lines:
        script_bars.append((24 + off, bo, dur_b, txt, is_h, ad))

    # Verse 2 — Margins & AI Clusters (32-40)
    verse2 = [
        (32, "Check the foundry memo, see the margin split,", None),
        (33, "A I accelerators paying ten times a kit.", "Ten times!"),
        (34, "Why stamp consumer DIMMs at a razor thin rate,", None),
        (35, "When hyperscalers buying every single crate?", "Every crate!"),
        (36, "Six thousand megatransfers, C L thirty dreams,", None),
        (37, "Stuck refreshing Newegg while the wallet screams.", "Sold out!"),
        (38, "E U V lithography running day and night,", None),
        (39, "H B M two got the whole supply chain tight!", "Locked up!"),
    ]
    for b, txt, ad in verse2:
        script_bars.append((b, 0.0, 3.6, txt, False, ad))

    # Final Hook (40-46, first 6 bars) + Outro (46-48)
    for off, bo, dur_b, txt, is_h, ad in hook_lines[:6]:
        script_bars.append((40 + off, bo, dur_b, txt, is_h, ad))
    script_bars.append((46, 0.0, 3.5, "Wafer allocation... zero D D R five on the shelf.", False, None))
    script_bars.append((47, 0.2, 3.4, "H B M two took the fab... maybe next quarter.", False, None))

    lead_vox = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    adlib_vox = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    cache_lines = {}

    for idx, (bar, bo, dur_b, txt, is_hook, adlib) in enumerate(script_bars):
        t_pos = bar * BAR + bo * BEAT
        key = (txt, round(dur_b, 2))
        if key not in cache_lines:
            cache_lines[key] = synth_rap_line(kokoro, tmp_dir, idx, txt, dur_b * BEAT, voice="am_fenrir", speed=1.20, pitch_st=-0.5, target_db=-10.0)
        line_sig = cache_lines[key]
        add_stereo(lead_vox, line_sig, t_pos, gain=1.08 if is_hook else 1.0, pan=0.0)

        # Wide stereo double-tracking on Hook!
        if is_hook:
            add_stereo(lead_vox, line_sig, t_pos + 0.016, gain=0.45, pan=-0.42)
            add_stereo(lead_vox, line_sig, t_pos + 0.022, gain=0.45, pan=+0.42)

        # Punchy L/R hype ad-libs on Beat 4.25!
        if adlib:
            ad_key = ("adlib", adlib)
            if ad_key not in cache_lines:
                cache_lines[ad_key] = synth_rap_line(kokoro, tmp_dir, 500 + idx, adlib, BEAT * 0.95, voice="am_onyx", speed=1.18, pitch_st=+1.5, target_db=-11.5)
            pan_ad = -0.52 if (bar % 2 == 0) else +0.52
            add_stereo(adlib_vox, cache_lines[ad_key], bar * BAR + 3.45 * BEAT, gain=0.82, pan=pan_ad)

    # Crisp modern hip-hop lead vocal chain
    lead_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=115.0),
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=3.0, q=1.1),
        pb.HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=1.8),
        pb.Compressor(threshold_db=-17.0, ratio=4.2, attack_ms=3.0, release_ms=55.0),
    ])(lead_vox.T, SR).T.astype(np.float32)
    lead_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        lead_fx,
        SR,
        {"dry_level": 90.0, "early_level": 10.0, "late_level": 14.0, "decay_s": 0.95, "low_cut_hz": 200.0, "high_cut_hz": 6200.0},
    )

    # Telephone/delay throw FX on hype ad-libs
    ad_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=380.0),
        pb.LowpassFilter(cutoff_frequency_hz=4600.0),
        pb.Distortion(drive_db=5.5),
    ])(adlib_vox.T, SR).T.astype(np.float32)
    ad_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        ad_fx,
        SR,
        {"time_ms": float(BEAT * 0.5 * 1000.0), "feedback": 0.36, "dry_wet": 0.35},
    )
    ad_wet = process_hall_fx_vst3(ad_wet, SR, wet_pct=34.0)

    vox_bus = mb.norm_rms(np.nan_to_num(lead_wet + ad_wet * 0.55), -9.6)

    # 2. Dark C Minor Trap Piano & Real Vital (vitalium.vst3) Bells + Pad
    print("2/5 Rendering FluidSynth dark minor piano & Real Vital (vitalium.vst3) bells/pad...")
    # Cm -> Ab -> Fm -> G7
    chords_4bar = [
        [48, 51, 55, 60],  # Cm
        [44, 48, 51, 56],  # Ab
        [41, 44, 48, 53],  # Fm
        [43, 47, 50, 55],  # G
    ]
    bass_roots = [36, 32, 29, 31]  # C2, Ab1, F1, G1 -> shifted down to sub octave C1=24..36

    piano_events = []
    bell_notes = []
    pad_notes = []

    # Haunting trap piano motif (step_in_bar, midi)
    piano_motif = [
        [(0, 60), (3, 63), (6, 67), (8, 63), (12, 60), (14, 62)],
        [(0, 56), (3, 60), (6, 63), (8, 60), (12, 56), (14, 58)],
        [(0, 53), (3, 56), (6, 60), (8, 56), (12, 53), (14, 55)],
        [(0, 55), (3, 59), (6, 62), (8, 65), (12, 62), (14, 59)],
    ]

    for bar in range(N_BARS):
        bt = bar * BAR
        ch = chords_4bar[bar % 4]
        # Dark minor piano chords + haunting top motif
        for nm in ch:
            piano_events.append((0, 0, bt, BAR * 0.94, nm, 76))
        for st, nm in piano_motif[bar % 4]:
            piano_events.append((0, 0, bt + st * STEP, STEP * 2.2, nm + 12, 72))

        # Eerie Vital bells on Intro, Hooks, & Outro
        if (0 <= bar < 12) or (24 <= bar < 32) or (40 <= bar < 48):
            for st, nm in piano_motif[bar % 4][::2]:
                bell_notes.append((bt + st * STEP, STEP * 3.0, nm + 24, 72))

        # Dark menacing Vital pad during Hooks & second half of Verses
        if (4 <= bar < 12) or (18 <= bar < 32) or (36 <= bar < 46):
            for nm in ch:
                pad_notes.append((bt, BAR * 0.96, nm, 80))

    piano_raw = render_fluidsynth_events(piano_events, TOTAL_DUR, bpm=BPM, sr=SR)
    piano_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=150.0),
        pb.LowpassFilter(cutoff_frequency_hz=5800.0),
    ])(piano_raw.T, SR).T.astype(np.float32)
    piano_bus = process_hall_fx_vst3(piano_fx, SR, wet_pct=30.0)
    piano_bus = mb.norm_rms(np.nan_to_num(piano_bus), -15.2)

    vital_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, sr=SR)
    vital_bells = process_hall_fx_vst3(vital_bells, SR, wet_pct=38.0)
    vital_bells = mb.norm_rms(np.nan_to_num(vital_bells), -19.5)

    vital_pad_raw = render_vital_track("vital_pc_supersaw", pad_notes, TOTAL_DUR, sr=SR)
    lp_pad = butter(3, 1100.0, btype="low", fs=SR, output="sos")
    vital_pad = sosfiltfilt(lp_pad, vital_pad_raw, axis=0).astype(np.float32)
    vital_pad = process_hall_fx_vst3(vital_pad, SR, wet_pct=34.0)
    vital_pad = mb.norm_rms(np.nan_to_num(vital_pad), -19.2)

    # 3. Trap Drums & Sub-Shaking Gliding 808 Bass
    print("3/5 Synthesizing 92 BPM trap drums, 1/32nd hat rolls, & gliding 808 sub-bass...")
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_hit = synth_trap_kick()
    snare_hit = synth_trap_snare()

    for bar in range(N_BARS):
        bt = bar * BAR
        is_beat = 4 <= bar < 46
        is_hook = (4 <= bar < 12) or (24 <= bar < 32) or (40 <= bar < 46)

        if not is_beat:
            # Intro bar 3 drum pickup into Hook 1!
            if bar == 3:
                for k in range(4):
                    add_stereo(drums_bus, snare_hit, bt + (3.0 + k * 0.25) * BEAT, gain=0.45 + 0.15 * k)
            continue

        # Syncopated modern trap kick pattern (16th-note grid)
        k_steps = [0, 3, 10] if (bar % 2 == 0) else [0, 6, 10, 14]
        for ks in k_steps:
            tk = bt + ks * STEP
            add_stereo(drums_bus, kick_hit, tk, gain=1.08)
            kick_env_hits.append(tk)

        # Snappy Trap Snare/Clap on Beat 2 (step 4) and Beat 4 (step 12)!
        add_stereo(drums_bus, snare_hit, bt + 4 * STEP, gain=1.05)
        add_stereo(drums_bus, snare_hit, bt + 12 * STEP, gain=1.10)

        # Sub-Shaking Gliding 808 Bass (C1=36 -> Ab0/Ab1=32 -> F1=29 -> G1=31)
        r = bass_roots[bar % 4]
        add_stereo(bass_bus, synth_trap_808(r, r, dur=5.8 * STEP, drive=2.6 if is_hook else 2.2), bt, gain=1.02)
        add_stereo(bass_bus, synth_trap_808(r, r, dur=3.8 * STEP, drive=2.5), bt + 6 * STEP, gain=0.92)
        slide_to = r + 12 if (is_hook and bar % 2 == 1) else r
        add_stereo(bass_bus, synth_trap_808(r, slide_to, dur=5.8 * STEP, drive=2.8 if is_hook else 2.3), bt + 10 * STEP, gain=0.98)

        # Crisp 1/16th & 1/32nd Trap Hi-Hat Rolls
        for st in range(16):
            th = bt + st * STEP
            if st % 2 == 0:
                h = patch_metallic_909_hat(dur=0.045, open_hat=False)
                add_stereo(drums_bus, h, th, gain=0.38 if st % 4 == 0 else 0.25, pan=0.14)
            # Fast trap hi-hat rolls on steps 6, 7, 13, 14, 15
            if (is_hook and st in (6, 7, 13, 14, 15)) or (not is_hook and bar % 2 == 1 and st in (14, 15)):
                n_sub = 3 if (is_hook and st >= 14) else 2
                for si in range(n_sub):
                    hr = patch_metallic_909_hat(dur=0.028, open_hat=False)
                    add_stereo(drums_bus, hr, th + si * (STEP / n_sub), gain=0.26, pan=-0.20 if si % 2 == 0 else 0.20)
            if st == 2:
                oh = patch_metallic_909_hat(dur=0.14, open_hat=True)
                add_stereo(drums_bus, oh, th, gain=0.20, pan=-0.22)

    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus), -10.2)
    bass_bus = mb.norm_rms(np.nan_to_num(bass_bus), -10.5)

    # 4. Sidechain Pumping, Dynamic Vocal-Pocket Ducking, & Mix
    print("4/5 Applying trap kick sidechain & 600 Hz–4.2 kHz vocal-pocket ducking...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.155 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.4, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    bass_sc = bass_bus * (0.24 + 0.76 * sc_env)[:, np.newaxis]
    pad_sc = vital_pad * (0.45 + 0.55 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.94 + 0.06 * sc_env)[:, np.newaxis]

    vox_mono = vox_sc.mean(axis=1)
    melodic_bed = piano_bus + vital_bells + pad_sc
    melodic_ducked = apply_vocal_pocket_duck(melodic_bed, vox_mono, depth=0.72)

    mix = drums_bus + bass_sc * 1.08 + melodic_ducked + vox_sc * 1.22

    f_end = int(2.0 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    # 5. 6-Stage Real Linux VST3 Mastering Chain (-7.5 LUFS)
    print("5/5 Running 6-Stage Real Linux VST3 Mastering Chain (-7.5 LUFS)...")
    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-7.5,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "wafer_allocation_ram_rap_92bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "wafer_allocation_ram_rap_92bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
