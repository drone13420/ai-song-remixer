"""
"NO DDR5 (WAFER CRUSH)" — 160 BPM, F# Major (PC Music / Bubblegum Bass / Hyperpop)
==================================================================================
Glossy, plastic, hyper-bright PC Music / SOPHIE / A. G. Cook style track about the
HBM2 vs. DDR5 RAM shortage:
  - Crisp, playful, pitched-up (+5 st) soprano PC Music vocal hooks & BIOS-style
    system tags ("Zero DDR5 detected", "HBM2 took the wafer", "Sold out!", "Three hundred bucks!")
    with staccato rhythmic stutters & zero overlap
  - 4× Real Vital (`vitalium.vst3`) patches: `vital_pc_supersaw`, `vital_bubblegum_donk`,
    `vital_sparkle_bells`, and `vital_rave_screech` in euphoric `F# -> C# -> D#m -> B`
  - Hollow SOPHIE-style Karplus-Strong metallic pipe clangs, snapping plastic clicks,
    clipped 4x4 electro kicks, 8-bit RAM-clock chiptune arps, & BIOS POST beeps
  - Half-time Glitch Break with bitcrushed buffer-override gaps + pre-drop dead silences
  - Dynamic 600 Hz–4.2 kHz vocal-pocket ducking + 6-Stage Real Linux VST3 Master (-6.8 LUFS)

Structure (64 bars @ 160 BPM = 96.00s / 1:36):
  0-8 Plastic Bell Intro -> 8-16 Hyper-Build 1 -> 16-32 Drop 1 (Bubblegum Bass) ->
  32-40 Glitch Break -> 40-48 Manic Build 2 -> 48-60 Final Plastic Drop -> 60-64 Digital Cut Outro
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
SAMP_DIR = os.path.join(ART_DIR, "scratch", "pc_ram_samples")
os.makedirs(SAMP_DIR, exist_ok=True)

KOKORO_ONNX = os.path.join(ART_DIR, "scratch", "kokoro-test", "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(ART_DIR, "scratch", "kokoro-test", "voices-v1.0.bin")

SR = 44100
BPM = 160.0
BEAT = 60.0 / BPM           # 0.375000 s
BAR = BEAT * 4.0            # 1.500000 s
STEP = BEAT / 4.0           # 0.093750 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 96.00 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(6000)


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


def synth_pc_vox_tag(
    kokoro: Kokoro,
    tmp_dir: str,
    idx: int,
    text: str,
    pitch_st: float = 5.0,
    voice: str = "af_bella",
    speed: float = 1.12,
    target_db: float = -10.0,
) -> np.ndarray:
    """Create a glossy, crystalline, pitched-up PC Music vocal tag via Kokoro + Rubberband R3."""
    wav, sr_k = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    wav44 = resample_poly(wav.astype(np.float32), SR, sr_k).astype(np.float32)
    nz = np.where(np.abs(wav44) > 0.012)[0]
    if len(nz) > 150:
        wav44 = wav44[max(0, nz[0] - 250) : min(len(wav44), nz[-1] + 550)]

    p_in = os.path.join(tmp_dir, f"pcv_{idx}_in.wav")
    p_out = os.path.join(tmp_dir, f"pcv_{idx}_out.wav")
    sf.write(p_in, wav44, SR)
    # Intentionally omit --formant for classic glossy chipmunked SOPHIE/PC Music sheen when pitch_st > 0!
    cmd = ["rubberband", "-3", "-p", f"{pitch_st:.2f}", "-q", p_in, p_out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    y, _ = sf.read(p_out, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    f_in = min(len(y) // 8, int(0.008 * SR))
    f_out = min(len(y) // 5, int(0.028 * SR))
    if f_in > 0:
        y[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        y[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.3
    return mb.norm_rms(np.nan_to_num(y), target_db)


def synth_pc_kick(dur: float = 0.24) -> np.ndarray:
    """Slamming, heavily clipped PC Music / Bubblegum Bass 4x4 kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 52.0 + 210.0 * np.exp(-t / 0.017)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.095)
    click = np.sin(2.0 * np.pi * 2600.0 * t) * np.exp(-t / 0.0028) * 0.48
    k = np.tanh((body + click) * 3.4).astype(np.float32)
    k = np.clip(k, -0.96, 0.96)
    f_out = int(0.012 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return k


def synth_sophie_metallic_pipe(freq_hz: float = 420.0, dur: float = 0.22) -> np.ndarray:
    """Iconic SOPHIE / PC Music hollow comb-filtered metallic pipe clang snare!"""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    # Short noise + FM metallic excitation fed into resonant comb delay line
    exc_n = min(n, int(0.016 * SR))
    exc = np.zeros(n, dtype=np.float32)
    exc[:exc_n] = (rng.standard_normal(exc_n) * np.exp(-np.linspace(0, 4, exc_n))).astype(np.float32)
    delay = max(16, int(round(SR / freq_hz)))
    y = exc.copy()
    fb = 0.89
    for i in range(delay, n):
        y[i] += fb * (0.65 * y[i - delay] - 0.35 * y[i - delay + 1])
    # Layer sharp plastic transient snap
    snap = np.sin(2.0 * np.pi * 1950.0 * t) * np.exp(-t / 0.006) * 0.55
    sig = np.tanh((y * 1.8 + snap) * 2.4).astype(np.float32)
    bp = butter(2, [340.0, 9500.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(bp, sig).astype(np.float32) * np.exp(-t / 0.11)
    return sig


def synth_plastic_click(dur: float = 0.045) -> np.ndarray:
    """Crisp, bubbly PC Music plastic percussion click."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 3200.0 * np.exp(-t / 0.007) + 680.0
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    return (np.tanh(np.sin(phase) * 2.4) * np.exp(-t / 0.010)).astype(np.float32)


def synth_bios_beep(freq_hz: float = 1000.0, dur: float = 0.14) -> np.ndarray:
    """Classic PC motherboard BIOS POST square-wave beep!"""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    sq = np.sign(np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32) * 0.35
    f = int(0.004 * SR)
    sq[:f] *= np.linspace(0, 1, f)
    sq[-f:] *= np.linspace(1, 0, f)
    return sq


def synth_chiptune_arp_note(midi_note: float, dur: float = 0.08) -> np.ndarray:
    """Playful 25% pulse-width 8-bit chiptune RAM-clock arpeggio note."""
    n = max(64, int(round(dur * SR)))
    t = np.arange(n, dtype=np.float32) / SR
    f = midi_hz(midi_note)
    ph = (f * t) % 1.0
    pw = np.where(ph < 0.25, 0.7, -0.7).astype(np.float32)
    env = np.exp(-t / max(0.025, dur * 0.75))
    f_out = min(n // 5, int(0.006 * SR))
    env[-f_out:] *= np.linspace(1, 0, f_out)
    return (pw * env).astype(np.float32)


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.70) -> np.ndarray:
    """Carve a clean 600 Hz - 4.2 kHz vocal pocket in wide supersaws when tags speak."""
    bp = butter(2, [600.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    mid = sosfiltfilt(bp, bed, axis=0).astype(np.float32)
    rest = bed - mid
    win = int(0.026 * SR)
    sq = vocal_mono.astype(np.float32) ** 2
    env = np.sqrt(np.convolve(sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10)
    peak = max(float(np.percentile(env, 98)), 1e-4)
    norm_env = np.clip(env / peak, 0.0, 1.0)
    duck = (1.0 - depth * norm_env)[:, np.newaxis]
    return (rest + mid * duck).astype(np.float32)


def main():
    t_start = time.time()
    print(f"=== Rendering NO DDR5 (WAFER CRUSH) — 160 BPM, F# Major PC Music ({N_BARS} bars / {TOTAL_DUR:.1f}s) ===")

    # 1. Glossy Pitched-Up (+5 st) PC Music Vocal Hooks & BIOS System Tags
    print("1/6 Generating glossy pitched-up PC Music vocal hooks & staccato stutters...")
    kokoro = Kokoro(KOKORO_ONNX, KOKORO_VOICES)
    tmp_dir = tempfile.mkdtemp(prefix="pc_ram_")

    t_sys_check  = synth_pc_vox_tag(kokoro, tmp_dir, 1, "System check! Zero D-D-R-five detected!", pitch_st=3.5, speed=1.10)
    t_hbm_wafer  = synth_pc_vox_tag(kokoro, tmp_dir, 2, "H-B-M-two took the whole wafer!",         pitch_st=5.0, speed=1.14)
    t_sold_out   = synth_pc_vox_tag(kokoro, tmp_dir, 3, "Sold out!",                               pitch_st=6.0, speed=1.15)
    t_no_ddr5    = synth_pc_vox_tag(kokoro, tmp_dir, 4, "No D-D-R-five!",                          pitch_st=5.5, speed=1.14)
    t_three_hunn = synth_pc_vox_tag(kokoro, tmp_dir, 5, "Three hundred bucks!",                    pitch_st=5.5, speed=1.14)
    t_wafer_dry  = synth_pc_vox_tag(kokoro, tmp_dir, 6, "Wafer allocation! Maybe next quarter!",   pitch_st=4.5, speed=1.10)
    t_out_of_mem = synth_pc_vox_tag(kokoro, tmp_dir, 7, "Out of memory!",                          pitch_st=4.0, speed=1.08)

    # Crisp staccato stutter chops ("S-S-SOLD OUT!" & "NO-NO-NO D-D-R-5!")
    chop_sold = t_sold_out[: int(0.14 * SR)].copy()
    chop_sold[-int(0.010 * SR):] *= np.linspace(1, 0, int(0.010 * SR))
    chop_no = t_no_ddr5[: int(0.14 * SR)].copy()
    chop_no[-int(0.010 * SR):] *= np.linspace(1, 0, int(0.010 * SR))

    vox_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # Intro (0-8)
    add_stereo(vox_dry, t_sys_check, 1.5 * BAR, gain=1.06)
    add_stereo(vox_dry, t_sold_out,  6.0 * BAR, gain=1.08)

    # Build 1 (8-16): accelerating staccato stutter into dead silence!
    add_stereo(vox_dry, t_hbm_wafer, 9.0 * BAR, gain=1.08)
    for k in range(6):
        add_stereo(vox_dry, chop_sold, 13.5 * BAR + k * (BEAT * 0.5), gain=0.90 + 0.05 * k, pan=(-0.38 if k % 2 == 0 else 0.38))
    add_stereo(vox_dry, t_sold_out,  15.0 * BAR, gain=1.22)

    # Drop 1 (16-32): spacious, ultra-catchy PC Music hook hits on bars 18, 22, 26, 30
    add_stereo(vox_dry, t_no_ddr5,    18.0 * BAR, gain=1.12)
    add_stereo(vox_dry, t_three_hunn, 22.0 * BAR, gain=1.12)
    add_stereo(vox_dry, t_hbm_wafer,  26.0 * BAR, gain=1.10)
    add_stereo(vox_dry, t_sold_out,   30.5 * BAR, gain=1.16)

    # Glitch Break (32-40)
    add_stereo(vox_dry, t_wafer_dry,  34.0 * BAR, gain=1.08)

    # Build 2 (40-48): rapid stutters into Final Drop!
    add_stereo(vox_dry, t_three_hunn, 41.0 * BAR, gain=1.10)
    for k in range(8):
        add_stereo(vox_dry, chop_no, 44.5 * BAR + k * (BEAT * 0.25), gain=0.88 + 0.04 * k, pan=(-0.42 if k % 2 == 0 else 0.42))
    add_stereo(vox_dry, t_no_ddr5,    46.75 * BAR, gain=1.24)

    # Final Plastic Drop (48-60)
    add_stereo(vox_dry, t_sold_out,   50.0 * BAR, gain=1.14)
    add_stereo(vox_dry, t_no_ddr5,    53.5 * BAR, gain=1.14)
    add_stereo(vox_dry, t_three_hunn, 57.0 * BAR, gain=1.14)

    # Outro (60-64)
    add_stereo(vox_dry, t_out_of_mem, 62.0 * BAR, gain=1.10)

    # Ultra-glossy, bright PC Music vocal chain (Chorus + bright air shelf + dotted-8th delay + plate)
    vox_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.PeakFilter(cutoff_frequency_hz=3400.0, gain_db=3.2, q=1.1),
        pb.HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=2.8),
        pb.Chorus(rate_hz=1.4, depth=0.28, mix=0.30),
        pb.Compressor(threshold_db=-16.0, ratio=4.0, attack_ms=3.0, release_ms=50.0),
    ])(vox_dry.T, SR).T.astype(np.float32)

    vox_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_fx,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.30, "dry_wet": 0.24},
    )
    vox_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        vox_wet,
        SR,
        {"dry_level": 84.0, "early_level": 12.0, "late_level": 20.0, "decay_s": 1.15, "low_cut_hz": 200.0, "high_cut_hz": 8500.0},
    )
    vox_bus = mb.norm_rms(np.nan_to_num(vox_wet), -9.8)

    # 2. 4x Real Vital (vitalium.vst3) Patches in Euphoric F# Major (F# -> C# -> D#m -> B)
    print("2/6 Rendering 4x Real Vital (vitalium.vst3) glossy PC Music synths...")
    chords_4bar = [
        [54, 58, 61, 66],  # F#
        [49, 53, 56, 61],  # C#
        [51, 54, 58, 63],  # D#m
        [47, 51, 54, 59],  # B
    ]
    bass_roots = [42, 37, 39, 35]  # F#2, C#2, D#2, B1

    saw_notes = []
    donk_notes = []
    bell_notes = []
    lead_notes = []

    # Catchy, hyper-euphoric 16th-note PC Music lead melody in F# Major!
    # F#5=78, G#5=80, A#5=82, B5=83, C#6=85, D#6=87
    lead_4bar = [
        [(0, 78, 2), (2, 82, 2), (4, 85, 2), (6, 82, 2), (8, 80, 2), (10, 78, 2), (12, 82, 2), (14, 85, 2)],
        [(0, 85, 2), (2, 83, 2), (4, 82, 2), (6, 80, 2), (8, 78, 2), (10, 80, 2), (12, 82, 4)],
        [(0, 87, 2), (2, 85, 2), (4, 82, 2), (6, 78, 2), (8, 82, 2), (10, 85, 2), (12, 87, 2), (14, 85, 2)],
        [(0, 83, 2), (2, 82, 2), (4, 80, 2), (6, 78, 2), (8, 80, 2), (10, 82, 2), (12, 85, 4)],
    ]

    for bar in range(N_BARS):
        bt = bar * BAR
        ch = chords_4bar[bar % 4]
        root = bass_roots[bar % 4]

        is_intro = 0 <= bar < 8
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop1 = 16 <= bar < 32
        is_break = 32 <= bar < 40
        is_drop2 = 48 <= bar < 60
        is_outro = 60 <= bar < 64

        # Sparkling Vital Bells (Intro, Glitch Break, & Outro)
        if is_intro or is_break or is_outro:
            for bi, nm in enumerate(ch):
                bell_notes.append((bt + bi * BEAT, BEAT * 0.88, nm + 24, 86))

        # Blindingly Bright Vital Supersaw Chords (Builds + Drops!)
        if is_build or is_drop1 or is_drop2:
            # Syncopated bubblegum bass chord rhythm
            hit_steps = [0, 6, 10, 14] if (is_drop1 or is_drop2) else [0, 4, 8, 12]
            for st in hit_steps:
                for nm in ch:
                    saw_notes.append((bt + st * STEP, STEP * 3.4, nm + 12, 92 if is_build else 112))

        # Rubbery Elastic Vital Bubblegum Donk Bass (Drops + Half-Time Glitch Break!)
        if is_drop1 or is_drop2:
            # Bouncy offbeat UK/PC Music donk pattern!
            for b in range(4):
                donk_notes.append((bt + (b + 0.5) * BEAT, BEAT * 0.44, root, 115))
                if (bar % 2 == 1) and b == 3:
                    donk_notes.append((bt + 3.75 * BEAT, BEAT * 0.22, root + 12, 108))
        elif is_break:
            # Half-time rubbery donk bounce with glitch silence gaps
            donk_notes.append((bt, BEAT * 0.8, root, 106))
            donk_notes.append((bt + 2.5 * BEAT, BEAT * 0.6, root + 7, 102))

        # Euphoric Vital Rave Lead (Final Drop + second half of Drop 1!)
        if is_drop2 or (24 <= bar < 32):
            for st, nm, d_st in lead_4bar[bar % 4]:
                lead_notes.append((bt + st * STEP, d_st * STEP * 0.86, nm, 104 if is_drop2 else 92))

    vital_saw = render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, sr=SR)
    vital_saw = process_hall_fx_vst3(vital_saw, SR, wet_pct=24.0)
    vital_saw = mb.norm_rms(np.nan_to_num(vital_saw), -13.2)

    vital_donk = render_vital_track("vital_bubblegum_donk", donk_notes, TOTAL_DUR, sr=SR)
    vital_donk = mb.norm_rms(np.nan_to_num(vital_donk), -10.8)

    vital_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, sr=SR)
    vital_bells = process_hall_fx_vst3(vital_bells, SR, wet_pct=38.0)
    vital_bells = mb.norm_rms(np.nan_to_num(vital_bells), -17.2)

    vital_lead = render_vital_track("vital_rave_screech", lead_notes, TOTAL_DUR, sr=SR)
    vital_lead = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vital_lead,
        SR,
        {"time_ms": float(BEAT * 0.5 * 1000.0), "feedback": 0.28, "dry_wet": 0.22},
    )
    vital_lead = mb.norm_rms(np.nan_to_num(vital_lead), -15.0)

    # 3. 8-Bit RAM-Clock Chiptune Arpeggio + BIOS POST Beeps
    print("3/6 Synthesizing 8-bit RAM-clock chiptune arpeggios & BIOS POST beeps...")
    chip_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    # BIOS POST beeps at very start (0:00) and outro ("Out of memory!")
    add_stereo(chip_bus, synth_bios_beep(1046.5, 0.14), 0.10, gain=0.75)
    add_stereo(chip_bus, synth_bios_beep(1396.9, 0.14), 0.32, gain=0.75)
    add_stereo(chip_bus, synth_bios_beep(1046.5, 0.22), 61.5 * BAR, gain=0.80)

    for bar in range(N_BARS):
        if (0 <= bar < 8) or (16 <= bar < 32) or (48 <= bar < 60):
            ch = chords_4bar[bar % 4]
            for st in range(16):
                nm = ch[st % len(ch)] + 24
                note = synth_chiptune_arp_note(nm, dur=STEP * 0.85)
                add_stereo(chip_bus, note, bar * BAR + st * STEP, gain=0.22 if bar >= 16 else 0.16, pan=-0.35 if st % 2 == 0 else 0.35)
    chip_bus = mb.norm_rms(np.nan_to_num(chip_bus), -19.5)

    # 4. Slamming 4x4 Clipped Kicks, SOPHIE Metallic Pipe Clangs, & Plastic Percussion
    print("4/6 Synthesizing clipped 4x4 kicks, SOPHIE metallic pipe clangs, & plastic percussion...")
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_hit = synth_pc_kick()
    pipe_1 = synth_sophie_metallic_pipe(420.0)
    pipe_2 = synth_sophie_metallic_pipe(560.0)
    click_p = synth_plastic_click()

    for bar in range(N_BARS):
        bt = bar * BAR
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop1 = 16 <= bar < 32
        is_break = 32 <= bar < 40
        is_drop2 = 48 <= bar < 60

        if is_drop1 or is_drop2:
            # Slamming 4-on-the-floor electro/hyperpop kick!
            for b in range(4):
                tk = bt + b * BEAT
                add_stereo(drums_bus, kick_hit, tk, gain=1.12 if is_drop2 else 1.05)
                kick_env_hits.append(tk)
            # Hollow SOPHIE metallic pipe clangs on Beat 2 & Beat 4!
            add_stereo(drums_bus, pipe_1, bt + 1.0 * BEAT, gain=0.95, pan=-0.12)
            add_stereo(drums_bus, pipe_2, bt + 3.0 * BEAT, gain=1.02, pan=+0.12)
            # Snapping plastic clicks & shimmering 909 hats
            for st in range(16):
                th = bt + st * STEP
                if st % 4 == 2:
                    oh = patch_metallic_909_hat(dur=0.11, open_hat=True)
                    add_stereo(drums_bus, oh, th, gain=0.34, pan=0.22 if st == 2 else -0.22)
                if st in (3, 7, 11, 14):
                    add_stereo(drums_bus, click_p, th, gain=0.45, pan=-0.30 if st % 2 else 0.30)

        elif is_break:
            # Half-time SOPHIE clang + sparse plastic clicks
            add_stereo(drums_bus, kick_hit, bt, gain=0.95)
            kick_env_hits.append(bt)
            add_stereo(drums_bus, pipe_1, bt + 2.0 * BEAT, gain=0.92)
            for st in (3, 11, 14):
                add_stereo(drums_bus, click_p, bt + st * STEP, gain=0.42, pan=0.28 if st == 11 else -0.28)

        elif is_build:
            prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 40) / 7.0)
            div = 4 if prog < 0.45 else (8 if prog < 0.78 else 16)
            for k in range(div):
                p_sn = synth_sophie_metallic_pipe(380.0 + 360.0 * prog, dur=0.09)
                add_stereo(drums_bus, p_sn, bt + k * (BAR / div), gain=0.35 + 0.62 * prog)

    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus), -9.8)

    # 5. Industrial-Strength Sidechain Pumping, Glitch Silence Cuts, & Vocal Pocket
    print("5/6 Applying industrial sidechain pumping, bitcrushed glitch cuts, & vocal pocket...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.145 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.5, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    donk_sc = vital_donk * (0.16 + 0.84 * sc_env)[:, np.newaxis]
    saw_sc = vital_saw * (0.20 + 0.80 * sc_env)[:, np.newaxis]
    lead_sc = vital_lead * (0.50 + 0.50 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.90 + 0.10 * sc_env)[:, np.newaxis]

    vox_mono = vox_sc.mean(axis=1)
    melodic_bed = saw_sc + lead_sc + vital_bells + chip_bus
    melodic_ducked = apply_vocal_pocket_duck(melodic_bed, vox_mono, depth=0.70)

    mix = drums_bus + donk_sc * 1.08 + melodic_ducked + vox_sc * 1.18

    # Split-second pre-drop dead silence right before Drop 1 (bar 15.65..16.0) & Final Drop (bar 47.65..48.0)!
    for b_cut in (15, 47):
        c0 = int((b_cut * BAR + 2.75 * BEAT) * SR)
        c1 = int(((b_cut + 1) * BAR) * SR)
        mix[c0:c1] *= 0.0

    # Glitch Break buffer-override bitcrush + silence micro-cuts (Bars 35, 39)
    for b_g in (35, 39):
        g0 = int((b_g * BAR + 3.0 * BEAT) * SR)
        g1 = int((b_g * BAR + 3.5 * BEAT) * SR)
        # 4-bit sample-hold crush
        seg = mix[g0:g1:8]
        mix[g0:g1] = np.repeat(np.round(seg * 8.0) / 8.0, 8, axis=0)[: g1 - g0]
        mix[g1 : int(((b_g + 1) * BAR) * SR)] *= 0.0

    # Abrupt digital bitcrush decay on Outro bar 60-61 before BIOS beep + "Out of memory!"
    o0 = int(60.0 * BAR * SR)
    o1 = int(61.2 * BAR * SR)
    mix[o0:o1] = np.round(mix[o0:o1] * 6.0) / 6.0 * np.linspace(1.0, 0.0, o1 - o0, dtype=np.float32)[:, np.newaxis]

    f_end = int(0.8 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis]
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    # 6. 6-Stage Real Linux VST3 Mastering Chain (-6.8 LUFS Wall of Plastic!)
    print("6/6 Running 6-Stage Real Linux VST3 Mastering Chain (-6.8 LUFS)...")
    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-6.8,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "no_ddr5_pc_music_160bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "no_ddr5_pc_music_160bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
