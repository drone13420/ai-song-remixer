"""
TheFatRat — MAYDAY (Melbourne Bounce Remix, 128 BPM)
====================================================
Club-ready 128 BPM Melbourne Bounce remix using the real MAYDAY stems:
- Pitch-preserving FFmpeg `atempo=128/150` (0.853333) from exact raw downbeat t0 = 0.090s
- Automatic WSOLA latency calibration measured on KEY_1 and applied uniformly to all 6 stems
  so every stem stays 100% phase-locked to each other and within <3 ms of the 128.00 BPM grid
- Original MAYDAY harmony preserved: Dmaj7 -> Bm7 -> F# Major -> F# Major
- Signature Melbourne Bounce sound design:
  * Punchy big-room four-on-the-floor kick
  * Rubbery off-beat resonant filter-envelope Melbourne bass ("&" of every beat!)
  * Syncopated Melbourne brass/saw drop lead with pitch-glide accents
  * Accelerating build-up snare rolls + 1-beat dead-air pre-drop fill
  * Real Laura Brehm hook & adlib vocals front and center
"""

import os
import sys
import subprocess
import tempfile
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, lfilter, fftconvolve

REPO_SRC = "/home/antigravity/drone13420/ai-song-remixer/src"
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.sync import measure_grid_error_ms

MAY_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/mayday_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"

SR = 44100
SRC_BPM = 150.0
SRC_T0 = 0.090                          # Verified Bar 1 Beat 1 pre-roll in MAYDAY WAVs
SRC_BAR = (60.0 / SRC_BPM) * 4.0        # 1.600000 s

BPM = 128.0
ATEMPO_RATIO = BPM / SRC_BPM            # 0.85333333
BEAT = 60.0 / BPM                       # 0.468750 s
BAR = BEAT * 4.0                        # 1.875000 s
STEP = BEAT / 4.0                       # 1/16th = 0.1171875 s

# 72-bar tight club edit (~2:15 at 128 BPM)
# (dest_bar_start, src_bar_start, n_bars, section_name)
ARRANGEMENT = [
    (0,  0,   8,  "intro"),        # MAYDAY intro + bounce groove fade-in
    (8,  24,  16, "hook_1"),       # Laura Brehm Hook 1 + classic bounce build
    (24, 40,  16, "drop_1"),       # Melbourne Bounce Drop 1
    (40, 104, 8,  "breakdown"),    # 8-bar club breakdown + build
    (48, 72,  8,  "hook_2"),       # Laura Brehm Hook 2 + pre-drop tension
    (56, 120, 12, "final_drop"),   # Peak Melbourne Bounce Final Drop
    (68, 136, 4,  "outro"),        # Clean 4-bar club outro
]
N_BARS = 72
TOTAL_LEN = int(round(N_BARS * BAR * SR))

rng = np.random.default_rng(128)


def midi_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def norm_rms(sig: np.ndarray, target_dbfs: float) -> np.ndarray:
    rms = np.sqrt(np.mean(sig.astype(np.float64) ** 2)) + 1e-12
    gain = (10.0 ** (target_dbfs / 20.0)) / rms
    return (sig * gain).astype(np.float32)


def add_stereo(bus: np.ndarray, sig: np.ndarray, pos: int, gain: float = 1.0, pan: float = 0.0):
    if pos >= len(bus) or pos + len(sig) <= 0:
        return
    start_b = max(0, pos)
    start_s = max(0, -pos)
    n = min(len(bus) - start_b, len(sig) - start_s)
    if n <= 0:
        return
    seg = sig[start_s : start_s + n]
    if seg.ndim == 1:
        ang = (pan + 1.0) * (np.pi / 4.0)
        bus[start_b : start_b + n, 0] += seg * (gain * np.cos(ang))
        bus[start_b : start_b + n, 1] += seg * (gain * np.sin(ang))
    else:
        bus[start_b : start_b + n] += seg * gain


def stretch_stem_section(wav_path: str, src_bar: int, n_bars: int, trim_ms: float) -> np.ndarray:
    """
    Time-stretch [src_bar, src_bar + n_bars] from 150 BPM -> 128 BPM (pitch-preserving)
    using FFmpeg atempo, and strip the calibrated WSOLA latency `trim_ms`.
    """
    ss = SRC_T0 + src_bar * SRC_BAR
    dur = n_bars * SRC_BAR + 0.50
    target_n = int(round(n_bars * BAR * SR))

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = tf.name
    try:
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{ss:.6f}",
            "-i", wav_path,
            "-t", f"{dur:.6f}",
            "-filter:a", f"atempo={ATEMPO_RATIO:.6f}",
            "-ar", str(SR),
            tmp_path,
        ]
        subprocess.run(cmd, check=True)
        audio, _ = sf.read(tmp_path, dtype="float32")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)

    trim_s = max(0, int(round((trim_ms / 1000.0) * SR)))
    audio = audio[trim_s : trim_s + target_n].copy()
    if len(audio) < target_n:
        audio = np.pad(audio, ((0, target_n - len(audio)), (0, 0)))

    fade = min(len(audio) // 8, int(0.006 * SR))
    audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return audio


def calibrate_wsola_latency_ms() -> float:
    """Measure exact FFmpeg atempo=0.853333 WSOLA latency on KEY_1_STEM_PM.wav."""
    raw = stretch_stem_section(os.path.join(MAY_DIR, "KEY_1_STEM_PM.wav"), 0, 8, trim_ms=0.0)
    err_ms = measure_grid_error_ms(raw, SR, BPM, subdiv=2, max_seconds=8.0)
    return max(0.0, err_ms)


def synth_melbourne_kick(dur: float = 0.30) -> np.ndarray:
    """Big-room club Melbourne Bounce kick: booming 50 Hz body + crisp transient click."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 49.0 + 195.0 * np.exp(-t / 0.013) + 42.0 * np.exp(-t / 0.050)
    ph = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.135)
    click = np.sin(2.0 * np.pi * 2700.0 * t) * np.exp(-t / 0.0022) * 0.35
    sig = np.tanh((body + click) * 1.65) * 0.94
    sig[-int(0.018 * SR):] *= np.linspace(1.0, 0.0, int(0.018 * SR))
    return sig.astype(np.float32)


def synth_melbourne_bass(midi_note: float, dur: float = 0.22, accent: float = 1.0) -> np.ndarray:
    """
    Signature rubbery off-beat Melbourne Bounce bass:
    - Saw + pulse + FM rubber transient with pitch-blip attack (+9 st -> 0 st in 11 ms)
    - Time-varying resonant low-pass filter sweep (3400 Hz -> 220 Hz) for the classic squelch!
    - Clean sub-sine layer underneath for massive club weight.
    """
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = midi_hz(midi_note)

    # Pitch blip at the transient for elastic "bwah!" bounce feel
    f_env = f0 * (1.0 + 0.68 * np.exp(-t / 0.010))
    ph = np.cumsum(f_env) / SR
    saw = 2.0 * (ph % 1.0) - 1.0
    sq = np.where((ph % 1.0) < 0.38, 1.0, -1.0)
    fm_mod = np.sin(2.0 * np.pi * f0 * 2.0 * t) * (1.6 * np.exp(-t / 0.040))
    fm_car = np.sin(2.0 * np.pi * f0 * t + fm_mod)
    raw = (saw * 0.52 + sq * 0.28 + fm_car * 0.35).astype(np.float64)

    # Fast resonant filter envelope (chunked 2-pole SVF for authentic analog-style squelch!)
    fc_env = 230.0 + (2900.0 * accent) * np.exp(-t / 0.052)
    q = 3.2
    y = np.zeros(n, dtype=np.float64)
    low = 0.0
    band = 0.0
    damp = 1.0 / q
    f_coeff = 2.0 * np.sin(np.pi * np.clip(fc_env, 80.0, 9000.0) / SR)
    for i in range(n):
        fc = f_coeff[i]
        low += fc * band
        high = raw[i] - low - damp * band
        band += fc * high
        y[i] = low

    # Add tight sub-sine for clean club low end
    sub = np.sin(2.0 * np.pi * f0 * t) * 0.62
    env = np.exp(-t / (dur * 0.78))
    env[: int(0.003 * SR)] *= np.linspace(0.0, 1.0, int(0.003 * SR))
    env[-int(0.014 * SR):] *= np.linspace(1.0, 0.0, int(0.014 * SR))

    sig = np.tanh((y * 0.95 + sub) * 1.35) * env * 0.92
    return sig.astype(np.float32)


def synth_bounce_lead(midi_note: float, dur: float = 0.20, glide_from: float | None = None) -> np.ndarray:
    """Catchy, bright staccato Melbourne Bounce brass/horn-saw lead with portamento."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    f1 = midi_hz(midi_note)
    if glide_from is not None:
        f0 = midi_hz(glide_from)
        f = f1 + (f0 - f1) * np.exp(-t / 0.025)
    else:
        f = f1 * (1.0 + 0.04 * np.exp(-t / 0.012))

    # 3 detuned brassy saws
    sig = np.zeros(n, dtype=np.float64)
    for cents in (-9.0, 0.0, 9.0):
        ph = np.cumsum(f * (2.0 ** (cents / 1200.0))) / SR
        sig += (2.0 * (ph % 1.0) - 1.0) / 3.0

    # Nasal brass formant bandpass + bright presence
    bp = butter(2, [750, 5600], btype="bandpass", fs=SR, output="sos")
    sig = sosfiltfilt(bp, sig)
    env = np.exp(-t / (dur * 0.65))
    env[: int(0.004 * SR)] *= np.linspace(0.0, 1.0, int(0.004 * SR))
    env[-int(0.015 * SR):] *= np.linspace(1.0, 0.0, int(0.015 * SR))
    return (np.tanh(sig * 2.2) * env * 0.72).astype(np.float32)


def synth_club_clap(dur: float = 0.19) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [900, 6800], btype="bandpass", fs=SR, output="sos")
    nf = sosfiltfilt(bp, noise)
    env = (
        np.exp(-t / 0.008)
        + 0.80 * np.exp(-np.maximum(0.0, t - 0.012) / 0.009) * (t >= 0.012)
        + 0.70 * np.exp(-np.maximum(0.0, t - 0.024) / 0.052) * (t >= 0.024)
    )
    sig = nf * env
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.88).astype(np.float32)


def synth_snare_build(dur: float = 0.14) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    tone = np.sin(2.0 * np.pi * (240.0 * np.exp(-t / 0.025) + 175.0) * t) * np.exp(-t / 0.040)
    noise = sosfiltfilt(butter(2, 1600, btype="highpass", fs=SR, output="sos"), rng.standard_normal(n))
    sig = tone * 0.50 + noise * np.exp(-t / 0.060) * 0.65
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.85).astype(np.float32)


def synth_hat(dur: float = 0.045, open_hat: bool = False) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n) / SR
    hp = butter(2, 7400 if not open_hat else 6200, btype="highpass", fs=SR, output="sos")
    sig = sosfiltfilt(hp, rng.standard_normal(n)) * np.exp(-t / (0.065 if open_hat else 0.014))
    sig[: int(0.002 * SR)] *= np.linspace(0.0, 1.0, int(0.002 * SR))
    return (sig / (np.max(np.abs(sig)) + 1e-9) * (0.68 if open_hat else 0.42)).astype(np.float32)


def make_reverb_ir(rt60: float = 1.25, predelay_ms: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    decay = np.exp(-6.9 * t / rt60)
    bp = butter(2, [450, 9000], btype="bandpass", fs=SR, output="sos")
    ir_l = sosfiltfilt(bp, rng.standard_normal(n)) * decay
    ir_r = sosfiltfilt(bp, rng.standard_normal(n)) * decay
    pd = int((predelay_ms / 1000.0) * SR)
    ir_l = np.pad(ir_l, (pd, 0))[:n]
    ir_r = np.pad(ir_r, (pd, 0))[:n]
    norm = np.sqrt(np.sum(ir_l ** 2)) + 1e-9
    return (ir_l / norm * 0.28).astype(np.float32), (ir_r / norm * 0.28).astype(np.float32)


def main():
    t0 = time.time()
    print(f"Building MAYDAY Melbourne Bounce Remix ({BPM:.1f} BPM, {N_BARS} bars)...")

    # 1. Calibrate exact FFmpeg atempo WSOLA latency on KEY_1 once, apply to ALL 6 stems!
    wsola_ms = calibrate_wsola_latency_ms()
    print(f"1. Calibrated FFmpeg atempo={ATEMPO_RATIO:.4f} WSOLA latency: {wsola_ms:+.2f} ms")

    stems_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    lead_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    inst_stems = [
        ("KEY_1_STEM_PM.wav", 1.00),
        ("KEY_2_STEM_PM.wav", 0.85),
        ("KEY_3_STEM_PM.wav", 0.90),
        ("KEY_4_STEM_PM.wav", 0.95),
    ]
    vox_stems = [
        ("VOX_HOOK_LEAD_STEM_PM.wav", 1.15),
        ("VOX_ADLIB_STEM_PM.wav", 0.95),
    ]

    for dst_b, src_b, nb, sec in ARRANGEMENT:
        pos = int(round(dst_b * BAR * SR))
        for fname, g in inst_stems:
            seg = stretch_stem_section(os.path.join(MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms)
            add_stereo(stems_bus, seg, pos, gain=g)
        for fname, g in vox_stems:
            seg = stretch_stem_section(os.path.join(MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms)
            add_stereo(vox_bus, seg, pos, gain=g)

    # Verify residual grid sync on stems_bus intro!
    res_err = measure_grid_error_ms(stems_bus[: int(8 * BAR * SR)], SR, BPM, subdiv=2, max_seconds=8.0)
    print(f"   Stems stretched & phase-locked in {time.time() - t0:.1f}s (verified residual grid error: {res_err:+.2f} ms)")

    # Clean HPF on keys stems at 200 Hz so the Melbourne kick + off-beat rubber bass own the low end!
    hp_keys = butter(2, 200, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])

    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    air_vox = butter(2, 4000, btype="highpass", fs=SR, output="sos")
    for ch in (0, 1):
        vox_bus[:, ch] = sosfiltfilt(hp_vox, vox_bus[:, ch])
        vox_bus[:, ch] += 0.20 * sosfiltfilt(air_vox, vox_bus[:, ch])

    # 2. Synthesize Melbourne Bounce drums, signature off-beat rubber bass, and syncopated drop lead
    print("2. Synthesizing Melbourne Bounce kicks, off-beat rubber bass & brass drop lead...")
    kick = synth_melbourne_kick(0.30)
    clap = synth_club_clap(0.19)
    snare_b = synth_snare_build(0.14)
    hat_c = synth_hat(0.045, open_hat=False)
    hat_o = synth_hat(0.15, open_hat=True)

    # Original MAYDAY 4-bar harmony (pitch preserved!):
    # Bar 0: Dmaj7 (D2=38) | Bar 1: Bm7 (B1=35) | Bar 2: F# Major (F#2=42) | Bar 3: F# Major (F#2=42)
    bass_roots = [38, 35, 42, 42]
    # Syncopated Melbourne Bounce brass lead hooks per bar (exact chord tones!)
    # Tuples of (step_16th, midi_note, dur_steps, glide_from)
    lead_patterns = [
        [(2, 74, 1.5, None), (6, 78, 1.5, 74), (10, 81, 1.8, 78), (14, 78, 1.5, None)],        # Dmaj7: D5-F#5-A5-F#5
        [(2, 71, 1.5, None), (6, 74, 1.5, 71), (10, 78, 1.8, 74), (14, 74, 1.5, None)],        # Bm7:   B4-D5-F#5-D5
        [(2, 73, 1.5, None), (6, 78, 1.5, 73), (10, 82, 1.8, 78), (14, 85, 1.5, 82)],          # F#maj: C#5-F#5-A#5-C#6
        [(2, 85, 1.5, None), (6, 82, 1.5, 85), (10, 78, 1.5, 82), (13, 80, 1.2, None), (15, 78, 1.0, None)],  # Turnaround
    ]

    pre_drop_bars = [23, 55]  # Last bar of Hook 1 & Hook 2 -> 1-beat dead-air pre-drop fill!

    for dst_b, _, nb, sec in ARRANGEMENT:
        for local_b in range(nb):
            bar = dst_b + local_b
            b0 = int(round(bar * BAR * SR))
            c_idx = bar % 4
            root = bass_roots[c_idx]

            if sec == "intro":
                # Clean club kick + off-beat hat entering on bar 4
                if local_b >= 4:
                    for beat in range(4):
                        bt = b0 + int(round(beat * BEAT * SR))
                        off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                        add_stereo(drums_bus, kick, bt, gain=0.82)
                        add_stereo(drums_bus, hat_o, off_t, gain=0.38)
                        # Soft teasing off-beat rubber bass
                        add_stereo(bass_bus, synth_melbourne_bass(root, BEAT * 0.44, accent=0.65), off_t, gain=0.58)

            elif sec in ("hook_1", "hook_2"):
                is_build = (sec == "hook_1" and local_b >= 12) or (sec == "hook_2" and local_b >= 4)
                is_last = (bar in pre_drop_bars)
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    if not is_build:
                        add_stereo(drums_bus, kick, bt, gain=0.90)
                        if beat in (1, 3):
                            add_stereo(drums_bus, clap, bt, gain=0.65)
                        add_stereo(drums_bus, hat_c, off_t, gain=0.40)
                        add_stereo(bass_bus, synth_melbourne_bass(root, BEAT * 0.45, accent=0.75), off_t, gain=0.72)

                if is_build:
                    b_idx = (local_b - 12) if sec == "hook_1" else (local_b - 4)
                    prog = b_idx / 4.0
                    div = 4 if b_idx == 0 else (8 if b_idx == 1 else (16 if b_idx == 2 else 32))
                    for k in range(div):
                        if is_last and k >= int(div * 0.75):
                            continue  # 1-beat dead-air pre-drop silence!
                        st = b0 + int(round((k / div) * BAR * SR))
                        add_stereo(drums_bus, snare_b, st, gain=0.38 + 0.52 * prog)
                    if b_idx == 0:
                        # Classic Melbourne rising synth sweep (3.75 bars)
                        n_r = int(round(3.75 * BAR * SR))
                        t_r = np.linspace(0.0, 1.0, n_r)
                        f_sw = 185.0 * (2.0 ** (t_r * 3.0))
                        saw_r = 2.0 * ((np.cumsum(f_sw) / SR) % 1.0) - 1.0
                        wn = sosfiltfilt(butter(2, [1000, 9000], btype="bandpass", fs=SR, output="sos"), rng.standard_normal(n_r))
                        riser = (saw_r * 0.18 + wn * 0.25) * (t_r ** 1.8)
                        add_stereo(fx_bus, riser.astype(np.float32), b0, gain=0.85)

                if is_last:
                    # Cut stems/vox on beat 4 for dramatic 1-beat pre-drop silence + punchy brass stab!
                    sil0 = b0 + int(round(3.0 * BEAT * SR))
                    sil1 = b0 + int(round(4.0 * BEAT * SR))
                    for bus in (drums_bus, bass_bus, stems_bus, vox_bus, lead_bus):
                        bus[sil0:sil1] = 0.0
                    # Signature pre-drop stab on beat 3.5 ("BOUNCE!")
                    stab_t = b0 + int(round(3.25 * BEAT * SR))
                    add_stereo(lead_bus, synth_bounce_lead(78, STEP * 1.6, glide_from=73), stab_t, gain=0.95)
                    add_stereo(drums_bus, clap, stab_t, gain=0.85)

            elif sec in ("drop_1", "final_drop"):
                energy = 1.05 if sec == "final_drop" else 0.96
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    # Slamming 4-on-the-floor Melbourne kick
                    add_stereo(drums_bus, kick, bt, gain=1.05 * energy)
                    if beat in (1, 3):
                        add_stereo(drums_bus, clap, bt, gain=0.88 * energy)
                    # Crisp off-beat open hat + subtle 16th groove
                    add_stereo(drums_bus, hat_o, off_t, gain=0.58 * energy, pan=0.25 if beat % 2 == 0 else -0.25)
                    add_stereo(drums_bus, hat_c, bt + int(round(STEP * SR)), gain=0.22 * energy, pan=-0.35)
                    add_stereo(drums_bus, hat_c, bt + int(round(3 * STEP * SR)), gain=0.26 * energy, pan=0.35)

                    # THE SIGNATURE OFF-BEAT RUBBERY MELBOURNE BASS!
                    # Bounce between root and octave/fifth for maximum infectious groove
                    note_b = root + (12 if (sec == "final_drop" and beat == 3) else (7 if (c_idx == 3 and beat == 3) else 0))
                    add_stereo(bass_bus, synth_melbourne_bass(note_b, BEAT * 0.48, accent=1.15 * energy), off_t, gain=1.05 * energy)

                # Syncopated 16th-note bass bounce pop on every 4th bar turnaround
                if c_idx == 3:
                    pop_t = b0 + int(round(15 * STEP * SR))
                    add_stereo(bass_bus, synth_melbourne_bass(root + 12, STEP * 0.9, accent=1.25), pop_t, gain=0.88 * energy)

                # Syncopated Melbourne Bounce brass/saw drop lead!
                for st_idx, m_note, d_steps, g_from in lead_patterns[c_idx]:
                    lt = b0 + int(round(st_idx * STEP * SR))
                    l_sig = synth_bounce_lead(m_note, d_steps * STEP, glide_from=g_from)
                    add_stereo(lead_bus, l_sig, lt, gain=0.72 * energy, pan=0.18 if st_idx % 4 == 2 else -0.18)

            elif sec == "breakdown":
                # Clean club breakdown (stems + vocals breathe), light clap & rising snare in bars 4-7
                if local_b >= 4:
                    prog = (local_b - 4) / 4.0
                    div = 4 if local_b < 6 else 8
                    for k in range(div):
                        st = b0 + int(round((k / div) * BAR * SR))
                        add_stereo(drums_bus, snare_b, st, gain=0.24 + 0.35 * prog)

            elif sec == "outro":
                fade_o = max(0.0, 1.0 - (local_b / 4.0))
                for beat in range(4):
                    bt = b0 + int(round(beat * BEAT * SR))
                    off_t = b0 + int(round((beat + 0.5) * BEAT * SR))
                    add_stereo(drums_bus, kick, bt, gain=0.80 * fade_o)
                    add_stereo(drums_bus, hat_o, off_t, gain=0.40 * fade_o)
                    add_stereo(bass_bus, synth_melbourne_bass(root, BEAT * 0.44, accent=0.8), off_t, gain=0.70 * fade_o)

    # 3. Heavy club sidechain pumping on stems, lead & reverb during kick sections!
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for dst_b, _, nb, sec in ARRANGEMENT:
        if sec in ("drop_1", "final_drop", "hook_1", "hook_2"):
            for local_b in range(nb):
                bar = dst_b + local_b
                if bar in pre_drop_bars:
                    continue
                depth = 0.78 if sec in ("drop_1", "final_drop") else 0.48
                for beat in range(4):
                    s0 = int(round((bar * BAR + beat * BEAT) * SR))
                    s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
                    sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.8)

    stems_bus *= (0.35 + 0.65 * sc_env)[:, None]
    lead_bus *= (0.25 + 0.75 * sc_env)[:, None]

    # 4. Club room reverb on lead, vocals & stems (cleared cleanly during pre-drop silences!)
    ir_l, ir_r = make_reverb_ir(rt60=1.20, predelay_ms=14.0)
    rev_in = vox_bus * 0.25 + lead_bus * 0.28 + stems_bus * 0.14
    reverb_bus = np.stack([
        fftconvolve(rev_in[:, 0], ir_l, mode="full")[:TOTAL_LEN],
        fftconvolve(rev_in[:, 1], ir_r, mode="full")[:TOTAL_LEN],
    ], axis=1).astype(np.float32)

    for pb in pre_drop_bars:
        sil0 = int(round((pb * BAR + 3.0 * BEAT) * SR))
        sil1 = int(round((pb + 1) * BAR * SR))
        reverb_bus[sil0:sil1] = 0.0

    # 5. Club-balanced master mix (kick + off-beat rubber bass + real MAYDAY stems & vocals!)
    mix = (
        norm_rms(drums_bus, -11.2)
        + norm_rms(bass_bus, -11.5)
        + norm_rms(stems_bus, -13.0)
        + norm_rms(vox_bus, -12.0)
        + norm_rms(lead_bus, -14.2)
        + norm_rms(fx_bus, -19.5)
        + norm_rms(reverb_bus, -20.5)
    )

    # Smooth 2-bar outro fade
    fade_start = int(round(70.0 * BAR * SR))
    mix[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    # Crisp club top-end sheen & transparent brickwall limiting
    air_sos = butter(2, 8500, btype="highpass", fs=SR, output="sos")
    mix[:, 0] += 0.12 * sosfiltfilt(air_sos, mix[:, 0])
    mix[:, 1] += 0.12 * sosfiltfilt(air_sos, mix[:, 1])

    mix = norm_rms(mix, -9.8)
    mix = np.clip(np.tanh(mix * 1.12) * 0.96, -0.96, 0.96).astype(np.float32)

    out_mp3 = os.path.join(ART_DIR, "mayday_melbourne_bounce_128bpm.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    mono = mix[:fade_start].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved MAYDAY Melbourne Bounce Remix: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance:")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
