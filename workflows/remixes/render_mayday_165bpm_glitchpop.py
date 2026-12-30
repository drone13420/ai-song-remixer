import os
import sys
import time
import numpy as np
import pyworld
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, sosfilt, fftconvolve

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/gotye_stems")
import render_maximalist_remix as rmr

MAY_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/mayday_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"

SR = 44100
BPM = 165.0
BEAT = 60.0 / BPM          # 0.363636 s
BAR = BEAT * 4.0           # 1.454545 s
STEP = BEAT / 4.0          # 1/16th = 0.090909 s
N_BARS = 92                # 133.82s (2:14)
TOTAL_LEN = int(round(N_BARS * BAR * SR))

rng = np.random.default_rng(165)


def time_stretch_150_to_165(stereo_150: np.ndarray, n_bars_src: int) -> np.ndarray:
    """Beat-slice 150 BPM stem cleanly onto 165 BPM grid (exact pitch preserved, smooth crossfades)."""
    src_beat = (60.0 / 150.0) * SR
    dst_beat = int(round(BEAT * SR))
    n_beats = n_bars_src * 4
    out = np.zeros((n_beats * dst_beat, 2), dtype=np.float32)
    fade = int(0.008 * SR)
    for b in range(n_beats):
        s0 = int(round(b * src_beat))
        s1 = min(len(stereo_150), s0 + dst_beat)
        seg = stereo_150[s0:s1].copy()
        if len(seg) < dst_beat:
            seg = np.pad(seg, ((0, dst_beat - len(seg)), (0, 0)))
        seg[:fade] *= np.linspace(0, 1, fade)[:, None]
        seg[-fade:] *= np.linspace(1, 0, fade)[:, None]
        out[b * dst_beat : (b + 1) * dst_beat] = seg
    return out


def hard_tune_chop_world(mono: np.ndarray, target_midi: float, formant_ratio: float) -> np.ndarray:
    """
    Hard-tune a pure vowel slice to EXACTLY `target_midi` Hz (0.0 cents error!) via WORLD,
    with bright PC Music formant shifting (`formant_ratio > 1.0`).
    """
    x = mono.astype(np.float64)
    f0, t = pyworld.dio(x, SR, frame_period=5.0)
    f0 = pyworld.stonemask(x, f0, t, SR)
    sp = pyworld.cheaptrick(x, f0, t, SR)
    ap = pyworld.d4c(x, f0, t, SR)
    target_hz = rmr.midi_hz(target_midi)
    # Lock EVERY voiced frame to exact target_hz (0.0 cents pitch error!)
    f0_new = np.where(f0 > 60.0, target_hz, 0.0)
    n_bins = sp.shape[1]
    old_idx = np.arange(n_bins, dtype=np.float64)
    src_idx = np.clip(old_idx / formant_ratio, 0, n_bins - 1)
    sp_new = np.empty_like(sp)
    for i in range(sp.shape[0]):
        sp_new[i] = np.interp(src_idx, old_idx, sp[i])
    y = pyworld.synthesize(f0_new, sp_new, ap, SR, frame_period=5.0)
    return y.astype(np.float32)


def pitch_bend_chop(sig: np.ndarray, start_ratio=1.0, end_ratio=1.25) -> np.ndarray:
    n = len(sig)
    t = np.linspace(0, 1, n)
    speed = start_ratio + (end_ratio - start_ratio) * (t ** 1.3)
    pos = np.cumsum(speed)
    pos = pos / (pos[-1] + 1e-9) * (n - 1)
    return np.interp(pos, np.arange(n), sig).astype(np.float32)


def synth_clipped_808(midi_note, dur=0.45, drive=5.5, glide_to=None):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f1 = rmr.midi_hz(midi_note)
    if glide_to is not None:
        f2 = rmr.midi_hz(glide_to)
        f = f1 + (f2 - f1) * (1.0 / (1.0 + np.exp(-16.0 * (t / dur - 0.35))))
    else:
        f = f1 * (1.0 + 1.8 * np.exp(-t / 0.012))
    ph = 2 * np.pi * np.cumsum(f) / SR
    sub = np.sin(ph) + 0.25 * np.sin(2.0 * ph)
    env = np.exp(-t / (dur * 0.85))
    sig = np.clip(np.tanh(sub * drive) * 1.15, -0.95, 0.95) * env
    sig[: int(0.003 * SR)] *= np.linspace(0, 1, int(0.003 * SR))
    sig[-int(0.015 * SR) :] *= np.linspace(1, 0, int(0.015 * SR))
    return sig.astype(np.float32)


def extract_tuned_chops_and_stems():
    adlib, _ = sf.read(os.path.join(MAY_DIR, "VOX_ADLIB_STEM_PM.wav"), dtype="float32")
    hook, _ = sf.read(os.path.join(MAY_DIR, "VOX_HOOK_LEAD_STEM_PM.wav"), dtype="float32")
    k1, _ = sf.read(os.path.join(MAY_DIR, "KEY_1_STEM_PM.wav"), dtype="float32")
    k3, _ = sf.read(os.path.join(MAY_DIR, "KEY_3_STEM_PM.wav"), dtype="float32")

    a_mono = adlib.mean(axis=1) if adlib.ndim == 2 else adlib
    h_mono = hook.mean(axis=1) if hook.ndim == 2 else hook

    def peak_slice(mono, t_lo, t_hi, dur_s=0.24):
        s0, s1 = int(t_lo * SR), int(t_hi * SR)
        seg = mono[s0:s1]
        win = int(dur_s * SR)
        idx = int(np.argmax(np.convolve(seg**2, np.ones(win), mode="valid")))
        return seg[idx : idx + win].copy()

    v1 = peak_slice(a_mono, 76.0, 78.5, 0.24)
    v2 = peak_slice(a_mono, 204.0, 206.5, 0.24)
    v3 = peak_slice(h_mono, 128.0, 130.5, 0.24)

    # Hard-tune EVERY soprano vocal chop to 0.0 cents exact Hz for BOTH Dmaj7/Bm7 AND F#maj9 bars!
    chops = {}
    for name, base_v, target_m, f_rat in [
        ("F#5", v3, 78, 1.30),
        ("G#5", v1, 80, 1.32),
        ("A5",  v2, 81, 1.32),  # For Dmaj7 / Bm7 bars!
        ("A#5", v1, 82, 1.33),  # For F# Major bars!
        ("B5",  v3, 83, 1.33),
        ("C#6", v1, 85, 1.35),
        ("D6",  v2, 86, 1.35),  # For Dmaj7 / Bm7 bars!
        ("D#6", v1, 87, 1.36),  # For F# Major bars!
        ("F#6", v3, 90, 1.38),
    ]:
        c = hard_tune_chop_world(base_v, target_midi=target_m, formant_ratio=f_rat)
        c = c[: int(0.16 * SR)]
        fade = int(0.010 * SR)
        c[:fade] *= np.linspace(0, 1, fade)
        c[-int(0.035 * SR) :] *= np.linspace(1, 0, int(0.035 * SR))
        chops[name] = rmr.norm_rms(c, -11.5)

    # Load true pitch-preserving ffmpeg atempo=1.1 time-stretched 165 BPM stems
    # (already trimmed from exact 150 BPM downbeat t0=0.090s) and strip ffmpeg WSOLA latency!
    k1_165, _ = sf.read(os.path.join(MAY_DIR, "KEY_1_165bpm.wav"), dtype="float32")
    k3_165, _ = sf.read(os.path.join(MAY_DIR, "KEY_3_165bpm.wav"), dtype="float32")
    k1_off = int(round(0.0240 * SR))  # 24.0 ms WSOLA latency
    k3_off = int(round(0.0155 * SR))  # 15.5 ms WSOLA latency
    k1_8b = k1_165[k1_off : k1_off + int(round(8 * BAR * SR))].copy()
    k3_4b = k3_165[k3_off : k3_off + int(round(4 * BAR * SR))].copy()
    fade = int(0.005 * SR)
    for seg in (k1_8b, k3_4b):
        seg[:fade] *= np.linspace(0, 1, fade)[:, None]
        seg[-fade:] *= np.linspace(1, 0, fade)[:, None]
    hp = butter(2, 240, btype="highpass", fs=SR, output="sos")
    k1_clean = np.stack([sosfiltfilt(hp, k1_8b[:, 0]), sosfiltfilt(hp, k1_8b[:, 1])], axis=1).astype(np.float32)
    k1_clean = rmr.norm_rms(k1_clean, -12.0)

    k3_clean = np.stack([sosfiltfilt(hp, k3_4b[:, 0]), sosfiltfilt(hp, k3_4b[:, 1])], axis=1).astype(np.float32)
    k3_clean = rmr.norm_rms(k3_clean, -13.0)
    return chops, k1_clean, k3_clean


def main():
    t0 = time.time()
    print("1. Hard-tuning Laura Brehm soprano chops (0.0 cents error) & preparing upfront MAYDAY stems...")
    chops, k1_clean, k3_clean = extract_tuned_chops_and_stems()
    print(f"   Ready in {time.time()-t0:.1f}s")

    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    synths_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    mayday_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)  # Dedicated upfront bus for MAYDAY stems!
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick_pop = rmr.synth_clipped_kick(0.28, punch_hz=210, sub_hz=46.25, drive=4.2, hardcore=False)
    kick_hc = rmr.synth_clipped_kick(0.32, punch_hz=245, sub_hz=46.25, drive=5.5, hardcore=True)
    snare_met = rmr.synth_metallic_snare(0.20, comb_hz=390.0, snap=1.2)
    snare_tight = rmr.synth_metallic_snare(0.12, comb_hz=620.0, snap=1.4)
    hat_c = rmr.synth_hat(0.038, False)
    hat_o = rmr.synth_hat(0.14, True)
    pipe_hi = rmr.synth_pipe_clang(73, 0.32)

    # EXACT MAYDAY 4-BAR HARMONY (100% locked to KEY_1_STEM_PM.wav!):
    # Bar 0: Dmaj7 (D-F#-A-C#)  | Bar 1: Bm7 (B-D-F#-G#) | Bar 2: F#maj9 (F#-A#-C#-G#) | Bar 3: F#maj9 (F#-A#-C#-G#)
    chords_saw = [
        [50, 54, 57, 61, 66, 69],  # Bar 0: Dmaj7
        [47, 50, 54, 59, 62, 66],  # Bar 1: Bm7
        [54, 58, 61, 66, 70, 73],  # Bar 2: F# Major
        [54, 58, 61, 66, 70, 73],  # Bar 3: F# Major
    ]
    roots_808 = [38, 35, 42, 42]   # D2, B1, F#2, F#2
    roots_fm  = [50, 47, 42, 49]   # D3, B2, F#2, C#3 turnaround
    # Chord-matched bell arps & soprano vocal chops per bar (ZERO clashing notes!)
    bells_by_bar = [
        [74, 78, 81, 85, 81, 78, 74, 81],  # Bar 0: Dmaj7 (D5, F#5, A5, C#6)
        [71, 74, 78, 83, 78, 74, 71, 78],  # Bar 1: Bm7   (B4, D5, F#5, B5)
        [78, 82, 85, 90, 85, 82, 80, 85],  # Bar 2: F#maj (F#5, A#5, C#6, F#6)
        [78, 82, 85, 87, 85, 82, 80, 78],  # Bar 3: F#maj (F#5, A#5, C#6, D#6)
    ]
    chops_by_bar = [
        ["F#5", "A5", "C#6", "D6", "C#6", "A5", "F#5", "A5"],   # Bar 0: Dmaj7
        ["F#5", "B5", "D6",  "B5", "A5",  "F#5","B5",  "C#6"],  # Bar 1: Bm7
        ["F#5", "A#5","C#6", "F#6","C#6", "A#5","G#5", "C#6"],  # Bar 2: F# Major
        ["F#5", "A#5","C#6", "D#6","C#6", "A#5","G#5", "F#5"],  # Bar 3: F# Major
    ]

    print("2. Synthesizing 92 bars @ 165 BPM locked 100% to MAYDAY's harmony...")

    # Place upfront MAYDAY KEY_1 & KEY_3 stems on aligned 4/8-bar boundaries!
    # Intro (bars 0-8), Build (bars 12-20), Drop 1 (bars 24-32 & 36-44), Final Drop (bars 64-72 & 76-84)!
    for start_b in (0, 12, 24, 36, 64, 76):
        rmr.add_stereo(mayday_bus, k1_clean, int(round(start_b * BAR * SR)), gain=1.0)
    for start_b in (4, 28, 68, 80):
        rmr.add_stereo(mayday_bus, k3_clean, int(round(start_b * BAR * SR)), gain=0.72)

    # ==================== 1. INTRO (Bars 0-12) ====================
    for bar in range(0, 12):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        fade = min(1.0, (bar + 1) / 3.0)
        for step in range(16):
            st = b0 + int(round(step * STEP * SR))
            if step in (0, 2, 4, 6, 8, 10, 12, 14):
                m = bells_by_bar[c_idx][(step // 2) % 8]
                rmr.add_stereo(synths_bus, rmr.synth_bell_pluck(m, 0.36, aquatic=False), st, gain=0.30 * fade, pan=np.sin(step * 0.9) * 0.7)
            if bar >= 4 and step in (0, 3, 6, 8, 11, 14):
                ck = chops_by_bar[c_idx][(step // 2) % 8]
                rmr.add_stereo(vox_bus, chops[ck], st, gain=0.52 * fade, pan=-np.cos(step) * 0.55)
        if bar >= 8:
            rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.95, bright=True), b0, gain=0.16 + 0.07 * (bar - 8))

    # ==================== 2. BUILD (Bars 12-24) ====================
    for bar in range(12, 24):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        prog = (bar - 12) / 12.0

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.94, bright=True), b0, gain=0.28 + 0.45 * prog)
        for s in (0, 4, 8, 12):
            rmr.add_stereo(bass_bus, rmr.synth_fm_donk(roots_fm[c_idx], STEP * 1.4, latex=True), b0 + int(round(s * STEP * SR)), gain=0.55 + 0.25 * prog)
        roll_n = 4 if bar < 16 else (8 if bar < 20 else 16)
        for k in range(roll_n):
            st = b0 + int(round((k / roll_n) * BAR * SR))
            rmr.add_stereo(drums_bus, snare_met if k % 2 == 0 else snare_tight, st, gain=0.35 + 0.55 * prog)
        for s in (0, 3, 6, 9, 12, 14):
            ck = chops_by_bar[c_idx][(s // 2) % 8]
            rmr.add_stereo(vox_bus, chops[ck], b0 + int(round(s * STEP * SR)), gain=0.56, pan=0.4 if s % 2 == 0 else -0.4)

    for gb in (22.0, 22.5, 23.0):
        gs = int(round(gb * BAR * SR))
        sl = synths_bus[gs : gs + int(STEP * SR)].copy()
        for rep in range(4):
            p = gs + rep * int(STEP * SR)
            synths_bus[p : p + len(sl)] = rmr.apply_bitcrush(sl, bits=5, downsample=7)
    sil0, sil1 = int(round(23.65 * BAR * SR)), int(round(24.0 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, mayday_bus, vox_bus):
        bus[sil0:sil1] = 0.0

    # ==================== 3. DROP 1 (Bars 24-44) ====================
    for bar in range(24, 44):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        r808 = roots_808[c_idx]
        rfm = roots_fm[c_idx]

        for s in (0, 4, 8, 12) if bar >= 32 else (0, 6, 10):
            rmr.add_stereo(drums_bus, kick_pop, b0 + int(round(s * STEP * SR)), gain=1.02)
        for beat in (1, 3):
            rmr.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.95)
        for s in range(16):
            if s % 2 == 0:
                rmr.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.36, pan=0.4 if s % 4 == 0 else -0.4)
            if s == 14:
                rmr.add_stereo(drums_bus, hat_o, b0 + int(round(s * STEP * SR)), gain=0.42, pan=-0.5)

        rmr.add_stereo(bass_bus, synth_clipped_808(r808, BEAT * 1.5, drive=5.5), b0, gain=1.0)
        rmr.add_stereo(bass_bus, rmr.synth_fm_donk(rfm, STEP * 1.5, latex=True), b0 + int(round(6 * STEP * SR)), gain=0.80, pan=-0.2)
        rmr.add_stereo(bass_bus, synth_clipped_808(r808, BEAT * 1.4, drive=5.8, glide_to=r808 + 7 if c_idx == 3 else None), b0 + int(round(10 * STEP * SR)), gain=0.98)

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.96, bright=True), b0, gain=0.72)
        for s in (0, 4, 8, 12):
            rmr.add_stereo(synths_bus, rmr.synth_bell_pluck(bells_by_bar[c_idx][(s // 2) % 8], 0.25), b0 + int(round(s * STEP * SR)), gain=0.28, pan=0.6 if s % 8 == 0 else -0.6)

        for s in (0, 2, 3, 6, 8, 10, 11, 14, 15):
            ck = chops_by_bar[c_idx][(s // 2) % 8]
            sig_c = chops[ck][: int(0.11 * SR)] if s in (2, 11, 15) else chops[ck]
            rmr.add_stereo(vox_bus, sig_c, b0 + int(round(s * STEP * SR)), gain=0.72, pan=np.sin(s * 1.2) * 0.45)

        if bar % 4 == 3:
            gs = b0 + int(round(12 * STEP * SR))
            sl = vox_bus[gs : gs + int(STEP * 0.5 * SR)].copy()
            for rep in range(6):
                p = gs + rep * int(STEP * 0.5 * SR)
                if p + len(sl) < TOTAL_LEN:
                    vox_bus[p : p + len(sl)] = rmr.apply_bitcrush(sl, bits=4, downsample=8)
                    synths_bus[p : p + len(sl)] = rmr.apply_bitcrush(synths_bus[p : p + len(sl)], bits=5, downsample=7)

    # ==================== 4. GLITCH BREAK (Bars 44-56) ====================
    for bar in range(44, 56):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        rfm = roots_fm[c_idx]

        rmr.add_stereo(drums_bus, kick_pop, b0, gain=0.95)
        rmr.add_stereo(drums_bus, snare_met, b0 + int(round(2 * BEAT * SR)), gain=0.92)
        rmr.add_stereo(drums_bus, pipe_hi, b0 + int(round(2 * BEAT * SR)), gain=0.58, pan=0.5)

        for s, oct_add in [(0, 0), (3, 12), (6, 7), (10, 0), (13, 12)]:
            rmr.add_stereo(bass_bus, rmr.synth_fm_donk(rfm + oct_add, STEP * 1.9, latex=True), b0 + int(round(s * STEP * SR)), gain=0.88)

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BEAT * 1.5, bright=True), b0, gain=0.48)

        for k, s in enumerate((0, 2, 4, 8, 10, 12)):
            ck = chops_by_bar[c_idx][(s // 2) % 8]
            warped = pitch_bend_chop(chops[ck], start_ratio=0.95 if k % 2 == 0 else 1.18, end_ratio=1.18 if k % 2 == 0 else 0.92)
            rmr.add_stereo(vox_bus, warped, b0 + int(round(s * STEP * SR)), gain=0.72, pan=-0.55 if k % 2 == 0 else 0.55)

        if bar % 2 == 1:
            g_a, g_b = b0 + int(round(6 * STEP * SR)), b0 + int(round(8 * STEP * SR))
            for bus in (drums_bus, bass_bus, synths_bus, mayday_bus, vox_bus):
                bus[g_a : g_a + int(0.03 * SR)] = rmr.apply_bitcrush(bus[g_a : g_a + int(0.03 * SR)], bits=4, downsample=10)
                bus[g_a + int(0.03 * SR) : g_b] = 0.0

    # ==================== 5. BUILD 2 (Bars 56-64) ====================
    for bar in range(56, 64):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        prog = (bar - 56) / 8.0

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.94, bright=True), b0, gain=0.40 + 0.48 * prog)
        div = 8 if bar < 59 else (16 if bar < 62 else 32)
        for k in range(div):
            st = b0 + int(round((k / div) * BAR * SR))
            rmr.add_stereo(drums_bus, snare_tight, st, gain=0.45 + 0.45 * prog)
            if k % 2 == 0:
                rmr.add_stereo(vox_bus, chops["F#6" if bar >= 61 else "C#6"][: int(0.07 * SR)], st, gain=0.58)
        if bar == 56:
            n_r = int(7.2 * BAR * SR)
            t_r = np.linspace(0, 1, n_r)
            f_sw = 220.0 * (2.0 ** (t_r * 3.8))
            rmr.add_stereo(fx_bus, (np.sin(2 * np.pi * np.cumsum(f_sw) / SR) * (t_r ** 1.6) * 0.35).astype(np.float32), b0, gain=0.7)

    ts0, ts1 = int(round(63.2 * BAR * SR)), int(round(63.75 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, mayday_bus, vox_bus):
        bus[ts0:ts1] = rmr.apply_tape_stop(bus[ts0:ts1])
        bus[ts1 : int(round(64.0 * BAR * SR))] = 0.0

    # ==================== 6. FINAL DROP (Bars 64-88) ====================
    for bar in range(64, 88):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        r808 = roots_808[c_idx]
        rfm = roots_fm[c_idx]

        for s in (0, 4, 8, 12):
            rmr.add_stereo(drums_bus, kick_hc if s in (0, 8) else kick_pop, b0 + int(round(s * STEP * SR)), gain=1.08)
        for beat in (1, 3):
            rmr.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.98)

        for s in range(16):
            st = b0 + int(round(s * STEP * SR))
            rmr.add_stereo(drums_bus, hat_c, st, gain=0.40, pan=0.45 if s % 2 == 0 else -0.45)
            if s in (6, 7, 13, 14, 15):
                rmr.add_stereo(drums_bus, hat_c, st + int(round(STEP * 0.5 * SR)), gain=0.38, pan=-0.5 if s % 2 == 0 else 0.5)

        rmr.add_stereo(bass_bus, synth_clipped_808(r808, BEAT * 1.6, drive=6.0), b0, gain=1.05)
        rmr.add_stereo(bass_bus, rmr.synth_fm_donk(rfm, STEP * 1.4, latex=True), b0 + int(round(6 * STEP * SR)), gain=0.88)
        rmr.add_stereo(bass_bus, synth_clipped_808(r808, BEAT * 1.5, drive=6.2, glide_to=r808 + 12 if c_idx == 3 else None), b0 + int(round(10 * STEP * SR)), gain=1.02)

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.96, bright=True), b0, gain=0.80)
        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord([m + 12 for m in chords_saw[c_idx][:3]], BAR * 0.96, bright=True), b0, gain=0.30)

        for s in (0, 2, 3, 5, 6, 8, 10, 11, 13, 14, 15):
            ck = chops_by_bar[c_idx][(s // 2) % 8]
            sig_c = chops[ck][: int(0.095 * SR)] if s in (2, 5, 11, 13, 15) else chops[ck]
            rmr.add_stereo(vox_bus, sig_c, b0 + int(round(s * STEP * SR)), gain=0.76, pan=np.cos(s * 1.5) * 0.55)
            if s in (0, 6, 10, 14):
                rmr.add_stereo(synths_bus, rmr.synth_bell_pluck(bells_by_bar[c_idx][(s // 2) % 8], 0.22), b0 + int(round(s * STEP * SR)), gain=0.30, pan=-np.cos(s) * 0.6)

        if bar % 2 == 1:
            gs = b0 + int(round(13 * STEP * SR))
            sl = vox_bus[gs : gs + int(STEP * 0.5 * SR)].copy()
            for rep in range(5):
                p = gs + rep * int(STEP * 0.5 * SR)
                if p + len(sl) < TOTAL_LEN:
                    vox_bus[p : p + len(sl)] = rmr.apply_bitcrush(sl, bits=4, downsample=9)
                    synths_bus[p : p + len(sl)] = rmr.apply_bitcrush(synths_bus[p : p + len(sl)], bits=5, downsample=8)

    # ==================== 7. OUTRO (Bars 88-92): Bitcrushed decay & abrupt digital cut ====================
    o0 = int(round(88.0 * BAR * SR))
    o_cut = int(round(91.0 * BAR * SR))
    b87_0 = int(round(87.0 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, mayday_bus, vox_bus):
        src_bar = bus[b87_0:o0].copy()
        decay_len = o_cut - o0
        tiled = np.tile(src_bar, (4, 1))[:decay_len]
        n_seg = 12
        seg_sz = decay_len // n_seg
        for i in range(n_seg):
            a, b = i * seg_sz, (i + 1) * seg_sz if i < n_seg - 1 else decay_len
            bits = max(2, int(round(7 - i * 0.45)))
            ds = int(4 + i * 2.4)
            gain_d = max(0.08, 1.0 - (i / n_seg) * 0.85)
            tiled[a:b] = rmr.apply_bitcrush(tiled[a:b], bits=bits, downsample=ds) * gain_d
        bus[o0:o_cut] = tiled
        bus[o_cut:] = 0.0

    # Sidechain pumping on supersaws, MAYDAY stems & vocals
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in list(range(24, 44)) + list(range(64, 88)):
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
            sc_env[s0:s1] = 1.0 - 0.78 * np.exp(-np.linspace(0, 1, s1 - s0) * 5.6)

    synths_bus *= sc_env[:, None]
    mayday_bus *= (0.30 + 0.70 * sc_env)[:, None]
    vox_bus *= (0.40 + 0.60 * sc_env)[:, None]

    # Carve a clean 700 Hz - 2.8 kHz pocket in supersaws so upfront MAYDAY stems shine through!
    pkt_sos = butter(2, [700, 2800], btype="bandpass", fs=SR, output="sos")
    synths_bus[:, 0] -= 0.30 * sosfiltfilt(pkt_sos, synths_bus[:, 0])
    synths_bus[:, 1] -= 0.30 * sosfiltfilt(pkt_sos, synths_bus[:, 1])

    ir_l, ir_r = rmr.make_reverb_ir(rt60=1.25, predelay_ms=14.0, hp=400.0, lp=12500.0)
    rev_in = synths_bus * 0.18 + mayday_bus * 0.22 + vox_bus * 0.26
    reverb_bus = np.stack([
        fftconvolve(rev_in[:, 0], ir_l, mode="full")[:TOTAL_LEN],
        fftconvolve(rev_in[:, 1], ir_r, mode="full")[:TOTAL_LEN],
    ], axis=1).astype(np.float32)
    reverb_bus[sil0:sil1] = 0.0
    reverb_bus[ts1 : int(round(64.0 * BAR * SR))] = 0.0
    reverb_bus[o_cut:] = 0.0

    # Balanced upfront mix — MAYDAY stems right alongside the lead!
    mix = (
        rmr.norm_rms(drums_bus, -11.5)
        + rmr.norm_rms(bass_bus, -12.5)
        + rmr.norm_rms(mayday_bus, -12.5)
        + rmr.norm_rms(synths_bus, -14.2)
        + rmr.norm_rms(vox_bus, -12.5)
        + rmr.norm_rms(fx_bus, -18.0)
        + rmr.norm_rms(reverb_bus, -19.5)
    )
    mix[o_cut:] = 0.0

    air_sos = butter(2, 8000, btype="highpass", fs=SR, output="sos")
    mix[:o_cut, 0] += 0.16 * sosfiltfilt(air_sos, mix[:o_cut, 0])
    mix[:o_cut, 1] += 0.16 * sosfiltfilt(air_sos, mix[:o_cut, 1])

    mix[:o_cut] = rmr.norm_rms(mix[:o_cut], -9.0)
    mix[:o_cut] = np.clip(np.tanh(mix[:o_cut] * 1.15) * 0.96, -0.96, 0.96).astype(np.float32)
    mix[o_cut - 120 : o_cut] *= np.linspace(1, 0, 120)[:, None]

    out_mp3 = os.path.join(ART_DIR, "mayday_165bpm_v4_synced.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    mono = mix[:o_cut].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved v4 synced MAYDAY 165 BPM: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance:")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
