import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, sosfilt, fftconvolve, resample_poly

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/gotye_stems")
import render_maximalist_remix as rmr

MAY_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/mayday_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"

SR = 44100
BPM = 144.0
BEAT = 60.0 / BPM
BAR = BEAT * 4.0
STEP = BEAT / 4.0
N_BARS = 80
TOTAL_LEN = int(round(N_BARS * BAR * SR))

rng = np.random.default_rng(150)


def time_stretch_bar_grid(stereo_150: np.ndarray, n_bars_src: int) -> np.ndarray:
    """
    Re-slice a 150 BPM stem (1 bar = 1.600s) beat-by-beat onto our 144 BPM grid (1 bar = 1.6667s)
    preserving exact F# minor pitch without detuning!
    """
    src_beat = int(round((60.0 / 150.0) * SR))
    dst_beat = int(round(BEAT * SR))
    n_beats = n_bars_src * 4
    out = np.zeros((n_beats * dst_beat, 2), dtype=np.float32)
    fade = int(0.012 * SR)
    for b in range(n_beats):
        s0 = b * src_beat
        s1 = min(len(stereo_150), s0 + dst_beat)
        seg = stereo_150[s0:s1].copy()
        if len(seg) < dst_beat:
            seg = np.pad(seg, ((0, dst_beat - len(seg)), (0, 0)))
        seg[:fade] *= np.linspace(0, 1, fade)[:, None]
        seg[-fade:] *= np.linspace(1, 0, fade)[:, None]
        out[b * dst_beat : (b + 1) * dst_beat] = seg
    return out


def extract_mayday_chops():
    adlib, _ = sf.read(os.path.join(MAY_DIR, "VOX_ADLIB_STEM_PM.wav"), dtype="float32")
    hook, _ = sf.read(os.path.join(MAY_DIR, "VOX_HOOK_LEAD_STEM_PM.wav"), dtype="float32")
    k1, _ = sf.read(os.path.join(MAY_DIR, "KEY_1_STEM_PM.wav"), dtype="float32")
    k2, _ = sf.read(os.path.join(MAY_DIR, "KEY_2_STEM_PM.wav"), dtype="float32")
    k3, _ = sf.read(os.path.join(MAY_DIR, "KEY_3_STEM_PM.wav"), dtype="float32")

    a_mono = adlib.mean(axis=1) if adlib.ndim == 2 else adlib
    h_mono = hook.mean(axis=1) if hook.ndim == 2 else hook

    # Find peak sustained vowel centers inside Laura Brehm's adlib stem (76-78s, 140-142s, 204-206s -> Ab4 = MIDI 68!)
    def peak_slice(mono, t_lo, t_hi, dur_s=0.28):
        s0, s1 = int(t_lo * SR), int(t_hi * SR)
        seg = mono[s0:s1]
        win = int(dur_s * SR)
        # Find loudest window
        e = np.convolve(seg**2, np.ones(win), mode="valid")
        idx = int(np.argmax(e))
        return seg[idx : idx + win].copy()

    v1 = peak_slice(a_mono, 76.0, 78.5, 0.28)    # Pure soaring adlib vowel (~G#4 = 68)
    v2 = peak_slice(a_mono, 204.0, 206.5, 0.28)  # Pure soaring adlib vowel (~G#4 = 68)
    v3 = peak_slice(h_mono, 128.0, 130.5, 0.26)  # Pure sustained hook vowel (~F#4 = 66)
    scream_raw = peak_slice(a_mono, 75.8, 79.0, 1.35)

    # Crystalline pitched-up synthetic soprano vocal chops tuned to F# minor!
    # v1/v2 are G#4 (68) -> E5 (+8), F#5 (+10), A5 (+13), B5 (+15), C#6 (+17)
    soprano_chops = {}
    for name, base_v, p_st, f_rat in [
        ("E5",  v1, 8.0,  1.26),
        ("F#5", v1, 10.0, 1.28),
        ("A5",  v2, 13.0, 1.30),
        ("B5",  v3, 17.0, 1.28),
        ("C#6", v2, 17.0, 1.32),
    ]:
        c = rmr.formant_pitch_shift_world(base_v, pitch_st=p_st, formant_ratio=f_rat)
        c = c[: int(0.18 * SR)]
        fade = int(0.012 * SR)
        c[:fade] *= np.linspace(0, 1, fade)
        c[-int(0.04 * SR) :] *= np.linspace(1, 0, int(0.04 * SR))
        soprano_chops[name] = rmr.norm_rms(c, -12.0)

    # Smooth soulful R&B vocal chops (warm formant 1.08x)
    soul_chops = {}
    for name, base_v, p_st in [("F#4", v1, -2.0), ("A4", v1, 1.0), ("B4", v2, 3.0), ("C#5", v2, 5.0), ("E5", v3, 10.0)]:
        c = rmr.formant_pitch_shift_world(base_v, pitch_st=p_st, formant_ratio=1.08)
        fade = int(0.025 * SR)
        c[:fade] *= np.linspace(0, 1, fade)
        c[-int(0.06 * SR) :] *= np.linspace(1, 0, int(0.06 * SR))
        soul_chops[name] = rmr.norm_rms(c, -13.0)

    # Raw heavily distorted wordless Laura Brehm scream (+5 st -> C#5 in F# minor!)
    sc = rmr.formant_pitch_shift_world(scream_raw, pitch_st=5.0, formant_ratio=1.12)
    sc = rmr.norm_rms(sc, -10.0)
    sc_dist = np.tanh(sc * 5.8) * 0.85
    bp = butter(2, [700, 6800], btype="bandpass", fs=SR, output="sos")
    sc_dist = rmr.norm_rms(sosfiltfilt(bp, sc_dist).astype(np.float32), -11.0)
    sc_dist[: int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))
    sc_dist[-int(0.08 * SR) :] *= np.linspace(1, 0, int(0.08 * SR))

    # Time-aligned MAYDAY melodic stems (beat-sliced 150 -> 144 BPM preserving exact pitch!)
    # KEY_1 opening 8 bars (0.0 - 12.8s @ 150 BPM) -> iconic MAYDAY lead motif!
    key1_8b = rmr.norm_rms(time_stretch_bar_grid(k1[: int(13.0 * SR)], 8), -14.5)
    # KEY_2 4-bar synth/arp at 172.8s (bar 108 @ 150 BPM)
    s_k2 = int(round(108 * 1.6 * SR))
    key2_4b = rmr.norm_rms(time_stretch_bar_grid(k2[s_k2 : s_k2 + int(6.6 * SR)], 4), -15.0)
    # KEY_3 4-bar accent at 6.4s (bar 4 @ 150 BPM)
    s_k3 = int(round(4 * 1.6 * SR))
    key3_4b = rmr.norm_rms(time_stretch_bar_grid(k3[s_k3 : s_k3 + int(6.6 * SR)], 4), -15.5)

    return soprano_chops, soul_chops, sc_dist, key1_8b, key2_4b, key3_4b


def main():
    t0 = time.time()
    print("1. Extracting Laura Brehm wordless vocal chops & beat-locked MAYDAY KEY stems...")
    sop_chops, soul_chops, scream_dist, key1_8b, key2_4b, key3_4b = extract_mayday_chops()
    print(f"   Extracted MAYDAY chops & stems in {time.time()-t0:.1f}s")

    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    synths_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    kick_house = rmr.synth_clipped_kick(0.32, punch_hz=185, sub_hz=46.25, drive=3.6, hardcore=False)
    kick_hc = rmr.synth_clipped_kick(0.36, punch_hz=235, sub_hz=46.25, drive=5.4, hardcore=True)
    snare_met = rmr.synth_metallic_snare(0.22, comb_hz=330.0)
    snare_tight = rmr.synth_metallic_snare(0.14, comb_hz=540.0, snap=1.3)
    perc_p1 = rmr.synth_plastic_perc(0.05, 1650.0)
    perc_p2 = rmr.synth_plastic_perc(0.06, 960.0)
    hat_c = rmr.synth_hat(0.05, False)
    hat_o = rmr.synth_hat(0.16, True)
    pipe_f = rmr.synth_pipe_clang(66, 0.42)
    pipe_c = rmr.synth_pipe_clang(73, 0.38)

    # F# minor MAYDAY-inspired progression: F#m9 -> Dmaj9 -> Aadd9 -> E6 (classic uplifting glitch-hop / rave progression!)
    chords_rnb = [
        [54, 57, 61, 64, 68],  # F#m9
        [50, 54, 57, 61, 64],  # Dmaj9
        [57, 61, 64, 68, 71],  # Amaj9
        [52, 56, 59, 61, 64],  # E6
    ]
    chords_saw = [
        [54, 61, 66, 69, 73],  # F#m
        [50, 57, 62, 66, 69],  # D
        [57, 64, 69, 73, 76],  # A
        [52, 59, 64, 68, 71],  # E
    ]
    bass_roots = [42, 38, 45, 40]  # F#2, D2, A2, E2
    hook_8bit = [73, 76, 78, 76, 73, 71, 69, 73, 76, 78, 81, 78, 76, 73, 71, 69]
    sop_keys = ["C#6", "A5", "F#5", "B5", "A5", "C#6", "E5", "F#5"]
    soul_keys = ["C#5", "A4", "F#4", "B4", "E5", "C#5", "A4", "F#4"]

    print("2. Synthesizing 80 bars @ 144 BPM in F# minor with MAYDAY stems...")

    # ==================== INTRO (Bars 0-12) ====================
    # Drop MAYDAY's real iconic KEY_1 opening riff at bar 2 (spanning bars 2-10) + KEY_3 accent at bar 6!
    rmr.add_stereo(synths_bus, key1_8b, int(round(2 * BAR * SR)), gain=0.68)
    rmr.add_stereo(synths_bus, key3_4b, int(round(6 * BAR * SR)), gain=0.45)

    for bar in range(0, 12):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        fade_in = min(1.0, (bar + 1) / 3.0)
        rmr.add_stereo(synths_bus, rmr.synth_epiano_chord(chords_rnb[c_idx], BAR * 0.96), b0, gain=0.58 * fade_in)

        for step in range(16):
            st = b0 + int(round(step * STEP * SR))
            if step in (0, 3, 6, 10, 14):
                m = hook_8bit[(bar * 4 + step) % len(hook_8bit)]
                rmr.add_stereo(synths_bus, rmr.synth_bell_pluck(m, 0.45, aquatic=(step % 2 == 0)), st, gain=0.28 * fade_in, pan=np.sin(step * 0.8) * 0.65)
            if bar >= 4:
                arp_m = chords_saw[c_idx][step % len(chords_saw[c_idx])] + (12 if step % 4 == 3 else 0)
                rmr.add_stereo(synths_bus, rmr.synth_8bit_arp(arp_m, STEP * 0.85), st, gain=0.17, pan=-0.55 if step % 2 == 0 else 0.55)

        if bar >= 6:
            for step in (0, 3, 6, 8, 11, 14):
                st = b0 + int(round(step * STEP * SR))
                rmr.add_stereo(vox_bus, sop_chops[sop_keys[(bar * 3 + step) % len(sop_keys)]], st, gain=0.50, pan=np.cos(step) * 0.5)

    # ==================== VERSE / BUILD (Bars 12-28) ====================
    # Layer MAYDAY KEY_2 synth motif during the UKG build (bars 12-16 & 20-24)!
    rmr.add_stereo(synths_bus, key2_4b, int(round(12 * BAR * SR)), gain=0.52)
    rmr.add_stereo(synths_bus, key2_4b, int(round(20 * BAR * SR)), gain=0.55)

    for bar in range(12, 28):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        prog = (bar - 12) / 16.0

        if bar == 27:
            for k in range(10):
                st = b0 + int(round(k * STEP * 0.75 * SR))
                rmr.add_stereo(drums_bus, snare_tight, st, gain=0.55 + 0.04 * k)
                rmr.add_stereo(vox_bus, sop_chops["C#6"], st, gain=0.48)
            continue

        if bar < 20:
            for s in (0, 10):
                rmr.add_stereo(drums_bus, kick_house, b0 + int(round(s * STEP * SR)), gain=0.82)
            for s in (4, 12):
                rmr.add_stereo(drums_bus, snare_tight, b0 + int(round(s * STEP * SR)), gain=0.68)
            for s in (2, 5, 7, 9, 11, 14, 15):
                rmr.add_stereo(drums_bus, perc_p1 if s % 2 == 0 else perc_p2, b0 + int(round(s * STEP * SR)), gain=0.42, pan=(0.4 if s % 3 == 0 else -0.4))
                rmr.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.35, pan=0.35)
        else:
            for beat in range(4):
                rmr.add_stereo(drums_bus, kick_house, b0 + int(round(beat * BEAT * SR)), gain=0.90)
            roll_div = 4 if bar < 24 else (8 if bar < 26 else 16)
            for k in range(roll_div):
                st = b0 + int(round((k / roll_div) * BAR * SR))
                rmr.add_stereo(drums_bus, snare_met if k % 2 == 0 else snare_tight, st, gain=0.35 + 0.45 * prog)

        root = bass_roots[c_idx]
        for s in (0, 3, 6, 8, 11, 14):
            m = root + (12 if s in (6, 14) else (7 if s == 11 else 0))
            rmr.add_stereo(bass_bus, rmr.synth_fm_donk(m, STEP * 1.4, latex=True), b0 + int(round(s * STEP * SR)), gain=0.72)

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.92, bright=True), b0, gain=0.25 + 0.48 * prog)

        for s in (0, 6, 10, 14):
            rmr.add_stereo(vox_bus, sop_chops[sop_keys[(bar * 2 + s) % len(sop_keys)]], b0 + int(round(s * STEP * SR)), gain=0.52, pan=-0.35 if s % 4 == 0 else 0.35)

        if bar == 24:
            n_r = int(3.0 * BAR * SR)
            t_r = np.linspace(0, 1, n_r)
            noise_r = rng.standard_normal(n_r) * (t_r ** 2.2) * 0.45
            bp_r = butter(2, [900, 7500], btype="bandpass", fs=SR, output="sos")
            rmr.add_stereo(fx_bus, sosfilt(bp_r, noise_r).astype(np.float32), b0, gain=0.65)

    # Bitcrushed stutter + tape-stop + dead silence before Drop!
    stut_s = int(round(26.5 * BAR * SR))
    slice_16 = synths_bus[stut_s : stut_s + int(STEP * SR)].copy()
    for rep in range(8):
        p = stut_s + rep * int(STEP * SR)
        if p + len(slice_16) < TOTAL_LEN:
            synths_bus[p : p + len(slice_16)] = rmr.apply_bitcrush(slice_16, bits=5, downsample=6)

    ts0, ts1 = int(round(26.95 * BAR * SR)), int(round(27.55 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, vox_bus):
        bus[ts0:ts1] = rmr.apply_tape_stop(bus[ts0:ts1])
        bus[ts1 : int(round(28.0 * BAR * SR))] = 0.0

    # ==================== CHORUS / DROP (Bars 28-48) ====================
    # Weave MAYDAY KEY_1 high-passed over Drop 1B (bar 36-44) for instant recognition!
    hp_k1 = butter(2, 550, btype="highpass", fs=SR, output="sos")
    k1_hi = np.stack([sosfiltfilt(hp_k1, key1_8b[:, 0]), sosfiltfilt(hp_k1, key1_8b[:, 1])], axis=1).astype(np.float32)
    rmr.add_stereo(synths_bus, k1_hi, int(round(36 * BAR * SR)), gain=0.58)

    for bar in range(28, 48):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]
        is_second_half = bar >= 38

        for beat in range(4):
            rmr.add_stereo(drums_bus, kick_hc if (is_second_half or beat == 0) else kick_house, b0 + int(round(beat * BEAT * SR)), gain=1.05)
        for beat in (1, 3):
            rmr.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.92)
        for s in range(16):
            if s % 4 == 2:
                rmr.add_stereo(drums_bus, hat_o, b0 + int(round(s * STEP * SR)), gain=0.45, pan=0.45 if s == 2 else -0.45)
            elif s % 2 == 1:
                rmr.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.32, pan=-0.3)

        rmr.add_stereo(bass_bus, rmr.synth_french_electro_stab(root, STEP * 2.2, drive=4.8), b0, gain=0.95)
        rmr.add_stereo(bass_bus, rmr.synth_fm_donk(root + 12, STEP * 1.5, latex=True), b0 + int(round(3 * STEP * SR)), gain=0.88, pan=-0.25)
        rmr.add_stereo(bass_bus, rmr.synth_midtempo_growl(root, STEP * 2.5), b0 + int(round(6 * STEP * SR)), gain=0.82)
        rmr.add_stereo(bass_bus, rmr.synth_gliding_808(root - 12, root - 5 if bar % 2 == 0 else root - 10, STEP * 3.5), b0 + int(round(9 * STEP * SR)), gain=0.95)
        rmr.add_stereo(bass_bus, rmr.synth_french_electro_stab(root + 7, STEP * 1.8, drive=5.2), b0 + int(round(13 * STEP * SR)), gain=0.88, pan=0.25)

        rmr.add_stereo(drums_bus, pipe_f if bar % 2 == 0 else pipe_c, b0 + int(round(5 * STEP * SR)), gain=0.72, pan=-0.6)
        if bar % 2 == 1:
            rmr.add_stereo(fx_bus, rmr.synth_laser_zap(4400, 150, 0.14), b0 + int(round(14 * STEP * SR)), gain=0.58, pan=0.65)

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.95, bright=True), b0, gain=0.78)

        lead_pat = [(0, 73), (2, 76), (3, 78), (6, 76), (8, 73), (10, 71), (12, 69), (14, 73)]
        for s, m in lead_pat:
            if is_second_half or s in (0, 3, 6, 10, 14):
                rmr.add_stereo(synths_bus, rmr.synth_rave_lead(m + (12 if is_second_half and s == 3 else 0), STEP * 1.6, screech=True), b0 + int(round(s * STEP * SR)), gain=0.45, pan=np.sin(s) * 0.45)

        for s in (0, 3, 6, 8, 10, 12, 14, 15):
            if s in (14, 15) and bar % 2 == 0:
                continue
            rmr.add_stereo(vox_bus, sop_chops[sop_keys[(bar + s) % len(sop_keys)]], b0 + int(round(s * STEP * SR)), gain=0.65, pan=-0.4 if s % 2 == 0 else 0.4)

        if bar in (28, 36, 44):
            rmr.add_stereo(vox_bus, scream_dist, b0, gain=0.80)

    # ==================== BRIDGE / BREAK (Bars 48-62) ====================
    # Glossy breakdown with MAYDAY KEY_1 & KEY_3 + soulful Laura Brehm chops + future-funk UKG!
    rmr.add_stereo(synths_bus, key1_8b, int(round(48 * BAR * SR)), gain=0.52)
    rmr.add_stereo(synths_bus, key3_4b, int(round(56 * BAR * SR)), gain=0.45)

    for bar in range(48, 62):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.96, bright=True), b0, gain=0.60)
        rmr.add_stereo(synths_bus, rmr.synth_epiano_chord(chords_rnb[c_idx], BAR * 0.96), b0, gain=0.50)

        if bar >= 50:
            for s in (0, 4, 8, 12) if bar >= 54 else (0, 10):
                rmr.add_stereo(drums_bus, kick_house, b0 + int(round(s * STEP * SR)), gain=0.78)
            for s in (4, 12):
                rmr.add_stereo(drums_bus, snare_tight, b0 + int(round(s * STEP * SR)), gain=0.65)
            for s in range(16):
                if s % 2 == 1:
                    rmr.add_stereo(drums_bus, hat_c, b0 + int(round(s * STEP * SR)), gain=0.32, pan=0.35 if s % 4 == 1 else -0.35)
                if s in (3, 7, 11, 14):
                    rmr.add_stereo(drums_bus, perc_p1, b0 + int(round(s * STEP * SR)), gain=0.35, pan=-0.45)
            for s in (0, 3, 6, 8, 10, 14):
                rmr.add_stereo(bass_bus, rmr.synth_fm_donk(root + (12 if s in (6, 14) else 0), STEP * 1.4, latex=False), b0 + int(round(s * STEP * SR)), gain=0.65)

        for s, m in [(0, 73), (3, 76), (6, 78), (10, 76), (12, 73), (14, 71)]:
            rmr.add_stereo(synths_bus, rmr.synth_rave_lead(m, STEP * 1.8, screech=False), b0 + int(round(s * STEP * SR)), gain=0.36, pan=0.35)

        for s in (0, 4, 8, 11):
            rmr.add_stereo(vox_bus, soul_chops[soul_keys[(bar * 2 + s // 4) % len(soul_keys)]], b0 + int(round(s * STEP * SR)), gain=0.68, pan=-0.25 if s % 8 == 0 else 0.25)

    # ==================== OUTRO / DARIACORE SURGE (Bars 62-80) ====================
    for bar in range(62, 76):
        b0 = int(round(bar * BAR * SR))
        c_idx = bar % 4
        root = bass_roots[c_idx]

        if bar in (68, 69):
            rmr.add_stereo(drums_bus, kick_hc, b0, gain=1.15)
            rmr.add_stereo(drums_bus, snare_met, b0 + int(round(2 * BEAT * SR)), gain=1.15)
            rmr.add_stereo(drums_bus, pipe_f, b0 + int(round(2 * BEAT * SR)), gain=0.85)
            rmr.add_stereo(bass_bus, rmr.synth_midtempo_growl(root - 12, BEAT * 2.0), b0, gain=1.05)
            rmr.add_stereo(bass_bus, rmr.synth_gliding_808(root - 5, root - 12, BEAT * 1.9), b0 + int(round(2 * BEAT * SR)), gain=1.05)
            rmr.add_stereo(vox_bus, scream_dist, b0, gain=0.82)
            continue

        for beat in range(4):
            rmr.add_stereo(drums_bus, kick_hc, b0 + int(round(beat * BEAT * SR)), gain=1.10)
        for beat in (1, 3):
            rmr.add_stereo(drums_bus, snare_met, b0 + int(round(beat * BEAT * SR)), gain=0.95)
        for s in (2, 7, 11, 15):
            rmr.add_stereo(drums_bus, pipe_c if s % 2 == 0 else pipe_f, b0 + int(round(s * STEP * SR)), gain=0.68, pan=np.sin(s * 2) * 0.7)

        for s in (0, 2, 4, 7, 9, 12, 14):
            if s % 4 == 0:
                rmr.add_stereo(bass_bus, rmr.synth_french_electro_stab(root + (7 if s == 12 else 0), STEP * 1.6, drive=5.5), b0 + int(round(s * STEP * SR)), gain=0.92)
            elif s % 3 == 0:
                rmr.add_stereo(bass_bus, rmr.synth_gliding_808(root - 12, root, STEP * 2.2), b0 + int(round(s * STEP * SR)), gain=0.90)
            else:
                rmr.add_stereo(bass_bus, rmr.synth_fm_donk(root + 12, STEP * 1.2, latex=True), b0 + int(round(s * STEP * SR)), gain=0.85, pan=-0.3 if s < 8 else 0.3)

        rmr.add_stereo(synths_bus, rmr.synth_supersaw_chord(chords_saw[c_idx], BAR * 0.94, bright=True), b0, gain=0.75)
        for s in range(0, 16, 2):
            rmr.add_stereo(vox_bus, sop_chops[sop_keys[(bar * 5 + s) % len(sop_keys)]][: int(0.09 * SR)], b0 + int(round(s * STEP * SR)), gain=0.68, pan=np.cos(s * 1.3) * 0.65)
            rmr.add_stereo(synths_bus, rmr.synth_rave_lead(hook_8bit[(bar + s) % len(hook_8bit)] + 12, STEP * 1.1, screech=True), b0 + int(round(s * STEP * SR)), gain=0.38, pan=-np.cos(s) * 0.5)
        if bar % 2 == 0:
            rmr.add_stereo(fx_bus, rmr.synth_laser_zap(5200, 140, 0.12), b0 + int(round(13 * STEP * SR)), gain=0.62, pan=-0.65)
        if bar == 62:
            rmr.add_stereo(vox_bus, scream_dist, b0, gain=0.85)

    # Bitcrushed pitch-glitch shred on Bar 75 -> Abrupt cut to shimmering pads & radio static (Bars 76-80)!
    g0, g1 = int(round(75.0 * BAR * SR)), int(round(76.0 * BAR * SR))
    for bus in (drums_bus, bass_bus, synths_bus, vox_bus):
        seg = bus[g0:g1].copy()
        out_g = np.zeros_like(seg)
        pos, chunk_sz = 0, int(0.11 * SR)
        while pos < len(seg):
            sl_c = rmr.apply_bitcrush(seg[pos : pos + chunk_sz], bits=4, downsample=10)
            end = min(len(seg), pos + len(sl_c))
            out_g[pos:end] = sl_c[: end - pos]
            pos += chunk_sz
            chunk_sz = max(int(0.018 * SR), int(chunk_sz * 0.84))
        bus[g0:g1] = out_g

    out_s0 = int(round(76.0 * BAR * SR))
    out_len = TOTAL_LEN - out_s0
    t_out = np.arange(out_len) / SR
    pad_out = rmr.synth_supersaw_chord([54, 61, 66, 68, 73, 76], out_len / SR, bright=False)
    lp_pad = butter(2, 1800, btype="lowpass", fs=SR, output="sos")
    pad_out[:, 0] = sosfiltfilt(lp_pad, pad_out[:, 0])
    pad_out[:, 1] = sosfiltfilt(lp_pad, pad_out[:, 1])
    pad_out *= (np.exp(-t_out / 2.6) * (1.0 - np.exp(-t_out / 0.15)))[:, None] * 0.55

    static = rng.standard_normal((out_len, 2)).astype(np.float32)
    bp_st = butter(2, [900, 4800], btype="bandpass", fs=SR, output="sos")
    static[:, 0] = sosfilt(bp_st, static[:, 0])
    static[:, 1] = sosfilt(bp_st, static[:, 1])
    crackle = (rng.random(out_len) > 0.997).astype(np.float32) * rng.uniform(-0.8, 0.8, out_len)
    static[:, 0] += crackle
    static[:, 1] += crackle * 0.7
    static *= (0.14 * np.exp(-t_out / 3.8))[:, None]
    fx_bus[out_s0:] += pad_out + static

    # Sidechain pumping + glossy reverb + brickwall master
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for bar in range(28, 76):
        if bar in (48, 49, 68, 69):
            continue
        depth = 0.82 if (28 <= bar < 48 or bar >= 62) else 0.58
        for beat in range(4):
            s0 = int(round((bar * BAR + beat * BEAT) * SR))
            s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
            sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0, 1, s1 - s0) * 5.2)

    synths_bus *= sc_env[:, None]
    vox_bus *= (0.35 + 0.65 * sc_env)[:, None]

    ir_l, ir_r = rmr.make_reverb_ir(rt60=1.45, predelay_ms=16.0, hp=350.0, lp=11000.0)
    rev_in = synths_bus * 0.22 + vox_bus * 0.28
    reverb_bus = np.stack([
        fftconvolve(rev_in[:, 0], ir_l, mode="full")[:TOTAL_LEN],
        fftconvolve(rev_in[:, 1], ir_r, mode="full")[:TOTAL_LEN],
    ], axis=1).astype(np.float32)
    reverb_bus[ts1 : int(round(28.0 * BAR * SR))] = 0.0
    reverb_bus[out_s0 : out_s0 + int(0.08 * SR)] *= np.linspace(1, 0, int(0.08 * SR))[:, None]

    mix = (
        rmr.norm_rms(drums_bus, -11.5)
        + rmr.norm_rms(bass_bus, -12.5)
        + rmr.norm_rms(synths_bus, -13.8)
        + rmr.norm_rms(vox_bus, -13.0)
        + rmr.norm_rms(fx_bus, -17.5)
        + rmr.norm_rms(reverb_bus, -19.5)
    )
    mix[out_s0:] = fx_bus[out_s0:] * 0.95

    air_sos = butter(2, 8500, btype="highpass", fs=SR, output="sos")
    mix[:, 0] += 0.14 * sosfiltfilt(air_sos, mix[:, 0])
    mix[:, 1] += 0.14 * sosfiltfilt(air_sos, mix[:, 1])

    mix = rmr.norm_rms(mix, -9.2)
    mix = np.clip(np.tanh(mix * 1.15) * 0.96, -0.96, 0.96).astype(np.float32)

    out_mp3 = os.path.join(ART_DIR, "mayday_maximalist_144bpm_remix.mp3")
    sf.write(out_mp3, mix, SR, format="MP3", compression_level=0.8)

    mono = mix[:out_s0].mean(axis=1)
    fft = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / SR)
    tot = fft.sum() + 1e-12
    print(f"\nSaved MAYDAY maximalist remix: {out_mp3} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time()-t0:.1f}s")
    print("Master spectral balance:")
    for name, lo, hi in [("sub <100", 0, 100), ("low 100-300", 100, 300), ("mid 300-2k", 300, 2000), ("pres 2k-6k", 2000, 6000), ("air 6k+", 6000, 22050)]:
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {name:12s}: {100*fft[m].sum()/tot:5.1f}%")


if __name__ == "__main__":
    main()
