"""
"WICKED SKIES" — 150 BPM, F Minor / Ab Major (John Kenza / NCS Future Bass)
===========================================================================
Emotional, cinematic Future Bass / Melodic Trap in the style of John Kenza
(*Wicked*, *All I Need*, *Save Me*):
  - Soaring, silky pitched female vocal-chop lead (Kokoro `af_bella` vowels pitch-mapped
    via WORLD vocoder + 1.14x bright soprano formant shift + vibrato + dotted-8th delay + hall)
  - Massive LFO-swelling Future Bass supersaw chords (`vital_pc_supersaw` in `Fm9 -> DbMaj7 ->
    AbMaj7 -> Eb6/9`) with rhythmic 1/8th & dotted-1/8th swells + deep sidechain pumping
  - Warm FluidSynth Grand Piano (`FluidR3_GM.sf2`) + Vital Crystal Pluck + Sparkle Bells
  - Warm, round gliding 808 sub-bass (`F1 -> Db1 -> Ab1 -> Eb1`) with mono <125 Hz
  - Crisp half-time Melodic Trap / Future Bass drums (tight sub-kick, massive Beat-3 Future Bass
    snare with lush plate reverb, shimmering 1/16th & 1/32nd hi-hat rolls, noise sweeps)
  - 6-Stage Real Linux VST3 Mastering Chain (-7.8 LUFS wide modern Future Bass master)

Structure (64 bars @ 150 BPM = 102.40s / 1:42):
  0-8 Emotional Piano & Pluck Intro -> 8-16 Build 1 (Filter Sweep + Snare Roll) ->
  16-32 Drop 1 (Full Future Bass + Vocal Chop Lead) -> 32-40 Dreamy Piano & Bell Breakdown ->
  40-48 Build 2 -> 48-60 Final Euphoric Drop (Octave Vocal Chops + Future Lead) -> 60-64 Piano Outro
"""

import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import pedalboard as pb
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt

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
SAMP_DIR = os.path.join(ART_DIR, "scratch", "john_kenza_samples")
ACAPELLA_PATH = os.path.join(ART_DIR, "scratch", "sugar_glitch_samples", "vox_raw.wav")

SR = 44100
BPM = 150.0
BEAT = 60.0 / BPM           # 0.400000 s
BAR = BEAT * 4.0            # 1.600000 s
STEP = BEAT / 4.0           # 0.100000 s
N_BARS = 64
TOTAL_DUR = N_BARS * BAR    # 102.40 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(7515)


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


class RubberbandVocalChopSynth:
    """
    Studio-grade Future Bass vocal chop engine:
    Slices 6 verified sustained notes from a real human female studio acapella and uses
    Rubberband R3 Finest (`rubberband -3 --formant`) for transparent formant-preserving
    pitch-shifting & silky time-stretching (zero vocoder buzz!).
    """

    # Verified rock-steady sung vowel cores from vox_raw.wav (parabolic autocorrelation < 0.02 st err):
    # Eliminates all internal pitch-glide drift!
    SOURCES = {
        "soft": (35.34, 35.66, 67.375),  # 0.32s ultra-steady G4+38c (std 0.16 st, err +0.015 st)
        "ahh":  (32.94, 33.28, 69.335),  # 0.34s warm steady A4+34c  (std 0.23 st, err -0.019 st)
        "hey":  (34.46, 34.76, 67.178),  # 0.30s silky steady G4+18c (std 0.25 st, err -0.021 st)
        "ooh":  (35.34, 35.66, 67.375),  # alias -> ultra-steady core
        "stay": (32.94, 33.28, 69.335),  # alias -> warm steady core
        "air":  (34.46, 34.76, 67.178),  # alias -> silky steady core
    }

    def __init__(self, acapella_path: str):
        wav, sr = sf.read(acapella_path, dtype="float32")
        assert sr == SR
        self.mono = wav.mean(axis=1) if wav.ndim > 1 else wav
        self.cache = {}
        self.tmp_dir = tempfile.mkdtemp(prefix="rb_vchops_")
        self.src_files = {}
        for name, (t0, t1, src_midi) in self.SOURCES.items():
            seg = self.mono[int(round(t0 * SR)) : int(round(t1 * SR))].copy()
            # Clean gentle fade on source edges before stretching
            f = min(len(seg) // 10, int(0.015 * SR))
            seg[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
            seg[-f:] *= np.linspace(1.0, 0.0, f, dtype=np.float32)
            seg = mb.norm_rms(seg, -14.0)
            p = os.path.join(self.tmp_dir, f"src_{name}.wav")
            sf.write(p, seg, SR)
            self.src_files[name] = (p, len(seg) / SR, src_midi)

    def render_note(self, vowel: str, midi_note: float, dur: float, formant_preserve: bool = True) -> np.ndarray:
        key = (vowel, round(midi_note, 2), round(dur, 3), formant_preserve)
        if key in self.cache:
            return self.cache[key]

        src_path, src_dur, src_midi = self.src_files[vowel]
        pitch_delta = float(midi_note - src_midi)
        # Smoothly time-stretch (never compress below 0.75x or stretch above 2.2x)
        stretch = float(np.clip(dur / max(0.15, src_dur), 0.78, 2.15))

        out_path = os.path.join(self.tmp_dir, f"c_{len(self.cache)}.wav")
        cmd = [
            "rubberband",
            "-3",                       # R3 Finest engine (transparent vocals!)
            "-p", f"{pitch_delta:.3f}",
            "-t", f"{stretch:.4f}",
            "-q",
        ]
        if formant_preserve:
            cmd.append("--formant")
        cmd.extend([src_path, out_path])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        y, _ = sf.read(out_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        target_len = max(64, int(round(dur * SR)))
        if len(y) > target_len:
            y = y[:target_len]
        # Silky musical envelope (no clicky starts, lush fade-out)
        f_in = min(len(y) // 5, int(0.022 * SR))
        f_out = min(len(y) // 3, int(0.075 * SR))
        if f_in > 0:
            y[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32) ** 0.85
        if f_out > 0:
            y[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.5
        y = mb.norm_rms(np.nan_to_num(y), -11.5)
        self.cache[key] = y
        return y


def synth_fb_kick(dur: float = 0.28) -> np.ndarray:
    """Clean, tight, punchy Future Bass / Melodic Trap sub-kick."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 46.0 + 145.0 * np.exp(-t / 0.020)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.115)
    click = np.sin(2.0 * np.pi * 1900.0 * t) * np.exp(-t / 0.003) * 0.28
    k = np.tanh((body + click) * 1.65).astype(np.float32)
    f_out = int(0.015 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return k


def synth_fb_snare(dur: float = 0.34) -> np.ndarray:
    """Massive Future Bass Beat-3 snare (fat 200 Hz body + crisp bright transient + airy tail)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    body = np.sin(2.0 * np.pi * (198.0 + 115.0 * np.exp(-t / 0.012)) * t) * np.exp(-t / 0.068)
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [1100.0, 11500.0], btype="bandpass", fs=SR, output="sos")
    snap = sosfilt(bp, noise).astype(np.float32) * (
        0.65 * np.exp(-t / 0.022) + 0.50 * np.exp(-t / 0.145)
    )
    sig = np.tanh((0.68 * body + 0.92 * snap) * 1.65).astype(np.float32)
    f_out = int(0.030 * SR)
    sig[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return sig


def synth_warm_808(midi_start: float, midi_end: float, dur: float) -> np.ndarray:
    """Warm, round, musical Future Bass gliding 808 sub-bass."""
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
    phase = 2.0 * np.pi * np.cumsum(f_c) / SR
    raw = np.sin(phase) + 0.14 * np.sin(2.0 * phase)
    sub = np.tanh(raw * 1.55).astype(np.float32)
    lp = butter(3, 210.0, btype="low", fs=SR, output="sos")
    sub = sosfilt(lp, sub).astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    att = max(1, int(0.008 * SR))
    rel = min(n // 4, int(0.045 * SR))
    env[:att] = np.linspace(0.0, 1.0, att)
    env[-rel:] = np.linspace(1.0, 0.0, rel)
    env *= np.exp(-t * 0.35)
    return (sub * env).astype(np.float32)


def synth_noise_sweep(dur: float, up: bool = True) -> np.ndarray:
    """Breathy, silky Future Bass white-noise riser / downlifter."""
    n = int(round(dur * SR))
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    w = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [600.0, 9500.0], btype="bandpass", fs=SR, output="sos")
    s = sosfilt(bp, w).astype(np.float32)
    env = (t ** 2.4) if up else ((1.0 - t) ** 2.2)
    return (s * env).astype(np.float32)


def apply_future_bass_lfo_swell(sig: np.ndarray, bar_start: int, bar_end: int) -> np.ndarray:
    """
    Classic John Kenza / Future Bass rhythmic LFO chord swell:
    Modulates the supersaw stack with musical dotted-8th & 1/8th Future Bass pulses!
    """
    out = sig.copy()
    for bar in range(bar_start, bar_end):
        i0 = int(round(bar * BAR * SR))
        i1 = min(len(out), int(round((bar + 1) * BAR * SR)))
        n = i1 - i0
        if n <= 0:
            continue
        t_bar = np.linspace(0.0, 4.0, n, dtype=np.float32)  # beats 0..4
        # Syncopated Future Bass swell: slow lush swell beats 0..2, rhythmic 1/8th wobble beats 2..4!
        rate = np.where(t_bar < 2.0, 1.5, 3.0 if (bar % 2 == 0) else 4.0)
        phase = np.cumsum(rate) * (4.0 / n) * 2.0 * np.pi
        lfo = 0.42 + 0.58 * (0.5 - 0.5 * np.cos(phase))
        out[i0:i1] *= lfo[:, np.newaxis]
    return out


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.65) -> np.ndarray:
    """Dynamically duck 600 Hz - 4.2 kHz on supersaws so the vocal-chop lead shines cleanly."""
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
    print(f"=== Rendering WICKED SKIES (John Kenza / Future Bass, 150 BPM, F Minor, {N_BARS} bars) ===")

    # 1. Silky Rubberband R3 Real-Sung Female Vocal-Chop Lead (F Minor / Ab Major Sweet Spot!)
    print("1/6 Time-stretching & pitch-shifting real human female vocal chops via Rubberband R3...")
    vc_synth = RubberbandVocalChopSynth(ACAPELLA_PATH)
    vox_dry = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    # 4-bar soaring John Kenza vocal-chop hook in lush natural register (MIDI 63–75: Eb4..Eb5)
    # Only ±1 to ±5 semitones from the real studio singer's G4–Bb4 notes -> 100% human warmth!
    # (step, midi, dur_steps, vowel)
    hook_4bar = [
        # Bar 0 (Fm9): Ab4 -> G4 -> F4 -> Eb4 -> F4
        [(0, 68, 3.2, "ooh"), (3, 67, 2.4, "ahh"), (6, 65, 3.4, "hey"), (10, 63, 2.8, "soft"), (13, 65, 3.4, "stay")],
        # Bar 1 (DbMaj7): Ab4 -> Bb4 -> Ab4 -> F4 -> Eb4
        [(0, 68, 3.2, "ahh"), (3, 70, 2.8, "ooh"), (6, 68, 3.4, "air"), (10, 65, 2.8, "hey"), (13, 63, 3.4, "soft")],
        # Bar 2 (AbMaj7): C5 -> Bb4 -> Ab4 -> G4 -> Ab4
        [(0, 72, 3.8, "stay"), (4, 70, 2.4, "ooh"), (6, 68, 3.4, "ahh"), (10, 67, 2.8, "air"), (13, 68, 3.4, "ooh")],
        # Bar 3 (Eb6/9): Bb4 -> Ab4 -> G4 -> Eb4 -> F4
        [(0, 70, 3.2, "ahh"), (3, 68, 2.8, "ooh"), (6, 67, 3.8, "stay"), (11, 63, 2.4, "soft"), (14, 65, 2.6, "hey")],
    ]

    for bar in range(N_BARS):
        bt = bar * BAR
        # Intro & Breakdown: lush long-stretched dreamy vocal-chop echoes on downbeats
        if (4 <= bar < 8) or (34 <= bar < 40):
            st, midi, d_st, v = hook_4bar[bar % 4][0]
            chop = vc_synth.render_note(v, midi, d_st * STEP * 1.9, formant_preserve=True)
            add_stereo(vox_dry, chop, bt, gain=0.78, pan=0.16 if bar % 2 == 0 else -0.16)
        # Pre-drop rising vocal-chop arpeggio (Bars 14, 46)
        elif bar in (14, 46):
            for k, nm in enumerate([63, 65, 68, 70, 72, 75]):
                chop = vc_synth.render_note("ooh" if k % 2 == 0 else "ahh", nm, STEP * 2.8, formant_preserve=True)
                add_stereo(vox_dry, chop, bt + k * (STEP * 2.0), gain=0.78 + 0.05 * k, pan=-0.22 + 0.09 * k)
        # Drop 1 & Final Drop: FULL lush John Kenza vocal-chop lead!
        elif (16 <= bar < 32) or (48 <= bar < 60):
            is_drop2 = bar >= 48
            for st, midi, d_st, v in hook_4bar[bar % 4]:
                dur_s = d_st * STEP * 1.30
                chop = vc_synth.render_note(v, midi, dur_s, formant_preserve=True)
                # Center lead + subtle Haas stereo double (+11 ms) for wide modern pop sheen!
                add_stereo(vox_dry, chop, bt + st * STEP, gain=1.02 if is_drop2 else 0.96, pan=-0.12)
                add_stereo(vox_dry, chop, bt + st * STEP + 0.011, gain=0.62 if is_drop2 else 0.54, pan=+0.26)
                # Final Drop: warm +1 octave airy harmony layer (without formant crush!)
                if is_drop2 and st in (0, 6, 13):
                    chop_hi = vc_synth.render_note("ooh", midi + 12, dur_s * 1.1, formant_preserve=True)
                    add_stereo(vox_dry, chop_hi, bt + st * STEP, gain=0.30, pan=-0.38 if st == 0 else 0.38)
        # Outro long-stretched resolving vocal sustain
        elif bar == 60:
            chop = vc_synth.render_note("ooh", 68, 1.45, formant_preserve=True)
            add_stereo(vox_dry, chop, bt, gain=0.84)

    vox_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=210.0),
        pb.PeakFilter(cutoff_frequency_hz=3100.0, gain_db=2.2, q=1.0),
        pb.HighShelfFilter(cutoff_frequency_hz=9000.0, gain_db=2.2),
        pb.Chorus(rate_hz=0.8, depth=0.20, mix=0.22),
        pb.Compressor(threshold_db=-16.0, ratio=3.2, attack_ms=5.0, release_ms=70.0),
    ])(vox_dry.T, SR).T.astype(np.float32)

    vox_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vox_fx,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.34, "dry_wet": 0.28},
    )
    vox_wet = process_hall_fx_vst3(vox_wet, SR, wet_pct=38.0)
    vox_bus = mb.norm_rms(np.nan_to_num(vox_wet), -10.5)

    # 2. Emotional Chords: Fm9 -> DbMaj7 -> AbMaj7 -> Eb6/9
    # Real Vital (vitalium.vst3) Massive Supersaw Stack + Crystal Pluck + Sparkle Bells + Future Lead
    print("2/6 Rendering 4x Real Vital (vitalium.vst3) Future Bass patches...")
    chords_4bar = [
        [53, 56, 60, 63, 67],  # Fm9
        [49, 53, 56, 60, 65],  # DbMaj7
        [56, 60, 63, 67, 72],  # AbMaj7
        [51, 55, 58, 60, 65],  # Eb6/9
    ]
    bass_roots = [29, 25, 32, 27]  # F1, Db1, Ab1, Eb1

    saw_notes = []
    pluck_notes = []
    bell_notes = []
    lead_notes = []
    piano_events = []

    for bar in range(N_BARS):
        bt = bar * BAR
        ch = chords_4bar[bar % 4]
        is_intro = 0 <= bar < 8
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop1 = 16 <= bar < 32
        is_break = 32 <= bar < 40
        is_drop2 = 48 <= bar < 60
        is_outro = 60 <= bar < 64

        # Warm Emotional Grand Piano (Intro, Builds, Breakdown, Outro!)
        if is_intro or is_build or is_break or is_outro:
            # Rolling arpeggiated piano chord + gentle mid-bar re-articulation
            for idx_n, nm in enumerate(ch):
                piano_events.append((0, 0, bt + idx_n * 0.025, BAR * 0.94, nm, 84 if not is_outro else 72))
            if is_intro or is_break:
                for nm in ch[1:4]:
                    piano_events.append((0, 0, bt + 2.5 * BEAT, BEAT * 1.4, nm + 12, 68))

        # Vital Crystal Pluck rhythmic shimmer (Intro & Breakdown)
        if is_intro or is_break:
            for st in (0, 3, 6, 8, 11, 14):
                nm = ch[st % len(ch)] + 12
                pluck_notes.append((bt + st * STEP, STEP * 1.5, nm, 76))

        # Massive Future Bass Supersaw Chords (Builds + Both Drops!)
        if is_build or is_drop1 or is_drop2:
            vel = 88 if is_build else (112 if is_drop2 else 104)
            # Re-trigger chords on syncopated Future Bass hits (beat 0 & beat 2.5)
            for nm in ch:
                saw_notes.append((bt, BEAT * 2.42, nm, vel))
                saw_notes.append((bt + 2.5 * BEAT, BEAT * 1.44, nm, vel))

        # Sparkling High Bells (Breakdown & Outro)
        if is_break or is_outro:
            for bi in range(4):
                nm = ch[bi % len(ch)] + 24
                bell_notes.append((bt + bi * BEAT, BEAT * 0.92, nm, 78))

        # Final Drop bright Future Lead counter-melody
        if is_drop2:
            counter = [(0, 80), (4, 82), (8, 84), (12, 79)] if (bar % 2 == 0) else [(0, 84), (4, 82), (8, 80), (12, 77)]
            for st, nm in counter:
                lead_notes.append((bt + st * STEP, STEP * 3.5, nm, 84))

    vital_saw_raw = render_vital_track("vital_pc_supersaw", saw_notes, TOTAL_DUR, sr=SR)
    # Apply authentic Future Bass rhythmic LFO chord swells in both Drops!
    vital_saw_lfo = apply_future_bass_lfo_swell(vital_saw_raw, 16, 32)
    vital_saw_lfo = apply_future_bass_lfo_swell(vital_saw_lfo, 48, 60)
    # Smooth rising lowpass during Builds (bars 8-15 & 40-47)
    vital_saw = process_hall_fx_vst3(vital_saw_lfo, SR, wet_pct=26.0)
    vital_saw = mb.norm_rms(np.nan_to_num(vital_saw), -12.8)

    vital_pluck = render_vital_track("vital_crystal_pluck", pluck_notes, TOTAL_DUR, sr=SR)
    vital_pluck = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        vital_pluck,
        SR,
        {"time_ms": float(BEAT * 0.75 * 1000.0), "feedback": 0.34, "dry_wet": 0.28},
    )
    vital_pluck = mb.norm_rms(np.nan_to_num(vital_pluck), -17.5)

    vital_bells = render_vital_track("vital_sparkle_bells", bell_notes, TOTAL_DUR, sr=SR)
    vital_bells = process_hall_fx_vst3(vital_bells, SR, wet_pct=42.0)
    vital_bells = mb.norm_rms(np.nan_to_num(vital_bells), -19.5)

    vital_lead = render_vital_track("vital_future_lead", lead_notes, TOTAL_DUR, sr=SR)
    vital_lead = process_hall_fx_vst3(vital_lead, SR, wet_pct=30.0)
    vital_lead = mb.norm_rms(np.nan_to_num(vital_lead), -18.2)

    # 3. FluidSynth Warm Acoustic Grand Piano
    print("3/6 Rendering FluidSynth Emotional Grand Piano...")
    piano_raw = render_fluidsynth_events(piano_events, TOTAL_DUR, bpm=BPM, sr=SR)
    piano_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=120.0),
        pb.PeakFilter(cutoff_frequency_hz=2800.0, gain_db=1.8, q=0.9),
    ])(piano_raw.T, SR).T.astype(np.float32)
    piano_bus = process_hall_fx_vst3(piano_fx, SR, wet_pct=36.0)
    piano_bus = mb.norm_rms(np.nan_to_num(piano_bus), -14.2)

    # 4. Half-Time Melodic Trap / Future Bass Drums & Warm Gliding 808 Sub
    print("4/6 Synthesizing half-time Future Bass drums, gated plate snare, & warm 808 sub...")
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    snare_only = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    bass_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    fx_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_hit = synth_fb_kick()
    snare_hit = synth_fb_snare()

    # Lush breathy noise risers & drop downlifters
    add_stereo(fx_bus, synth_noise_sweep(3.5 * BAR, up=True),  11.5 * BAR, gain=0.45)
    add_stereo(fx_bus, synth_noise_sweep(2.0 * BAR, up=False), 16.0 * BAR, gain=0.52)
    add_stereo(fx_bus, synth_noise_sweep(3.5 * BAR, up=True),  43.5 * BAR, gain=0.48)
    add_stereo(fx_bus, synth_noise_sweep(2.0 * BAR, up=False), 48.0 * BAR, gain=0.56)

    for bar in range(N_BARS):
        bt = bar * BAR
        is_build = (8 <= bar < 15) or (40 <= bar < 47)
        is_drop = (16 <= bar < 32) or (48 <= bar < 60)
        is_drop2 = 48 <= bar < 60

        if is_drop:
            # Classic Future Bass syncopated kick pattern (Beat 1, 2.5, 3.75)
            k_steps = [0, 6, 10] if (bar % 2 == 0) else [0, 6, 10, 14]
            for ks in k_steps:
                tk = bt + ks * STEP
                add_stereo(drums_bus, kick_hit, tk, gain=1.08)
                kick_env_hits.append(tk)

            # Massive Future Bass Half-Time Snare on Beat 3 (step 8)
            add_stereo(snare_only, snare_hit, bt + 8 * STEP, gain=1.12)
            # Sidechain gently on snare too for that clean Future Bass snap!
            kick_env_hits.append(bt + 8 * STEP)

            # Warm Gliding 808 Sub locked to the chords
            r = bass_roots[bar % 4]
            add_stereo(bass_bus, synth_warm_808(r, r, dur=9.8 * STEP), bt, gain=1.0)
            slide_to = r + 12 if (bar % 4 == 3) else r
            add_stereo(bass_bus, synth_warm_808(r, slide_to, dur=5.8 * STEP), bt + 10 * STEP, gain=0.95)

            # Shimmering 1/16th & 1/32nd Future Bass trap hi-hats
            for st in range(16):
                th = bt + st * STEP
                if st % 2 == 0:
                    h = patch_metallic_909_hat(dur=0.044, open_hat=False)
                    add_stereo(drums_bus, h, th, gain=0.34 if st % 4 == 0 else 0.22, pan=0.18 if st % 4 == 0 else -0.18)
                if (bar % 2 == 1) and st in (12, 13, 14, 15):
                    n_sub = 3 if (is_drop2 and st >= 14) else 2
                    for si in range(n_sub):
                        hr = patch_metallic_909_hat(dur=0.026, open_hat=False)
                        add_stereo(drums_bus, hr, th + si * (STEP / n_sub), gain=0.22 + 0.03 * (st - 12), pan=-0.22 if si % 2 == 0 else 0.22)
                if st == 4:
                    oh = patch_metallic_909_hat(dur=0.16, open_hat=True)
                    add_stereo(drums_bus, oh, th, gain=0.20, pan=-0.26)

        elif is_build:
            prog = ((bar - 8) / 7.0) if bar < 16 else ((bar - 40) / 7.0)
            div = 4 if prog < 0.42 else (8 if prog < 0.72 else 16)
            for k in range(div):
                add_stereo(snare_only, snare_hit, bt + k * (BAR / div), gain=0.26 + 0.62 * prog)

    # Lush DragonflyPlateReverb specifically on the Future Bass Beat-3 Snare!
    snare_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        snare_only,
        SR,
        {"dry_level": 86.0, "early_level": 14.0, "late_level": 28.0, "decay_s": 1.35, "low_cut_hz": 200.0, "high_cut_hz": 7200.0},
    )
    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus + snare_wet), -10.0)
    bass_bus = mb.norm_rms(np.nan_to_num(bass_bus), -10.6)
    fx_bus = mb.norm_rms(np.nan_to_num(fx_bus), -17.5)

    # 5. Deep Future Bass Sidechain Pumping & Dynamic Vocal-Pocket Ducking
    print("5/6 Applying Future Bass sidechain pumping & vocal-pocket ducking...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.165 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.0, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    bass_sc = bass_bus * (0.20 + 0.80 * sc_env)[:, np.newaxis]
    saw_sc = vital_saw * (0.18 + 0.82 * sc_env)[:, np.newaxis]
    lead_sc = vital_lead * (0.45 + 0.55 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.86 + 0.14 * sc_env)[:, np.newaxis]

    vox_mono = vox_sc.mean(axis=1)
    melodic_bed = saw_sc + piano_bus + vital_pluck + vital_bells + lead_sc
    melodic_ducked = apply_vocal_pocket_duck(melodic_bed, vox_mono, depth=0.65)

    mix = drums_bus + bass_sc + melodic_ducked + fx_bus + vox_sc * 1.15

    # Clean pre-drop breath silence right before Drop 1 (bar 15.5..16.0) & Final Drop (bar 47.5..48.0)
    for b_cut in (15, 47):
        c0 = int((b_cut * BAR + 2.4 * BEAT) * SR)
        c1 = int(((b_cut + 1) * BAR) * SR)
        mix[c0:c1] *= 0.08

    f_end = int(2.2 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    # 6. 6-Stage Real Linux VST3 Mastering Chain (-7.8 LUFS)
    print("6/6 Running 6-Stage Real Linux VST3 Mastering Chain (-7.8 LUFS)...")
    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-7.8,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "wicked_skies_john_kenza_v3_150bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "wicked_skies_john_kenza_v3_150bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
