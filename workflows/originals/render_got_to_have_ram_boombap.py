"""
"I GOT TO HAVE IT (DDR5)" — 90 BPM, F Minor (Ed O.G. / 90s Boston Boom-Bap)
===========================================================================
Golden-era 1991–1993 East Coast / Boston Boom-Bap rap in the style of Ed O.G. & Da Bulldogs
(*I Got to Have It*, *Be a Father to Your Child*) about the HBM2 vs. DDR5 RAM shortage:
  - Authentic 90 BPM MPC-60 / SP-1200 swung boom-bap drums (~58% swing, dusty acoustic kick,
    cracking woody 90s snare, swung jazz hats, open-hat chokes, & DJ vinyl scratch transitions)
  - Chopped Jazz-Soul Rhodes (`FluidR3_GM.sf2` EP1), warm jazz horn stabs (Brass/Tenor Sax),
    walking upright/fingered jazz bass, 12-bit SP-1200 grit, & warm vinyl crackle
  - Dry, upfront 90s East Coast MC lead (`Kokoro am_adam`) bar-locked via Rubberband R3,
    paired with wide stereo crew call-and-response hook shouts (`am_fenrir` + `am_onyx`)
  - Dynamic 600 Hz–4.2 kHz vocal-pocket ducking + warm 6-Stage Real Linux VST3 Master (-8.2 LUFS)

Structure (48 bars @ 90 BPM = 128.00s / 2:08):
  0-4 Dusty Vinyl Jazz Intro -> 4-12 Hook 1 (Crew Call & Response) ->
  12-24 Verse 1 (The Cleanroom Crunch) -> 24-32 Hook 2 ->
  32-40 Verse 2 (Hyperscalers vs. The Builder) -> 40-48 Final Hook & Jazz Outro
"""

import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import onnxruntime as ort
import pedalboard as pb
import pyworld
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

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SAMP_DIR = os.path.join(ART_DIR, "scratch", "boombap_ram_samples")
os.makedirs(SAMP_DIR, exist_ok=True)

KOKORO_ONNX = os.path.join(ART_DIR, "scratch", "kokoro-test", "kokoro-v1.0.onnx")
KOKORO_VOICES = os.path.join(ART_DIR, "scratch", "kokoro-test", "voices-v1.0.bin")
RVC_DIR = os.path.join(ART_DIR, "scratch", "rvc-test")

SR = 44100
BPM = 90.0
BEAT = 60.0 / BPM           # 0.666667 s
BAR = BEAT * 4.0            # 2.666667 s
STEP = BEAT / 4.0           # 0.166667 s (straight 16th)
SWING = 0.026               # ~58% MPC-60 groove swing offset on odd 16ths!
N_BARS = 48
TOTAL_DUR = N_BARS * BAR    # 128.00 s
TOTAL_LEN = int(round(TOTAL_DUR * SR))

rng = np.random.default_rng(1991)


class RvcConverter:
    """CPU ONNX ContentVec-768 + Harvest F0 + RVC v2 voice converter for realistic MC vocals."""

    def __init__(self, model_name: str = "woman_2.onnx", f0_up_key: float = 6.0):
        self.vec_sess = ort.InferenceSession(os.path.join(RVC_DIR, "vec-768-layer-12.onnx"), providers=["CPUExecutionProvider"])
        self.rvc_sess = ort.InferenceSession(os.path.join(RVC_DIR, model_name), providers=["CPUExecutionProvider"])
        self.f0_up_key = f0_up_key

    @staticmethod
    def _f0_to_coarse(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
        f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_mel[f0_mel <= 1.0] = 1.0
        f0_mel[f0_mel > 255.0] = 255.0
        coarse = np.rint(f0_mel).astype(np.int64)
        coarse[f0 <= 0.0] = 0
        return coarse

    def convert(self, wav_44k: np.ndarray, seed: int = 42) -> np.ndarray:
        # Pad 80ms silence on both ends so ContentVec/Harvest edge frames stay clean
        pad = int(0.08 * SR)
        padded = np.pad(wav_44k.astype(np.float64), (pad, pad))
        wav_16k = resample_poly(padded, 16000, SR).astype(np.float32)

        feats = self.vec_sess.run(None, {"source": wav_16k[None, None, :]})[0]
        phone = np.repeat(feats, 2, axis=1).astype(np.float32)
        T = phone.shape[1]

        f0, t_axis = pyworld.dio(wav_16k.astype(np.float64), fs=16000, f0_floor=55.0, f0_ceil=800.0, frame_period=10.0)
        f0 = pyworld.stonemask(wav_16k.astype(np.float64), f0, t_axis, 16000)
        if len(f0) < T:
            f0 = np.pad(f0, (0, T - len(f0)), mode="edge")
        else:
            f0 = f0[:T]

        f0_shifted = f0 * (2.0 ** (self.f0_up_key / 12.0))
        pitch = self._f0_to_coarse(f0_shifted)[None, :]
        pitchf = f0_shifted.astype(np.float32)[None, :]

        r_local = np.random.default_rng(seed)
        rnd = r_local.standard_normal((1, 192, T)).astype(np.float32)
        out = self.rvc_sess.run(
            None,
            {
                "phone": phone,
                "phone_lengths": np.array([T], dtype=np.int64),
                "pitch": pitch,
                "pitchf": pitchf,
                "ds": np.array([0], dtype=np.int64),
                "rnd": rnd,
            },
        )[0]
        wav_rvc = out.squeeze().astype(np.float32)
        hop_out = int(round(len(wav_rvc) / T))
        sr_rvc = hop_out * 100
        y = resample_poly(wav_rvc.astype(np.float64), SR, sr_rvc).astype(np.float32)
        # Strip the 80ms padding & match exact input length
        if len(y) > 2 * pad:
            y = y[pad : pad + len(wav_44k)]
        return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def step_time(bar: int, st: int) -> float:
    """MPC-60 swung 16th-note grid (shifts odd 16th notes late for classic boom-bap pocket)."""
    return bar * BAR + st * STEP + (SWING if (st % 2 == 1) else 0.0)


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


def sp1200_crunch(sig: np.ndarray, bits: int = 12) -> np.ndarray:
    """Subtle 12-bit SP-1200 / MPC-60 sampler warmth & quantization grit."""
    levels = float(2 ** (bits - 1))
    q = np.round(sig * levels) / levels
    return (0.68 * sig + 0.32 * q).astype(np.float32)


def synth_rap_line(
    kokoro: Kokoro,
    tmp_dir: str,
    idx: int,
    text: str,
    max_dur: float,
    voice: str = "am_onyx",
    speed: float = 1.12,
    pitch_st: float = 0.0,
    target_db: float = -10.0,
    rvc: RvcConverter | None = None,
) -> np.ndarray:
    """Generate a crisp rap phrase with Kokoro, optionally convert via RVC v2, and fit strictly inside max_dur."""
    wav, sr_k = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    wav44 = resample_poly(wav.astype(np.float32), SR, sr_k).astype(np.float32)

    nz = np.where(np.abs(wav44) > 0.012)[0]
    if len(nz) > 200:
        wav44 = wav44[max(0, nz[0] - 300) : min(len(wav44), nz[-1] + 650)]

    # Run RVC v2 voice conversion BEFORE final time-fit so natural human vocal timbre is preserved!
    if rvc is not None:
        wav44 = rvc.convert(wav44, seed=42 + idx)

    cur_dur = len(wav44) / SR
    if cur_dur > max_dur:
        stretch = max(0.68, max_dur / cur_dur)
    else:
        stretch = min(1.08, max_dur / max(0.20, cur_dur))

    p_in = os.path.join(tmp_dir, f"bb_{idx}_in.wav")
    p_out = os.path.join(tmp_dir, f"bb_{idx}_out.wav")
    sf.write(p_in, wav44, SR)
    cmd = ["rubberband", "-3", "--formant", "-t", f"{stretch:.4f}", "-p", f"{pitch_st:.3f}", "-q", p_in, p_out]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    y, _ = sf.read(p_out, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    max_len = int(round(max_dur * SR))
    if len(y) > max_len:
        y = y[:max_len]
    f_in = min(len(y) // 8, int(0.010 * SR))
    f_out = min(len(y) // 6, int(0.032 * SR))
    if f_in > 0:
        y[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
    if f_out > 0:
        y[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.3
    return mb.norm_rms(np.nan_to_num(y), target_db)


def synth_boombap_kick(dur: float = 0.24) -> np.ndarray:
    """Warm, dusty vinyl-sampled MPC boom-bap kick (fat 62 Hz punch, woody transient)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    f = 56.0 + 115.0 * np.exp(-t / 0.018)
    phase = 2.0 * np.pi * np.cumsum(f) / SR
    body = np.sin(phase) * np.exp(-t / 0.088)
    thump = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [180.0, 1400.0], btype="bandpass", fs=SR, output="sos")
    wood = sosfilt(bp, thump).astype(np.float32) * np.exp(-t / 0.014) * 0.45
    k = np.tanh((body + wood) * 2.2).astype(np.float32)
    lp = butter(2, 3400.0, btype="low", fs=SR, output="sos")
    k = sosfilt(lp, k).astype(np.float32)
    f_out = int(0.012 * SR)
    k[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32)
    return sp1200_crunch(k, bits=12)


def synth_boombap_snare(dur: float = 0.22, ghost: bool = False) -> np.ndarray:
    """Cracking, raw, woody 90s East Coast acoustic snare sampled off vinyl."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    tone = np.sin(2.0 * np.pi * (195.0 + 95.0 * np.exp(-t / 0.012)) * t) * np.exp(-t / 0.045)
    body2 = np.sin(2.0 * np.pi * 340.0 * t) * np.exp(-t / 0.032) * 0.30
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [700.0, 7200.0], btype="bandpass", fs=SR, output="sos")
    wires = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / (0.045 if ghost else 0.095))
    sig = np.tanh((0.62 * tone + body2 + 0.95 * wires) * (1.4 if ghost else 2.2)).astype(np.float32)
    return sp1200_crunch(sig, bits=12)


def synth_dusty_hat(dur: float = 0.065, open_hat: bool = False) -> np.ndarray:
    """Warm, dusty vinyl jazz hi-hat (softer top end than 909 trap hats)."""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.standard_normal(n).astype(np.float32)
    bp = butter(2, [3400.0, 9800.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(bp, noise).astype(np.float32) * np.exp(-t / (0.11 if open_hat else 0.024))
    return sp1200_crunch(sig * 1.4, bits=12)


def synth_dj_scratch(dur: float = 0.38) -> np.ndarray:
    """Classic 90s DJ baby-scratch ('wikka-wikka') for 4/8-bar boom-bap transitions!"""
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float32) / SR
    # Two quick back-and-forth record scrubs
    f_mod = 420.0 + 980.0 * np.abs(np.sin(2.0 * np.pi * 5.2 * t))
    phase = 2.0 * np.pi * np.cumsum(f_mod) / SR
    raw = np.tanh((np.sin(phase) + 0.45 * np.sign(np.sin(phase * 1.5))) * 1.9)
    bp = butter(2, [650.0, 4200.0], btype="bandpass", fs=SR, output="sos")
    sig = sosfilt(bp, raw).astype(np.float32)
    env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32))) ** 0.7
    # Rhythmic fader cut in the middle
    fader = 0.15 + 0.85 * (np.sin(2.0 * np.pi * 10.4 * t) > -0.2)
    return (sig * env * fader).astype(np.float32)


def make_vinyl_crackle(n_samples: int) -> np.ndarray:
    """Authentic dusty crate-digging vinyl surface noise + warm pops."""
    w = rng.standard_normal((n_samples, 2)).astype(np.float32)
    bp = butter(2, [380.0, 4800.0], btype="bandpass", fs=SR, output="sos")
    bed = sosfilt(bp, w, axis=0).astype(np.float32) * 0.013
    n_pops = int(n_samples / SR * 10)
    idx = rng.integers(0, n_samples - 4, size=n_pops)
    for ix in idx:
        amp = rng.uniform(0.02, 0.075) * rng.choice([-1.0, 1.0])
        ch = rng.integers(0, 2)
        bed[ix : ix + 3, ch] += amp * np.array([1.0, -0.45, 0.18], dtype=np.float32)
    return bed


def apply_vocal_pocket_duck(bed: np.ndarray, vocal_mono: np.ndarray, depth: float = 0.65) -> np.ndarray:
    """Subtle dynamic 600 Hz - 4.2 kHz vocal pocket on jazz Rhodes & horns."""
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
    print(f"=== Rendering I GOT TO HAVE IT (DDR5) — 90 BPM Ed O.G. Boom-Bap ({N_BARS} bars / {TOTAL_DUR:.1f}s) ===")

    # 1. Generate Half-Bar Snare-Locked RVC v2 Lead MC + Same-Voice Punch-Ins + Male Crew Shouts
    print("1/5 Synthesizing RVC v2 (woman_2.onnx) lead MC vocals & male crew shouts...")
    kokoro = Kokoro(KOKORO_ONNX, KOKORO_VOICES)
    rvc_mc = RvcConverter("woman_2.onnx", f0_up_key=6.0)
    tmp_dir = tempfile.mkdtemp(prefix="boombap_ram_v5_rvc_")

    # Each bar is split into TWO rhythmic half-bar pockets:
    #   Part A starts on Beat 1.0 (locks into Beat 2 snare!)
    #   Part B starts on Beat 2.55 (swung pickup, lands the rhyme squarely on Beat 4 snare!)
    # Format: (bar, partA_txt, partB_txt, punch_rhyme_word_or_None, is_hook, crew_shout_or_None)
    hook_bars = [
        (0, "D-D-R five!",             "Yeah I got to have it!",           "have it!",     True, "Got to have it!"),
        (1, "H-B-M two!",              "Eating wafers like a bad habit!",  "bad habit!",   True, None),
        (2, "Thirty-two gigs!",        "Man I got to have it!",            "have it!",     True, "Got to have it!"),
        (3, "Every fab line booked!",  "Now the shelf stay static!",       "stay static!", True, "Sold out!"),
        (4, "Cleanroom locked!",       "Yeah we got to have it!",          "have it!",     True, "Got to have it!"),
        (5, "Stacking high bandwidth!","While we pay the bracket!",        "the bracket!", True, None),
        (6, "Memory crunch!",          "Man I got to have it!",            "have it!",     True, "D-D-R five!"),
        (7, "No DIMMs on the rack!",   "That's the silicon racket!",       "racket!",      True, "Word!"),
    ]

    bars_data = [
        # Intro (0-4)
        (0, "Yo! Turn the Rhodes up!",   "Ninety-one Boston boom-bap!",     None, False, None),
        (2, "Twenty-twenty-six!",        "Where the D-D-R five at?! Check it!", None, False, "Check it!"),
    ]
    # Hook 1 (4-12)
    for off, pa, pb_t, pr, ih, cr in hook_bars:
        bars_data.append((4 + off, pa, pb_t, pr, ih, cr))

    # Verse 1 — Street-Smart Boston Fab Storytelling (12-24)
    verse1 = [
        (12, "Step out the crib,",       "with my cash folded neat!",       "folded neat!",    None),
        (13, "Down to the shop,",        "on the Mass Ave street!",         "Ave street!",     None),
        (14, "Brand new board,",         "and the chip in the bag!",        "in the bag!",     None),
        (15, "Just need two sticks,",    "so the rig don't lag!",           "don't lag!",      "That's right!"),
        (16, "Clerk shook his head,",    "said bro you out of luck!",       "out of luck!",    None),
        (17, "Thirty-two gigs,",         "cost three hundred bucks!",       "hundred bucks!",  "Three hundred?!"),
        (18, "I said wait a minute,",    "how the D-RAM go dry?!",          "go dry!",         None),
        (19, "He said H-B-M two,",       "eating wafers up high!",          "up high!",        None),
        (20, "Three times the die,",     "per gigabyte made!",              "byte made!",      None),
        (21, "Through-silicon vias,",    "getting priority paid!",          "priority paid!",  "Paid!"),
        (22, "Fabs shifted over,",       "to the A-I stack!",               "A-I stack!",      None),
        (23, "Left the everyday builder,","with his back on the mat!",      "on the mat!",     "Word up!"),
    ]
    for b, pa, pb_t, pr, cr in verse1:
        bars_data.append((b, pa, pb_t, pr, False, cr))

    # Hook 2 (24-32)
    for off, pa, pb_t, pr, ih, cr in hook_bars:
        bars_data.append((24 + off, pa, pb_t, pr, ih, cr))

    # Verse 2 — Hyperscalers vs. The Everyday Builder (32-40)
    verse2 = [
        (32, "Simple economics,",        "when you read the sheet!",        "read the sheet!", None),
        (33, "Data centers buying,",     "every wafer off the street!",     "off the street!", None),
        (34, "Co-Woss lines backed up,", "straight into next year!",        "next year!",      None),
        (35, "Consumer D-D-R five,",     "stuck in first gear!",            "first gear!",     "First gear!"),
        (36, "Used to grab a kit,",      "for a smooth ninety-nine!",       "ninety-nine!",    None),
        (37, "Now you waiting on a drop,","refreshing online!",             "online!",         None),
        (38, "Still rocking sixteen,",   "and keeping it real!",            "keeping it real!",None),
        (39, "Til the foundries wake up,","and remember the deal!",         "the deal!",       "Sayin' somethin'!"),
    ]
    for b, pa, pb_t, pr, cr in verse2:
        bars_data.append((b, pa, pb_t, pr, False, cr))

    # Final Hook (40-46) + Dusty Jazz Outro (46-48)
    for off, pa, pb_t, pr, ih, cr in hook_bars[:6]:
        bars_data.append((40 + off, pa, pb_t, pr, ih, cr))
    bars_data.append((46, "Yeah! Wafer allocation blues!", "Keep your D-D-R four safe!", None, False, None))
    bars_data.append((47, "Boston boom-bap, we out!",      "Peace!",                     None, False, None))

    lead_vox = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    punch_vox = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    crew_vox = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    cache_lines = {}

    def get_cached(tag: str, txt: str, dur_s: float, voice: str, speed: float, pitch_st: float, db: float, idx_id: int) -> np.ndarray:
        k = (tag, txt, round(dur_s, 2), voice, round(pitch_st, 2))
        if k not in cache_lines:
            use_rvc = rvc_mc if tag in ("A", "B") else None
            cache_lines[k] = synth_rap_line(kokoro, tmp_dir, idx_id, txt, dur_s, voice=voice, speed=speed, pitch_st=pitch_st, target_db=db, rvc=use_rvc)
        return cache_lines[k]

    for idx, (bar, pa, pb_t, punch_w, is_hook, crew_txt) in enumerate(bars_data):
        bt = bar * BAR
        if crew_txt:
            # 3-slot non-overlapping bar (total 2.58s inside 2.667s bar -> 87ms clean breath!)
            # Slot A: 0.00 -> 0.84s | Slot B: 0.88 -> 1.76s | Slot Crew: 1.80 -> 2.58s
            sig_a = get_cached("A", pa,   0.82, "am_onyx", 1.15, -0.3, -9.4, idx * 4)
            sig_b = get_cached("B", pb_t, 0.86, "am_onyx", 1.15, -0.3, -9.4, idx * 4 + 1)
            t_a = bt + 0.00
            t_b = bt + 0.88
            t_c = bt + 1.80
            add_stereo(lead_vox, sig_a, t_a, gain=1.06 if is_hook else 1.02, pan=0.0)
            add_stereo(lead_vox, sig_b, t_b, gain=1.08 if is_hook else 1.04, pan=0.0)

            c1 = get_cached("C1", crew_txt, 0.76, "am_fenrir", 1.15, -0.5, -9.4, 1000 + idx * 2)
            c2 = get_cached("C2", crew_txt, 0.76, "am_adam",   1.16, +0.5, -9.4, 1000 + idx * 2 + 1)
            add_stereo(crew_vox, c1, t_c, gain=1.00, pan=-0.38)
            add_stereo(crew_vox, c2, t_c + 0.012, gain=1.00, pan=+0.38)
        else:
            # 2-slot non-overlapping bar (total 2.50s inside 2.667s bar -> 167ms clean breath!)
            # Slot A: 0.00 -> 1.14s | Slot B: 1.22 -> 2.50s
            sig_a = get_cached("A", pa,   1.12, "am_onyx", 1.12, -0.3, -9.4, idx * 4)
            sig_b = get_cached("B", pb_t, 1.26, "am_onyx", 1.12, -0.3, -9.4, idx * 4 + 1)
            t_a = bt + 0.00
            t_b = bt + 1.22
            add_stereo(lead_vox, sig_a, t_a, gain=1.06 if is_hook else 1.02, pan=0.0)
            add_stereo(lead_vox, sig_b, t_b, gain=1.08 if is_hook else 1.04, pan=0.0)

            # Same-voice Beat-4 end-rhyme stereo double-up (zero consonant smearing!)
            if punch_w and not is_hook and len(sig_b) > int(0.45 * SR):
                tail = sig_b[-int(0.45 * SR) :].copy()
                f = int(0.025 * SR)
                tail[:f] *= np.linspace(0.0, 1.0, f, dtype=np.float32)
                t_tail = t_b + (len(sig_b) - len(tail)) / SR
                add_stereo(punch_vox, tail, t_tail + 0.012, gain=0.42, pan=-0.34)
                add_stereo(punch_vox, tail, t_tail + 0.018, gain=0.42, pan=+0.34)

        # Clean, tight Hook stereo width (same voice, subtle ±13ms Haas — crystal-clear consonants!)
        if is_hook:
            add_stereo(lead_vox, sig_a, t_a + 0.013, gain=0.30, pan=-0.36)
            add_stereo(lead_vox, sig_a, t_a + 0.019, gain=0.30, pan=+0.36)
            add_stereo(lead_vox, sig_b, t_b + 0.013, gain=0.32, pan=-0.38)
            add_stereo(lead_vox, sig_b, t_b + 0.019, gain=0.32, pan=+0.38)

    def norm_active_rms(sig: np.ndarray, target_db: float) -> np.ndarray:
        """Normalize perceived loudness over active (non-silent) vocal frames only."""
        mono = sig.mean(axis=1) if sig.ndim == 2 else sig
        mask = np.abs(mono) > 0.008
        if not np.any(mask):
            return sig
        cur = float(np.sqrt(np.mean(mono[mask] ** 2) + 1e-12))
        gain = (10.0 ** (target_db / 20.0)) / cur
        return (sig * gain).astype(np.float32)

    # Clean, crisp, upfront 90s studio mic chain (gentle warmth, ZERO consonant-smearing fuzz!)
    lead_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=100.0),
        pb.PeakFilter(cutoff_frequency_hz=190.0, gain_db=1.8, q=0.9),
        pb.PeakFilter(cutoff_frequency_hz=3200.0, gain_db=3.4, q=1.1),
        pb.Distortion(drive_db=1.8),
        pb.Compressor(threshold_db=-17.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])((lead_vox + punch_vox).T, SR).T.astype(np.float32)

    lead_wet = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        lead_fx,
        SR,
        {"dry_level": 95.0, "early_level": 6.0, "late_level": 7.0, "decay_s": 0.60, "low_cut_hz": 200.0, "high_cut_hz": 5200.0},
    )
    lead_wet = norm_active_rms(np.nan_to_num(lead_wet), -9.2)

    # Crisp, upfront Crew Shout chain (active-RMS matched right beside lead!)
    crew_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=160.0),
        pb.PeakFilter(cutoff_frequency_hz=2900.0, gain_db=3.5, q=1.0),
        pb.Distortion(drive_db=2.2),
        pb.Compressor(threshold_db=-17.0, ratio=4.0, attack_ms=3.0, release_ms=55.0),
    ])(crew_vox.T, SR).T.astype(np.float32)
    crew_wet = _run_vst3(
        "/usr/lib/vst3/ZamDelay.vst3",
        crew_fx,
        SR,
        {"time_ms": float(BEAT * 0.5 * 1000.0), "feedback": 0.16, "dry_wet": 0.14},
    )
    crew_wet = norm_active_rms(np.nan_to_num(crew_wet), -9.6)
    vox_bus = mb.norm_rms(np.nan_to_num(lead_wet + crew_wet), -9.0)

    # Save isolated vocals for direct auditioning!
    vox_iso_wav = os.path.join(SAMP_DIR, "got_to_have_ram_boombap_v5_rvc_vocals_only.wav")
    vox_iso_mp3 = os.path.join(ART_DIR, "got_to_have_ram_boombap_v5_rvc_vocals_only.mp3")
    sf.write(vox_iso_wav, np.clip(vox_bus, -0.99, 0.99), SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{vox_iso_wav}" -b:a 192k "{vox_iso_mp3}" -loglevel error')

    # 2. Chopped Jazz-Soul Rhodes, Warm Horn Stabs & Walking Upright Bass (FluidSynth!)
    print("2/5 Rendering FluidSynth Jazz-Soul Rhodes, Brass/Sax horn stabs, & Upright Bass...")
    # Classic 90s East Coast Jazz-Rap loop in F Minor: Fm7 -> Bbm7 -> Eb9 -> AbMaj7
    chords_4bar = [
        [53, 56, 60, 63],       # Fm7
        [58, 61, 65, 68],       # Bbm7
        [51, 55, 58, 61, 65],   # Eb9
        [56, 60, 63, 67],       # AbMaj7
    ]
    # Walking upright bass line (MIDI F1=41..Bb1=46..Eb1=39..Ab1=44)
    bass_lines = [
        [(0, 41, 3.5), (6, 44, 2.0), (10, 48, 2.5), (14, 46, 2.0)],
        [(0, 46, 3.5), (6, 49, 2.0), (10, 53, 2.5), (14, 51, 2.0)],
        [(0, 39, 3.5), (6, 43, 2.0), (10, 46, 2.5), (14, 43, 2.0)],
        [(0, 44, 3.5), (6, 48, 2.0), (10, 51, 2.5), (14, 43, 2.0)],
    ]

    rhodes_events = []  # Program 4: Electric Piano 1 (Rhodes)
    horn_events = []    # Program 61 (Brass Section) + 65 (Alto Sax)
    bass_events = []    # Program 32 (Acoustic Upright Bass)

    for bar in range(N_BARS):
        ch = chords_4bar[bar % 4]
        is_hook = (4 <= bar < 12) or (24 <= bar < 32) or (40 <= bar < 46)
        is_intro_outro = (0 <= bar < 4) or (46 <= bar < 48)

        # Chopped Soul-Jazz Rhodes stabs on swung boom-bap groove!
        chop_steps = [(0, 4.5), (6, 3.0), (10, 3.5), (14, 1.8)]
        for st, d_st in chop_steps:
            t_ch = step_time(bar, st)
            for nm in ch:
                rhodes_events.append((0, 4, t_ch, d_st * STEP, nm, 84 if not is_intro_outro else 76))

        # Pete Rock / Ed O.G. signature Jazz Brass & Sax stabs on Hooks & Bar-1 accents!
        if is_hook or (bar % 4 == 0) or is_intro_outro:
            t_h1 = step_time(bar, 0)
            for nm in ch[:3]:
                horn_events.append((1, 61, t_h1, BEAT * 0.72, nm + 12, 92 if is_hook else 78))
            # Funky answer sax stab on beat 3.5 of odd hook bars!
            if is_hook and (bar % 2 == 1):
                t_h2 = step_time(bar, 14)
                horn_events.append((2, 65, t_h2, BEAT * 0.55, ch[-1] + 12, 96))

        # Warm Upright Jazz Bass
        for st, nm, d_st in bass_lines[bar % 4]:
            bass_events.append((3, 32, step_time(bar, st), d_st * STEP, nm, 104))

    rhodes_raw = render_fluidsynth_events(rhodes_events, TOTAL_DUR, bpm=BPM, sr=SR)
    horns_raw = render_fluidsynth_events(horn_events, TOTAL_DUR, bpm=BPM, sr=SR)
    bass_raw = render_fluidsynth_events(bass_events, TOTAL_DUR, bpm=BPM, sr=SR)

    # Dusty SP-1200 vinyl sample filter on Rhodes & Horns (warm 180 Hz – 5.8 kHz!)
    sample_fx = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=185.0),
        pb.LowpassFilter(cutoff_frequency_hz=5600.0),
        pb.Distortion(drive_db=3.0),
        pb.Chorus(rate_hz=0.7, depth=0.18, mix=0.20),
    ])
    rhodes_bus = sample_fx(sp1200_crunch(rhodes_raw, bits=12).T, SR).T.astype(np.float32)
    rhodes_bus = process_hall_fx_vst3(rhodes_bus, SR, wet_pct=24.0)
    rhodes_bus = mb.norm_rms(np.nan_to_num(rhodes_bus), -14.8)

    horns_bus = sample_fx(sp1200_crunch(horns_raw, bits=12).T, SR).T.astype(np.float32)
    horns_bus = _run_vst3(
        "/usr/lib/vst3/DragonflyPlateReverb.vst3",
        horns_bus,
        SR,
        {"dry_level": 84.0, "early_level": 14.0, "late_level": 20.0, "decay_s": 1.15, "low_cut_hz": 200.0, "high_cut_hz": 5500.0},
    )
    horns_bus = mb.norm_rms(np.nan_to_num(horns_bus), -16.8)

    # Warm upright bass reinforced with deep round low-end warmth
    bass_fx = pb.Pedalboard([
        pb.LowpassFilter(cutoff_frequency_hz=480.0),
        pb.Distortion(drive_db=4.0),
        pb.Compressor(threshold_db=-18.0, ratio=3.5, attack_ms=8.0, release_ms=90.0),
    ])(bass_raw.T, SR).T.astype(np.float32)
    bass_bus = mb.norm_rms(np.nan_to_num(bass_fx), -11.4)

    # 3. Authentic 90 BPM Swung MPC-60 Boom-Bap Drums + DJ Vinyl Scratches
    print("3/5 Programming 90 BPM swung MPC-60 boom-bap drums & DJ vinyl scratches...")
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    scratch_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    kick_env_hits = []

    kick_hit = synth_boombap_kick()
    snare_hit = synth_boombap_snare(ghost=False)
    ghost_hit = synth_boombap_snare(dur=0.14, ghost=True)
    hat_c = synth_dusty_hat(dur=0.065, open_hat=False)
    hat_o = synth_dusty_hat(dur=0.20, open_hat=True)
    scratch_fx = synth_dj_scratch()

    for bar in range(N_BARS):
        is_beat = 4 <= bar < 46
        # Classic DJ vinyl scratches on Intro bar 3, and every 8-bar transition!
        if bar in (3, 11, 23, 31, 39):
            add_stereo(scratch_bus, scratch_fx, step_time(bar, 12), gain=0.88, pan=-0.18)
        if not is_beat:
            if bar == 3:
                # Classic boom-bap 2-hit kick/snare pickup into Hook 1!
                add_stereo(drums_bus, kick_hit, step_time(3, 10), gain=0.95)
                add_stereo(drums_bus, snare_hit, step_time(3, 12), gain=1.02)
            continue

        # Classic Golden-Era Swung Boom-Bap Kick pattern!
        # Bar A: 0, 7 (swung!), 10 | Bar B: 0, 3, 7, 10, 14
        k_steps = [0, 7, 10] if (bar % 2 == 0) else [0, 3, 7, 10, 14]
        for ks in k_steps:
            tk = step_time(bar, ks)
            add_stereo(drums_bus, kick_hit, tk, gain=1.10 if ks in (0, 10) else 0.92)
            kick_env_hits.append(tk)

        # Cracking Woody 90s Snare on Beat 2 (step 4) & Beat 4 (step 12) + swung ghost snares!
        add_stereo(drums_bus, snare_hit, step_time(bar, 4), gain=1.08)
        add_stereo(drums_bus, snare_hit, step_time(bar, 12), gain=1.12)
        if bar % 2 == 1:
            add_stereo(drums_bus, ghost_hit, step_time(bar, 9), gain=0.42, pan=-0.10)
            add_stereo(drums_bus, ghost_hit, step_time(bar, 15), gain=0.48, pan=0.10)

        # Swung Dusty Jazz Hi-Hats (1/8th groove + swung 16th ghost taps + open-hat choke on step 6)
        for st in range(16):
            th = step_time(bar, st)
            if st % 2 == 0:
                if st == 6 and (bar % 2 == 0):
                    add_stereo(drums_bus, hat_o, th, gain=0.34, pan=0.20)
                else:
                    add_stereo(drums_bus, hat_c, th, gain=0.42 if st % 4 == 0 else 0.28, pan=0.18)
            elif st in (5, 11, 15):
                add_stereo(drums_bus, hat_c, th, gain=0.20, pan=0.16)

    drums_bus = mb.norm_rms(np.nan_to_num(drums_bus), -10.2)
    scratch_bus = mb.norm_rms(np.nan_to_num(scratch_bus), -17.0)

    # 4. Gentle MPC Sidechain, Dynamic Vocal-Pocket Ducking, Vinyl Crackle & Mix
    print("4/5 Mixing with gentle boom-bap pump, vocal pocket, & warm vinyl crackle...")
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    duck_len = int(0.135 * SR)
    duck_curve = 1.0 - np.exp(-np.linspace(0.0, 4.6, duck_len, dtype=np.float32))
    for tk in kick_env_hits:
        i0 = int(round(tk * SR))
        i1 = min(TOTAL_LEN, i0 + duck_len)
        if i1 > i0:
            sc_env[i0:i1] = np.minimum(sc_env[i0:i1], duck_curve[: i1 - i0])

    bass_sc = bass_bus * (0.42 + 0.58 * sc_env)[:, np.newaxis]
    sample_bed = (rhodes_bus + horns_bus) * (0.62 + 0.38 * sc_env)[:, np.newaxis]
    vox_sc = vox_bus * (0.95 + 0.05 * sc_env)[:, np.newaxis]

    vox_mono = vox_sc.mean(axis=1)
    sample_ducked = apply_vocal_pocket_duck(sample_bed, vox_mono, depth=0.65)
    vinyl = make_vinyl_crackle(TOTAL_LEN)

    mix = drums_bus + bass_sc * 1.05 + sample_ducked + scratch_bus + vox_sc * 1.20 + vinyl

    f_end = int(2.4 * SR)
    mix[-f_end:] *= np.linspace(1.0, 0.0, f_end, dtype=np.float32)[:, np.newaxis] ** 1.3
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.clip(mix, -1.5, 1.5).astype(np.float32)

    # 5. Warm Dynamic 6-Stage Real Linux VST3 Mastering Chain (-8.2 LUFS Golden-Era Boom-Bap)
    print("5/5 Running 6-Stage Real Linux VST3 Mastering Chain (-8.2 LUFS)...")
    mastered, report = master_track_vst3(
        mix,
        SR,
        target_lufs=-8.2,
        ceiling_db=-1.0,
    )
    mastered = np.nan_to_num(mastered, nan=0.0, posinf=0.0, neginf=0.0)
    mastered = np.clip(mastered, -0.99, 0.99).astype(np.float32)

    out_wav = os.path.join(SAMP_DIR, "got_to_have_ram_boombap_v5_rvc_90bpm.wav")
    out_mp3 = os.path.join(ART_DIR, "got_to_have_ram_boombap_v5_rvc_90bpm.mp3")
    sf.write(out_wav, mastered, SR, subtype="PCM_16")
    os.system(f'ffmpeg -y -i "{out_wav}" -b:a 320k "{out_mp3}" -loglevel error')

    elapsed = time.time() - t_start
    print(f"DONE in {elapsed:.1f}s -> {out_mp3}")
    print(f"Master Report: {report}")


if __name__ == "__main__":
    main()
