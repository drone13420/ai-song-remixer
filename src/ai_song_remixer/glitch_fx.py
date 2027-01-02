"""
Glitch, Tempo-Delay & Micro-Buffer DSP Engine (`glitch_fx.py`)
==============================================================
Pure NumPy/SciPy CPU-friendly glitch, delay, and buffer-manipulation effects for
programmatic music production (IDM, PC Music, Hyperpop, Breakcore, Glitchcore):

  1. `buffer_stutter_repeat`   - Beat-locked micro-buffer stutter & accelerating ratchets
                                 (`1/8 -> 1/16 -> 1/32 -> 1/64`) with optional pitch-ramp & ping-pong pan
  2. `tape_stop`               - Smooth vari-speed turntable/cassette brake down to dead stop
  3. `reverse_slice_buildup`   - Reversed buffer slices with exponential swell into downbeats
  4. `granular_freeze_cloud`   - Micro-buffer granular freeze & stereo-scattered shimmer cloud
  5. `bitcrush_downsample`     - Sample-rate zero-order hold + bit-depth decimation
  6. `ping_pong_tempo_delay`   - Tempo-synced stereo ping-pong feedback delay with progressive filter
  7. `comb_flange_buffer`      - Short modulated feedback comb resonator (metallic SOPHIE/IDM ring)
  8. `rhythmic_gate`           - Beat-synced 1/16th & 1/32nd hard/soft buffer chopper
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import butter, sosfilt


def _ensure_stereo(audio: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(audio.astype(np.float32))
    return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2].copy()


def _micro_fade(seg: np.ndarray, fade_samples: int = 88) -> np.ndarray:
    """Apply short cosine edge ramps (~2 ms at 44.1 kHz) to prevent buffer-slice clicks."""
    n = len(seg)
    nf = min(fade_samples, n // 4)
    if nf <= 1:
        return seg
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, nf, dtype=np.float32)))
    out = seg.copy()
    out[:nf] *= ramp[:, np.newaxis]
    out[-nf:] *= ramp[::-1, np.newaxis]
    return out


def _resample_linear(seg: np.ndarray, speed: float) -> np.ndarray:
    """Simple varispeed pitch/time resample for glitch buffer repeats."""
    if abs(speed - 1.0) < 1e-4 or len(seg) < 4:
        return seg
    n_out = max(4, int(round(len(seg) / speed)))
    idx = np.linspace(0.0, len(seg) - 1, n_out, dtype=np.float64)
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, len(seg) - 1)
    frac = (idx - i0).astype(np.float32)[:, np.newaxis]
    return (seg[i0] * (1.0 - frac) + seg[i1] * frac).astype(np.float32)


def buffer_stutter_repeat(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    slice_sec: float = 0.09375,
    pitch_step_st: float = 0.0,
    ping_pong: bool = True,
    accelerate: bool = False,
) -> np.ndarray:
    """Replace `[t_start, t_start+t_dur]` with a repeating/ratcheting micro-buffer capture."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    if i1 - i0 < 64:
        return out

    cap_len = max(64, int(round(slice_sec * sr)))
    base_slice = out[i0 : min(len(out), i0 + cap_len)].copy()
    if len(base_slice) < 32:
        return out

    buf = np.zeros((i1 - i0, 2), dtype=np.float32)
    pos = 0
    rep = 0
    while pos < len(buf):
        cur_len = cap_len
        if accelerate:
            # Escalate division over the window: 1x -> 1/2 -> 1/4 -> 1/8
            prog = pos / max(len(buf), 1)
            div = 1 if prog < 0.35 else (2 if prog < 0.62 else (4 if prog < 0.82 else 8))
            cur_len = max(48, cap_len // div)

        speed = 2.0 ** ((pitch_step_st * rep) / 12.0) if abs(pitch_step_st) > 1e-4 else 1.0
        chunk = _resample_linear(base_slice[: min(len(base_slice), cur_len)], speed)
        if len(chunk) > cur_len:
            chunk = chunk[:cur_len]
        elif len(chunk) < cur_len:
            pad = np.zeros((cur_len - len(chunk), 2), dtype=np.float32)
            chunk = np.vstack([chunk, pad])
        chunk = _micro_fade(chunk, fade_samples=min(64, cur_len // 4))

        if ping_pong:
            gL, gR = (1.0, 0.32) if (rep % 2 == 0) else (0.32, 1.0)
            chunk[:, 0] *= gL
            chunk[:, 1] *= gR

        n_write = min(len(buf) - pos, len(chunk))
        buf[pos : pos + n_write] = chunk[:n_write]
        pos += n_write
        rep += 1

    out[i0:i1] = buf
    return out


def tape_stop(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    curve_exp: float = 2.0,
    min_speed: float = 0.03,
) -> np.ndarray:
    """Apply a smooth vari-speed turntable / cassette brake over `[t_start, t_start+t_dur]`."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 64:
        return out

    src = out[i0:i1].copy()
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    speed = np.maximum(min_speed, (1.0 - u) ** curve_exp)
    read_pos = np.cumsum(speed)
    read_pos = np.clip(read_pos, 0.0, n - 1.001)

    p0 = np.floor(read_pos).astype(np.int64)
    p1 = np.minimum(p0 + 1, n - 1)
    frac = (read_pos - p0).astype(np.float32)[:, np.newaxis]
    warped = (src[p0] * (1.0 - frac) + src[p1] * frac).astype(np.float32)

    # Smooth tail fade-out on final 15% into silence
    nf = max(32, int(0.15 * n))
    warped[-nf:] *= np.linspace(1.0, 0.0, nf, dtype=np.float32)[:, np.newaxis]
    out[i0:i1] = warped
    return out


def reverse_slice_buildup(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    swell_exp: float = 1.6,
) -> np.ndarray:
    """Reverse `[t_start, t_start+t_dur]` with an exponential swell envelope into the downbeat."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 64:
        return out

    rev = out[i0:i1][::-1].copy()
    env = (np.linspace(0.15, 1.0, n, dtype=np.float32) ** swell_exp)[:, np.newaxis]
    out[i0:i1] = _micro_fade(rev * env, fade_samples=128)
    return out


def granular_freeze_cloud(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    grain_ms: float = 55.0,
    density: int = 4,
    shimmer_oct_prob: float = 0.35,
    wet: float = 0.85,
    seed: int = 42,
) -> np.ndarray:
    """Freeze a micro-buffer at `t_start` and scatter stereo-panned, octave-shimmered Hann grains."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 128:
        return out

    rng = np.random.default_rng(seed)
    grain_n = max(128, int(round(grain_ms * 0.001 * sr)))
    src_pool = out[i0 : min(len(out), i0 + grain_n * 3)].copy()
    if len(src_pool) < grain_n:
        return out

    cloud = np.zeros((n, 2), dtype=np.float32)
    hop = max(32, grain_n // max(density, 1))
    hann = np.hanning(grain_n).astype(np.float32)[:, np.newaxis]

    for pos in range(0, n - grain_n, hop):
        off = int(rng.integers(0, max(1, len(src_pool) - grain_n)))
        g = src_pool[off : off + grain_n].copy()
        if rng.random() < shimmer_oct_prob:
            # +1 octave (2x speed) or +5th (1.5x speed) micro-grain shimmer
            spd = 2.0 if rng.random() < 0.7 else 1.5
            g2 = _resample_linear(g, spd)
            if len(g2) < grain_n:
                g2 = np.tile(g2, (grain_n // len(g2) + 2, 1))[:grain_n]
            g = g2[:grain_n]
        g = g * hann
        pan = float(rng.uniform(-0.85, 0.85))
        gL = np.cos((pan + 1.0) * np.pi / 4.0)
        gR = np.sin((pan + 1.0) * np.pi / 4.0)
        cloud[pos : pos + grain_n, 0] += g[:, 0] * gL * 0.65
        cloud[pos : pos + grain_n, 1] += g[:, 1] * gR * 0.65

    cloud = _micro_fade(cloud, fade_samples=256)
    out[i0:i1] = (1.0 - wet) * out[i0:i1] + wet * cloud
    return out


def bitcrush_downsample(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    bits: int = 5,
    hold: int = 12,
    wet: float = 0.90,
) -> np.ndarray:
    """Apply zero-order sample-rate hold + bit-depth decimation over `[t_start, t_start+t_dur]`."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    if i1 - i0 < hold * 2:
        return out

    seg = out[i0:i1].copy()
    held = np.repeat(seg[::hold], hold, axis=0)[: len(seg)]
    levels = float(2 ** bits)
    crushed = (np.round(held * levels) / levels).astype(np.float32)
    out[i0:i1] = (1.0 - wet) * seg + wet * crushed
    return out


def ping_pong_tempo_delay(
    audio: np.ndarray,
    sr: int,
    delay_sec: float,
    feedback: float = 0.48,
    wet: float = 0.35,
    lp_hz: float = 5200.0,
    hp_hz: float = 280.0,
    n_taps: int = 8,
) -> np.ndarray:
    """Tempo-synced stereo ping-pong feedback delay with progressive bandpass filtering."""
    src = _ensure_stereo(audio)
    d = max(16, int(round(delay_sec * sr)))
    n = len(src)
    bp = butter(2, [hp_hz, min(lp_hz, sr * 0.45)], btype="bandpass", fs=SR_SAFE(sr), output="sos")

    wet_buf = np.zeros_like(src)
    tap_sig = sosfilt(bp, src, axis=0).astype(np.float32)
    gain = feedback
    for k in range(1, n_taps + 1):
        shift = k * d
        if shift >= n or gain < 0.01:
            break
        # Alternate L <-> R ping-pong swap on every tap + progressively darken
        if k % 2 == 1:
            wet_buf[shift:, 0] += tap_sig[: n - shift, 1] * gain
            wet_buf[shift:, 1] += tap_sig[: n - shift, 0] * (gain * 0.25)
        else:
            wet_buf[shift:, 0] += tap_sig[: n - shift, 0] * (gain * 0.25)
            wet_buf[shift:, 1] += tap_sig[: n - shift, 1] * gain
        tap_sig = sosfilt(bp, tap_sig, axis=0).astype(np.float32)
        gain *= feedback

    return (src + wet * wet_buf).astype(np.float32)


def SR_SAFE(sr: int) -> int:
    return max(8000, int(sr))


def comb_flange_buffer(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    delay_ms: float = 5.5,
    lfo_hz: float = 1.8,
    depth_ms: float = 2.8,
    feedback: float = 0.62,
    wet: float = 0.55,
) -> np.ndarray:
    """Short modulated feedback comb buffer for metallic hyper-resonant flanging."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 128:
        return out

    seg = out[i0:i1].copy()
    t = np.arange(n, dtype=np.float32) / sr
    mod_samples = (delay_ms + depth_ms * np.sin(2.0 * np.pi * lfo_hz * t)) * 0.001 * sr
    mod_int = np.clip(np.round(mod_samples).astype(np.int64), 1, n - 1)

    # Multi-tap feedforward + feedback approximation (vectorized & super fast on CPU!)
    res = np.zeros_like(seg)
    idx = np.arange(n, dtype=np.int64)
    g = feedback
    for k in range(1, 7):
        src_idx = idx - k * mod_int
        valid = src_idx >= 0
        res[valid] += seg[src_idx[valid]] * g
        g *= feedback

    out[i0:i1] = np.tanh((1.0 - wet) * seg + wet * (seg + res * 0.65)).astype(np.float32)
    return out


def rhythmic_gate(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    step_sec: float,
    pattern: Sequence[int] = (1, 0, 1, 1, 0, 1, 0, 1),
    floor: float = 0.04,
) -> np.ndarray:
    """Apply a beat-synced rhythmic buffer chopper over `[t_start, t_start+t_dur]`."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 64:
        return out

    step_n = max(32, int(round(step_sec * sr)))
    env = np.full(n, floor, dtype=np.float32)
    pos = 0
    k = 0
    ramp_n = min(64, step_n // 5)
    while pos < n:
        end = min(n, pos + step_n)
        if pattern[k % len(pattern)]:
            seg_len = end - pos
            seg_env = np.ones(seg_len, dtype=np.float32)
            rn = min(ramp_n, seg_len // 3)
            if rn > 1:
                seg_env[:rn] = np.linspace(floor, 1.0, rn, dtype=np.float32)
                seg_env[-rn:] = np.linspace(1.0, floor, rn, dtype=np.float32)
            env[pos:end] = seg_env
        pos = end
        k += 1

    out[i0:i1] *= env[:, np.newaxis]
    return out


# ---------------------------------------------------------------------------
# Vol. 2 Advanced Glitch / Spectral / Turntable / Resonator DSP Effects
# ---------------------------------------------------------------------------


def stutter_slice_scramble(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    slice_sec: float = 0.104167,
    reverse_prob: float = 0.35,
    pitch_jump_prob: float = 0.30,
    seed: int = 77,
) -> np.ndarray:
    """Breakcore / IDM beat-slicer: scrambles micro-slices with random reverse & pitch jumps."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    slice_n = max(64, int(round(slice_sec * sr)))
    n_slices = n // slice_n
    if n_slices < 2:
        return out

    rng = np.random.default_rng(seed)
    src = out[i0 : i0 + n_slices * slice_n].copy()
    slices = [src[k * slice_n : (k + 1) * slice_n].copy() for k in range(n_slices)]
    order = rng.permutation(n_slices)

    pitch_choices = [0.75, 1.25, 1.5, 2.0]  # -5 st, +4 st, +7 st, +12 st
    buf = np.zeros_like(src)
    for k, idx in enumerate(order):
        seg = slices[int(idx)].copy()
        if rng.random() < reverse_prob:
            seg = seg[::-1].copy()
        if rng.random() < pitch_jump_prob:
            spd = float(rng.choice(pitch_choices))
            seg = _resample_linear(seg, spd)
            if len(seg) < slice_n:
                seg = np.tile(seg, (slice_n // len(seg) + 2, 1))[:slice_n]
            else:
                seg = seg[:slice_n]
        buf[k * slice_n : (k + 1) * slice_n] = _micro_fade(seg, fade_samples=min(72, slice_n // 5))

    out[i0 : i0 + len(buf)] = buf
    return out


def spectral_fft_freeze_smear(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    n_fft: int = 2048,
    hop: int = 512,
    bin_scramble: int = 0,
    wet: float = 0.85,
    seed: int = 88,
) -> np.ndarray:
    """Phase-vocoder FFT spectral freeze & crystalline phase-randomized smear (with optional bin scramble)."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < n_fft:
        return out

    rng = np.random.default_rng(seed)
    src = out[i0:i1].copy()
    win = np.hanning(n_fft).astype(np.float32)

    # Capture reference magnitude spectrum from first frame
    ref_mag = np.abs(np.fft.rfft(src[:n_fft] * win[:, np.newaxis], axis=0))
    if bin_scramble > 1:
        # Locally permute frequency bins in blocks for metallic cyber-shimmer
        for b in range(4, len(ref_mag) - bin_scramble, bin_scramble):
            perm = rng.permutation(bin_scramble)
            ref_mag[b : b + bin_scramble] = ref_mag[b + perm]

    res = np.zeros((n, 2), dtype=np.float32)
    norm = np.zeros((n, 1), dtype=np.float32)
    n_bins = ref_mag.shape[0]

    for pos in range(0, n - n_fft, hop):
        # Blend frozen magnitude with live magnitude (75% frozen / 25% live movement)
        live_mag = np.abs(np.fft.rfft(src[pos : pos + n_fft] * win[:, np.newaxis], axis=0))
        mag = 0.78 * ref_mag + 0.22 * live_mag
        # Independent stereo random phases -> wide crystalline spectral cloud!
        phases = rng.uniform(-np.pi, np.pi, size=(n_bins, 2)).astype(np.float32)
        spec = mag * np.exp(1j * phases)
        frame = np.fft.irfft(spec, n=n_fft, axis=0).astype(np.float32) * win[:, np.newaxis]
        res[pos : pos + n_fft] += frame
        norm[pos : pos + n_fft] += (win ** 2)[:, np.newaxis]

    res /= np.maximum(norm, 1e-4)
    res = _micro_fade(res, fade_samples=256)
    out[i0:i1] = (1.0 - wet) * src + wet * res
    return out


def vinyl_scratch_wobble(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    cycles: float = 3.5,
    depth_sec: float = 0.14,
) -> np.ndarray:
    """DJ turntable forward/backward scratch scrub over `[t_start, t_start+t_dur]`."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 128:
        return out

    src = out[i0:i1].copy()
    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    # Forward drift + strong sinusoidal back-and-forth scrub
    read_pos = (u * n * 0.45) + (depth_sec * sr) * np.sin(2.0 * np.pi * cycles * (u ** 1.15))
    read_pos = np.clip(np.abs(read_pos), 0.0, n - 1.001)

    p0 = np.floor(read_pos).astype(np.int64)
    p1 = np.minimum(p0 + 1, n - 1)
    frac = (read_pos - p0).astype(np.float32)[:, np.newaxis]
    scratched = (src[p0] * (1.0 - frac) + src[p1] * frac).astype(np.float32)

    # Subtle vinyl fader-cut envelope on turnaround peaks
    vel = np.abs(np.gradient(read_pos))
    cut = np.clip(vel * 0.85 + 0.15, 0.15, 1.0).astype(np.float32)[:, np.newaxis]
    out[i0:i1] = _micro_fade(scratched * cut, fade_samples=96)
    return out


def ring_mod_chirp(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    f_start: float = 120.0,
    f_end: float = 2200.0,
    stereo_detune_hz: float = 9.0,
    wet: float = 0.80,
) -> np.ndarray:
    """Exponential carrier-sweep stereo ring modulator for sci-fi metallic sideband zaps."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 64:
        return out

    u = np.linspace(0.0, 1.0, n, dtype=np.float64)
    freq_l = f_start * ((f_end / max(f_start, 1.0)) ** u)
    freq_r = freq_l + stereo_detune_hz
    car_l = np.sin(2.0 * np.pi * np.cumsum(freq_l) / sr).astype(np.float32)
    car_r = np.sin(2.0 * np.pi * np.cumsum(freq_r) / sr).astype(np.float32)
    carrier = np.stack([car_l, car_r], axis=1)

    seg = out[i0:i1].copy()
    mod = seg * carrier * 1.45
    out[i0:i1] = (1.0 - wet) * seg + wet * mod
    return out


def karplus_metallic_resonator(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    midi_chord: Sequence[int] = (54, 61, 69, 76),
    feedback: float = 0.78,
    wet: float = 0.65,
) -> np.ndarray:
    """Excite a tuned multi-note comb bank so drums/synths ring like liquid-metal strings."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 256:
        return out

    seg = out[i0:i1].copy()
    res = np.zeros_like(seg)
    idx = np.arange(n, dtype=np.int64)

    for m in midi_chord:
        hz = 440.0 * (2.0 ** ((m - 69) / 12.0))
        d = max(12, int(round(sr / hz)))
        g = feedback
        for k in range(1, 14):
            shift = k * d
            if shift >= n or g < 0.02:
                break
            res[shift:] += seg[: n - shift] * (g / len(midi_chord))
            g *= feedback

    # Gentle high-cut inside resonator for liquid-metal warmth
    lp = butter(2, min(6800.0, sr * 0.45), btype="low", fs=sr, output="sos")
    res = sosfilt(lp, res, axis=0).astype(np.float32)
    out[i0:i1] = np.tanh((1.0 - wet) * seg + wet * (seg * 0.5 + res * 1.35)).astype(np.float32)
    return out


def cd_skip_dropout(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    skip_ms: float = 24.0,
    dropout_prob: float = 0.30,
    seed: int = 99,
) -> np.ndarray:
    """Scratched CD laser skip: ultra-tight 18-35 ms locked micro-loops + stark digital mute dropouts."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    skip_n = max(128, int(round(skip_ms * 0.001 * sr)))
    if n < skip_n * 2:
        return out

    rng = np.random.default_rng(seed)
    src = out[i0:i1].copy()
    buf = np.zeros_like(src)
    pos = 0
    while pos < n:
        end = min(n, pos + skip_n)
        if rng.random() < dropout_prob:
            buf[pos:end] = 0.0  # Hard digital optical-read dropout!
        else:
            # Either repeat previous micro-frame (laser stuck!) or grab current
            src_pos = max(0, pos - skip_n) if (pos >= skip_n and rng.random() < 0.65) else pos
            chunk = src[src_pos : min(n, src_pos + (end - pos))]
            buf[pos : pos + len(chunk)] = chunk
        pos = end

    out[i0:i1] = buf
    return out


def bouncing_ball_delay(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    initial_delay_sec: float = 0.24,
    shrink_ratio: float = 0.72,
    n_bounces: int = 14,
    decay: float = 0.86,
    wet: float = 0.85,
) -> np.ndarray:
    """Accelerating bouncing-ball gravity echo whose repeats speed up until fusing into a buzz."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    n = i1 - i0
    if n < 256:
        return out

    # Capture initial transient hit (~140 ms) to bounce
    hit_n = min(n, max(128, int(round(min(0.14, initial_delay_sec * 0.8) * sr))))
    hit = _micro_fade(out[i0 : i0 + hit_n].copy(), fade_samples=48)

    buf = np.zeros((n, 2), dtype=np.float32)
    cur_t = 0.0
    dt = initial_delay_sec
    gain = 1.0
    for k in range(n_bounces):
        p = int(round(cur_t * sr))
        if p >= n or gain < 0.03:
            break
        # Alternate subtle stereo bounce pan
        gL, gR = (1.0, 0.55) if (k % 2 == 0) else (0.55, 1.0)
        nw = min(n - p, len(hit))
        buf[p : p + nw, 0] += hit[:nw, 0] * gain * gL
        buf[p : p + nw, 1] += hit[:nw, 1] * gain * gR
        cur_t += dt
        dt = max(0.008, dt * shrink_ratio)
        gain *= decay

    out[i0:i1] = np.tanh((1.0 - wet) * out[i0:i1] + wet * buf).astype(np.float32)
    return out


def wavefold_chaos_shaper(
    audio: np.ndarray,
    sr: int,
    t_start: float,
    t_dur: float,
    drive: float = 3.8,
    wet: float = 0.82,
) -> np.ndarray:
    """Buchla-style West-Coast wavefolder with asymmetric stereo harmonic folding."""
    out = _ensure_stereo(audio)
    i0 = max(0, int(round(t_start * sr)))
    i1 = min(len(out), int(round((t_start + t_dur) * sr)))
    if i1 - i0 < 64:
        return out

    seg = out[i0:i1].copy()
    # Asymmetric L/R fold drive creates wide, metallic, hyper-plastic overtones
    folded_l = np.sin(np.pi * drive * seg[:, 0]) * 0.78
    folded_r = np.sin(np.pi * (drive * 1.18) * seg[:, 1] + 0.15) * 0.78
    folded = np.stack([folded_l, folded_r], axis=1).astype(np.float32)
    out[i0:i1] = (1.0 - wet) * seg + wet * folded
    return out


def process_hyperpop_vocal(
    audio: np.ndarray,
    sr: int = 44100,
    preset: str = "gecs_blown",
    bpm: float = 169.0,
) -> np.ndarray:
    """Post-RVC v2 hyperpop vocal transformation (`nightcore_pc`, `gecs_blown`, `glitchcore_shred`)."""
    import subprocess
    import tempfile
    import pedalboard as pb
    import soundfile as sf

    st = _ensure_stereo(audio)
    mono = st.mean(axis=1)
    beat = 60.0 / bpm
    step = beat / 4.0

    def _pitch_shift(sig: np.ndarray, pitch_st: float, preserve_formant: bool) -> np.ndarray:
        with tempfile.TemporaryDirectory() as td:
            inp = f"{td}/in.wav"
            outp = f"{td}/out.wav"
            sf.write(inp, sig.astype(np.float32), sr, subtype="PCM_16")
            cmd = ["rubberband", "-3", "-p", f"{pitch_st:.2f}"]
            if preserve_formant:
                cmd.append("--formant")
            cmd += [inp, outp]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            y, _ = sf.read(outp, dtype="float32")
            return y.mean(axis=1) if y.ndim > 1 else y

    def _haas_double(sig: np.ndarray, delay_ms: float = 13.0, width: float = 0.65) -> np.ndarray:
        d = max(1, int(round(delay_ms * 0.001 * sr)))
        L = sig.copy()
        R = np.zeros_like(sig)
        if d < len(sig):
            R[d:] = sig[:-d]
        return np.stack([L + width * R * 0.25, R * width + L * (1.0 - width * 0.45)], axis=1).astype(np.float32)

    if preset == "nightcore_pc":
        # A. G. Cook / Hannah Diamond / PC Music crystalline plastic sheen:
        # +3.5 st WITHOUT --formant -> authentic bright nightcore formant lift!
        pitched = _pitch_shift(mono, pitch_st=3.5, preserve_formant=False)
        fx = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=210.0),
            pb.PeakFilter(cutoff_frequency_hz=3600.0, gain_db=4.5, q=0.9),
            pb.HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=5.0),
            pb.Compressor(threshold_db=-22.0, ratio=6.0, attack_ms=2.0, release_ms=55.0),
            pb.Chorus(rate_hz=2.2, depth=0.35, mix=0.35),
            pb.Distortion(drive_db=3.0),
        ])(pitched[np.newaxis, :], sr)[0].astype(np.float32)
        out = _haas_double(fx, delay_ms=11.0, width=0.72)
        out = ping_pong_tempo_delay(out, sr, delay_sec=beat * 0.75, feedback=0.38, wet=0.26, lp_hz=9500.0)
        return np.clip(out, -0.98, 0.98).astype(np.float32)

    if preset == "gecs_blown":
        # Laura Les / 100 gecs blown-out hyperpop vocal:
        # +3.0 st bright formant lift + heavy OTT squeeze + overdrive + metallic comb + micro-stutters!
        pitched = _pitch_shift(mono, pitch_st=3.0, preserve_formant=False)
        fx = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=220.0),
            pb.PeakFilter(cutoff_frequency_hz=2900.0, gain_db=5.5, q=0.85),
            pb.HighShelfFilter(cutoff_frequency_hz=7200.0, gain_db=4.5),
            pb.Compressor(threshold_db=-24.0, ratio=8.0, attack_ms=1.5, release_ms=45.0),
            pb.Distortion(drive_db=8.5),
            pb.Clipping(threshold_db=-3.5),
        ])(pitched[np.newaxis, :], sr)[0].astype(np.float32)
        out = _haas_double(fx, delay_ms=14.0, width=0.82)
        dur = len(out) / sr
        # Subtle metallic plastic tube comb + wavefold sizzle on peaks
        out = comb_flange_buffer(out, sr, 0.0, dur, delay_ms=4.2, lfo_hz=2.8, depth_ms=1.4, feedback=0.42, wet=0.28)
        out = wavefold_chaos_shaper(out, sr, 0.0, dur, drive=1.45, wet=0.22)
        out = ping_pong_tempo_delay(out, sr, delay_sec=beat * 0.75, feedback=0.44, wet=0.28, lp_hz=8800.0)
        # Signature hyperpop micro-buffer stutter right before the end!
        if dur > 1.2:
            out = buffer_stutter_repeat(
                out, sr, t_start=max(0.0, dur - 0.65), t_dur=0.45,
                slice_sec=step, pitch_step_st=1.0, ping_pong=True, accelerate=True,
            )
        return np.clip(out, -0.98, 0.98).astype(np.float32)

    if preset == "glitchcore_shred":
        # Dariacore / Glitchcore hyper-shred:
        # +5.0 st chipmunk formant lift + 6-bit downsample + ping-pong + micro-ratchets + spectral tail!
        pitched = _pitch_shift(mono, pitch_st=5.0, preserve_formant=False)
        fx = pb.Pedalboard([
            pb.HighpassFilter(cutoff_frequency_hz=250.0),
            pb.PeakFilter(cutoff_frequency_hz=3800.0, gain_db=5.0, q=0.9),
            pb.Compressor(threshold_db=-24.0, ratio=8.0, attack_ms=1.5, release_ms=40.0),
            pb.Distortion(drive_db=6.5),
        ])(pitched[np.newaxis, :], sr)[0].astype(np.float32)
        out = _haas_double(fx, delay_ms=16.0, width=0.88)
        dur = len(out) / sr
        out = bitcrush_downsample(out, sr, 0.0, dur, bits=6, hold=6, wet=0.45)
        out = ping_pong_tempo_delay(out, sr, delay_sec=step * 2.0, feedback=0.48, wet=0.32, lp_hz=9800.0)
        if dur > 2.0:
            out = buffer_stutter_repeat(
                out, sr, t_start=dur * 0.45, t_dur=0.35, slice_sec=step / 2.0, pitch_step_st=1.5, ping_pong=True
            )
            out = spectral_fft_freeze_smear(
                out, sr, t_start=max(0.0, dur - 0.85), t_dur=0.80, n_fft=2048, hop=512, bin_scramble=6, wet=0.65
            )
        return np.clip(out, -0.98, 0.98).astype(np.float32)

    raise ValueError(f"Unknown hyperpop vocal preset: {preset}")


def apply_darkwave_vocoder(
    modulator: np.ndarray,
    carrier: np.ndarray,
    sr: int = 44100,
    n_bands: int = 28,
    f_min: float = 120.0,
    f_max: float = 9600.0,
    env_ms: float = 14.0,
    sibilance_blend: float = 0.28,
    stereo_spread: float = 0.35,
    wet: float = 0.72,
    dry_lead: float = 0.38,
) -> np.ndarray:
    """
    Mr.Kitty / Roland VP-330 / MicroKORG-style 28-band stereo darkwave channel vocoder.
    - Modulator: vocal waveform (mono or stereo; e.g., RVC v2 + Hard Auto-Tune)
    - Carrier: rich unfiltered stereo synth chord stack (e.g., Vital supersaw)
    - Equalizes carrier band RMS so upper vocal formants (2–6 kHz) sparkle clearly,
      alternates band stereo pan for wide darkwave halo, and blends high-passed (>4.8 kHz)
      unvoiced sibilance so lyrics stay razor-clear.
    """
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfilt, sosfiltfilt

    def _as_stereo(x: np.ndarray) -> np.ndarray:
        a = np.nan_to_num(x.astype(np.float32))
        return np.stack([a, a], axis=1) if a.ndim == 1 else a[:, :2]

    mod_st = _as_stereo(modulator)
    car_st = _as_stereo(carrier)
    n = min(len(mod_st), len(car_st))
    mod_st = mod_st[:n]
    car_st = car_st[:n]
    mod_mono = mod_st.mean(axis=1).astype(np.float32)

    edges = np.geomspace(f_min, min(f_max, sr * 0.45), n_bands + 1)
    env_win = max(8, int(round(env_ms * 0.001 * sr)))
    voc_out = np.zeros((n, 2), dtype=np.float32)

    for k in range(n_bands):
        f_lo, f_hi = float(edges[k]), float(edges[k + 1])
        sos = butter(2, [f_lo, f_hi], btype="bandpass", fs=sr, output="sos")

        # Modulator band RMS envelope (fast syllable tracking)
        m_band = sosfilt(sos, mod_mono).astype(np.float32)
        env = np.sqrt(uniform_filter1d(m_band ** 2, size=env_win) + 1e-12).astype(np.float32)

        # Carrier band normalized to unit RMS so upper formants stay bright & glassy
        c_band = sosfilt(sos, car_st, axis=0).astype(np.float32)
        c_rms = float(np.sqrt(np.mean(c_band ** 2) + 1e-12))
        if c_rms > 1e-6:
            c_band *= 1.0 / c_rms

        # Alternating micro-pan across bands for lush stereo darkwave choral width
        pan = stereo_spread if (k % 2 == 0) else -stereo_spread
        gL = float(np.cos((pan + 1.0) * np.pi / 4.0))
        gR = float(np.sin((pan + 1.0) * np.pi / 4.0))

        # Slight presence lift on 1.5–5.5 kHz formant bands
        fc = np.sqrt(f_lo * f_hi)
        formant_boost = 1.35 if (1400.0 <= fc <= 5500.0) else 1.0

        voc_out[:, 0] += c_band[:, 0] * env * gL * formant_boost
        voc_out[:, 1] += c_band[:, 1] * env * gR * formant_boost

    # Match vocoder output active RMS to modulator active RMS
    active = np.abs(mod_mono) > 0.015
    if np.any(active):
        m_rms = float(np.sqrt(np.mean(mod_st[active] ** 2) + 1e-12))
        v_rms = float(np.sqrt(np.mean(voc_out[active] ** 2) + 1e-12))
        if v_rms > 1e-7:
            voc_out *= m_rms / v_rms

    # Unvoiced sibilance / consonant bypass (> 4.8 kHz HPF from dry modulator)
    if sibilance_blend > 0.0 and n > 64:
        hp = butter(3, 4800.0, btype="high", fs=sr, output="sos")
        sib = sosfiltfilt(hp, mod_st, axis=0).astype(np.float32)
        voc_out = voc_out + sibilance_blend * sib

    # Gate dead silence from modulator so carrier never bleeds between phrases
    mod_env = np.sqrt(uniform_filter1d(mod_mono ** 2, size=int(0.03 * sr)) + 1e-12)
    gate = np.clip(mod_env / 0.006, 0.0, 1.0)[:, np.newaxis].astype(np.float32)
    voc_out *= gate

    # Parallel Mr.Kitty blend: wide vocoder chord halo + centered hard-autotuned lead
    blended = wet * voc_out + dry_lead * mod_st
    return np.nan_to_num(blended).astype(np.float32)


def apply_glados_vocal_fx(
    audio: np.ndarray,
    sr: int = 44100,
    metallic_wet: float = 0.36,
    ring_wet: float = 0.10,
    intercom_drive_db: float = 3.5,
) -> np.ndarray:
    """
    Portal / Portal 2 GLaDOS (Aperture Science AI) vocal processor.
    Designed to run directly after RVC v2 + 100% Hard Auto-Tune (0 ms flat pitch steps):
      1. Clinical Aperture PA EQ: HPF 260 Hz (strips human chest warmth), nasal/metallic
         intercom peaks at 1.45 kHz (+3.5 dB) & 3.4 kHz (+4.2 dB), LPF 9.8 kHz.
      2. Dual ultra-short metallic comb resonators (6.4 ms & 11.3 ms, feedback ~0.42)
         creating GLaDOS's signature hollow synthetic tube ring (*Still Alive* / *Want You Gone*).
      3. Subtle synthetic ring-mod shimmer (32 Hz robotic warble + faint 1250 Hz carrier)
         keeping lyrics 100% intelligible while sounding unmistakably artificial.
      4. Tight PA speaker compression + light saturation + 26 ms Aperture testing-chamber slap.
    """
    import pedalboard as pb
    from scipy.ndimage import uniform_filter1d

    a = np.nan_to_num(audio.astype(np.float32))
    mono = a.mean(axis=1) if a.ndim == 2 else a.copy()
    n = len(mono)

    # 1. Clinical Aperture Science PA speaker EQ & hard robotic compression
    pre = pb.Pedalboard([
        pb.HighpassFilter(cutoff_frequency_hz=260.0),
        pb.PeakFilter(cutoff_frequency_hz=680.0, gain_db=-2.5, q=1.2),
        pb.PeakFilter(cutoff_frequency_hz=1450.0, gain_db=3.5, q=1.4),
        pb.PeakFilter(cutoff_frequency_hz=3400.0, gain_db=4.2, q=1.2),
        pb.Compressor(threshold_db=-22.0, ratio=7.0, attack_ms=1.5, release_ms=42.0),
        pb.Gain(gain_db=4.0),
        pb.Distortion(drive_db=intercom_drive_db),
        pb.LowpassFilter(cutoff_frequency_hz=9800.0),
    ])(mono[np.newaxis, :], sr)[0].astype(np.float32)

    # 2. Dual ultra-short metallic comb resonators (6.4 ms & 11.3 ms -> hollow Portal AI ring)
    def _short_comb(sig: np.ndarray, delay_ms: float, fb: float) -> np.ndarray:
        d = max(16, int(round(delay_ms * 0.001 * sr)))
        # 4-tap IIR approximation via vectorized delay taps (fast & zero-loop!)
        out = sig.copy()
        g = fb
        for tap in range(1, 7):
            off = tap * d
            if off >= len(sig):
                break
            out[off:] += g * sig[:-off]
            g *= fb
        return out

    comb_l = _short_comb(pre, delay_ms=6.4, fb=0.44)
    comb_r = _short_comb(pre, delay_ms=11.3, fb=0.40)

    # 3. Subtle robotic ring-mod shimmer (32 Hz cold vibrato-buzz + faint 1250 Hz synthetic edge)
    t = np.arange(n, dtype=np.float32) / sr
    mod_32 = np.sin(2.0 * np.pi * 32.0 * t).astype(np.float32)
    mod_hi = np.sin(2.0 * np.pi * 1250.0 * t).astype(np.float32)
    ring_sig = pre * (0.75 * mod_32 + 0.25 * mod_hi)

    # 4. Short 26 ms Aperture testing-chamber metallic slapback
    slap_d = int(0.026 * sr)
    slap = np.zeros_like(pre)
    if slap_d < n:
        slap[slap_d:] = pre[:-slap_d] * 0.22

    # Combine into tight, slightly stereo metallic Aperture AI voice
    dry_w = 1.0 - metallic_wet
    L = dry_w * pre + metallic_wet * comb_l + ring_wet * ring_sig + slap
    R = dry_w * pre + metallic_wet * comb_r + ring_wet * ring_sig + slap * 0.85
    out = np.stack([L, R], axis=1).astype(np.float32)

    # Gate dead silence cleanly & match active RMS to input
    env = np.sqrt(uniform_filter1d(mono ** 2, size=int(0.025 * sr)) + 1e-12)
    gate = np.clip(env / 0.006, 0.0, 1.0)[:, np.newaxis].astype(np.float32)
    out *= gate

    active = np.abs(mono) > 0.015
    if np.any(active):
        in_rms = float(np.sqrt(np.mean(mono[active] ** 2) + 1e-12))
        out_rms = float(np.sqrt(np.mean(out[active] ** 2) + 1e-12))
        if out_rms > 1e-7:
            out *= in_rms / out_rms

    return np.nan_to_num(out).astype(np.float32)




