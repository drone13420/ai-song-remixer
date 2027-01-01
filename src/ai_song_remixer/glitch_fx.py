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
