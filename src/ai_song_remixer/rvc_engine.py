"""
Studio-Grade CPU ONNX RVC v2 Engine (`rvc_engine.py`)
=====================================================
Reusable, GPU-free Retrieval-based Voice Conversion (RVC v2) engine using ONNX Runtime:
  1. **ContentVec-768** (`vec-768-layer-12.onnx`) linguistic feature extraction
  2. **Neural RMVPE** (`rmvpe.onnx`) pitch tracking (100 Hz, 32-frame chunked UNet +
     3-frame median despiking) — eliminates `pyworld.dio` voice cracks & octave flips
  3. **Auto-Register Matching** (`target_median_f0_hz` or manual `f0_up_key` semitones)
     so the RVC model always runs cleanly inside its trained vocal sweet spot
  4. **RMS Envelope Preservation** (`rms_mix_rate`) to keep silence clean & rap transients sharp
  5. **Parallel Consonant Recovery** (`consonant_blend` > 4.8 kHz HPF from dry guide)
     to restore crisp `s/t/k/ch` articulation softened by NSF-HiFiGAN vocoding
"""

from __future__ import annotations

import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import onnxruntime as ort
from scipy.signal import butter, medfilt, resample_poly, sosfiltfilt, stft


DEFAULT_RVC_DIR = os.environ.get("AI_REMIXER_RVC_DIR", os.path.join(".", "models", "rvc"))


def _hz_to_mel_htk(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz_htk(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _make_rmvpe_mel_basis(sr: int = 16000, n_fft: int = 1024, n_mels: int = 128, fmin: float = 30.0, fmax: float = 8000.0) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0, sr / 2.0, n_freqs)
    mels = np.linspace(_hz_to_mel_htk(fmin), _hz_to_mel_htk(fmax), n_mels + 2)
    mel_f = _mel_to_hz_htk(mels)
    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights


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


def _smooth_rms_env(sig: np.ndarray, sr: int, win_ms: float = 25.0) -> np.ndarray:
    win = max(8, int(round(win_ms * 0.001 * sr)))
    sq = sig.astype(np.float32) ** 2
    return np.sqrt(np.convolve(sq, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-10).astype(np.float32)


class RvcEngine:
    """
    Reusable CPU ONNX RVC v2 engine with cached ContentVec-768 + RMVPE sessions.
    """

    def __init__(self, rvc_dir: str = DEFAULT_RVC_DIR, sr: int = 44100):
        self.rvc_dir = rvc_dir
        self.sr = sr
        self.vec_sess = ort.InferenceSession(
            os.path.join(rvc_dir, "vec-768-layer-12.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.rmvpe_sess = ort.InferenceSession(
            os.path.join(rvc_dir, "rmvpe.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.rmvpe_in_name = self.rmvpe_sess.get_inputs()[0].name
        self.mel_basis = _make_rmvpe_mel_basis(16000, 1024, 128, 30.0, 8000.0)
        self.hann_win = np.hanning(1025)[:-1].astype(np.float32)
        self.cents_mapping = 20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
        self._voice_cache: Dict[str, ort.InferenceSession] = {}

    def _get_voice_sess(self, model_name: str) -> ort.InferenceSession:
        path = model_name if os.path.isabs(model_name) else os.path.join(self.rvc_dir, model_name)
        if path not in self._voice_cache:
            self._voice_cache[path] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        return self._voice_cache[path]

    def extract_rmvpe_f0(self, wav_16k: np.ndarray, thred: float = 0.03) -> np.ndarray:
        """Neural RMVPE F0 extraction at 100 Hz (10ms/frame) with 3-frame median despiking."""
        n_fft = 1024
        hop = 160
        _, _, Z = stft(
            wav_16k, fs=16000, window=self.hann_win, nperseg=n_fft,
            noverlap=n_fft - hop, boundary="zeros", padded=True,
        )
        mag = np.abs(Z) * float(self.hann_win.sum())
        mel = np.log(np.clip(self.mel_basis @ mag, 1e-5, None)).astype(np.float32)

        T_total = mel.shape[1]
        chunk_t = 1024
        probs_list = []
        for pos in range(0, T_total, chunk_t):
            seg = mel[:, pos : pos + chunk_t]
            orig_len = seg.shape[1]
            pad_t = (32 - (orig_len % 32)) % 32
            if pad_t > 0:
                seg = np.pad(seg, ((0, 0), (0, pad_t)), mode="reflect")
            out = self.rmvpe_sess.run(None, {self.rmvpe_in_name: seg[None, :, :]})[0][0]
            probs_list.append(out[:orig_len])

        hidden = np.concatenate(probs_list, axis=0)
        centers = np.argmax(hidden, axis=1)
        f0 = np.zeros(T_total, dtype=np.float32)
        for t in range(T_total):
            c = int(centers[t])
            if hidden[t, c] <= thred:
                continue
            lo = max(0, c - 4)
            hi = min(360, c + 5)
            w = hidden[t, lo:hi]
            cents = float(np.sum(w * self.cents_mapping[lo:hi]) / (np.sum(w) + 1e-9))
            f0[t] = 10.0 * (2.0 ** (cents / 1200.0))

        # Despike stray 10ms voiced/unvoiced octave glitches
        voiced = f0 > 0.0
        if np.sum(voiced) > 5:
            f0_med = medfilt(f0, kernel_size=3).astype(np.float32)
            f0 = np.where(voiced, np.where(f0_med > 0, f0_med, f0), 0.0)
        return f0

    def convert(
        self,
        mono_in: np.ndarray,
        model_name: str = "woman_2.onnx",
        f0_up_key: Optional[float] = None,
        target_median_f0_hz: Optional[float] = 210.0,
        rms_mix_rate: float = 0.30,
        consonant_blend: float = 0.18,
        autotune_scale_pcs: Optional[Tuple[int, ...]] = None,
        autotune_strength: float = 0.0,
        seed: int = 42,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Convert a mono `self.sr` vocal waveform via ContentVec-768 + RMVPE + RVC v2 ONNX.
        If `f0_up_key` is None and `target_median_f0_hz` is set, automatically shifts pitch
        into the target model's natural median register!
        If `autotune_scale_pcs` (tuple of MIDI pitch classes 0..11, e.g. G harmonic minor
        `(7, 9, 10, 0, 2, 3, 6)`) and `autotune_strength > 0` are provided, hard-quantizes
        the RMVPE F0 contour into razor-flat, zero-vibrato Auto-Tune steps prior to
        NSF-HiFiGAN synthesis.
        """
        t0 = time.time()
        if mono_in.ndim == 2:
            mono_in = mono_in.mean(axis=1)
        mono_in = mono_in.astype(np.float32)

        # Pad 100ms silence on both ends for clean edge frames
        pad = int(0.10 * self.sr)
        padded = np.pad(mono_in.astype(np.float64), (pad, pad))
        wav_16k = resample_poly(padded, 16000, self.sr).astype(np.float32)

        # 1. Inspect target RVC model version (768 = RVC v2, 256 = RVC v1) & extract ContentVec features
        rvc_sess = self._get_voice_sess(model_name)
        expected_dim = rvc_sess.get_inputs()[0].shape[2]
        if expected_dim == 256:
            v1_path = os.path.join(self.rvc_dir, "vec-256-layer-9.onnx")
            if not os.path.exists(v1_path):
                raise ValueError(f"{model_name} is an RVC v1 (256-dim) model; place vec-256-layer-9.onnx in {self.rvc_dir}")
            if not hasattr(self, "_vec256_sess"):
                self._vec256_sess = ort.InferenceSession(v1_path, providers=["CPUExecutionProvider"])
            feats = self._vec256_sess.run(None, {"source": wav_16k[None, None, :]})[0]
        else:
            feats = self.vec_sess.run(None, {"source": wav_16k[None, None, :]})[0]
        phone = np.repeat(feats, 2, axis=1).astype(np.float32)
        T = phone.shape[1]

        # 2. Neural RMVPE pitch extraction at 100 Hz
        f0 = self.extract_rmvpe_f0(wav_16k, thred=0.03)
        if len(f0) < T:
            f0 = np.pad(f0, (0, T - len(f0)), mode="edge")
        else:
            f0 = f0[:T]

        # Auto-compute optimal f0_up_key if not explicitly overridden
        voiced = f0[f0 > 45.0]
        src_med_f0 = float(np.median(voiced)) if len(voiced) > 5 else 130.0
        if f0_up_key is None:
            if target_median_f0_hz is not None and src_med_f0 > 45.0:
                f0_up_key = float(np.clip(12.0 * np.log2(target_median_f0_hz / src_med_f0), -12.0, 14.0))
            else:
                f0_up_key = 0.0

        f0_shifted = f0 * (2.0 ** (f0_up_key / 12.0))

        # Optional native RMVPE-stage Hard Auto-Tune (0 ms robotic staircase pitch snap!)
        if autotune_scale_pcs is not None and autotune_strength > 0.0:
            strength = float(np.clip(autotune_strength, 0.0, 1.0))
            allowed = np.array(
                [12 * octv + pc for octv in range(1, 9) for pc in autotune_scale_pcs],
                dtype=np.float32,
            )
            vmask = f0_shifted > 45.0
            if np.any(vmask):
                midi = 69.0 + 12.0 * np.log2(f0_shifted[vmask] / 440.0)
                idx_near = np.argmin(np.abs(midi[:, None] - allowed[None, :]), axis=1)
                snapped_midi = allowed[idx_near]
                # 5-frame (50 ms) median staircase locks out vibrato & micro-slides into robotic steps
                if len(snapped_midi) >= 5:
                    snapped_midi = medfilt(snapped_midi, kernel_size=5).astype(np.float32)
                blended_midi = (1.0 - strength) * midi + strength * snapped_midi
                f0_shifted = f0_shifted.copy()
                f0_shifted[vmask] = (440.0 * (2.0 ** ((blended_midi - 69.0) / 12.0))).astype(np.float32)

        pitch = _f0_to_coarse(f0_shifted)[None, :]
        pitchf = f0_shifted.astype(np.float32)[None, :]

        # 3. Run RVC ONNX Synthesizer
        rng = np.random.default_rng(seed)
        rnd = rng.standard_normal((1, 192, T)).astype(np.float32)
        out = rvc_sess.run(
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
        y = resample_poly(wav_rvc.astype(np.float64), self.sr, sr_rvc).astype(np.float32)

        # Strip padding & match exact input length
        if len(y) > pad + len(mono_in):
            y = y[pad : pad + len(mono_in)]
        elif len(y) > pad:
            y = np.pad(y[pad:], (0, max(0, len(mono_in) - (len(y) - pad))))
        else:
            y = np.zeros_like(mono_in)
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        # 4. RMS Envelope Preservation (`rms_mix_rate`) — keeps quiet gaps silent & transients punchy!
        if rms_mix_rate > 0.0:
            env_in = _smooth_rms_env(mono_in, self.sr, win_ms=25.0)
            env_out = _smooth_rms_env(y, self.sr, win_ms=25.0)
            # Match overall RMS first
            scale = float(np.sqrt(np.mean(mono_in ** 2) + 1e-10) / np.sqrt(np.mean(y ** 2) + 1e-10))
            y *= scale
            env_out *= scale
            ratio = np.clip((env_in / (env_out + 1e-5)) ** rms_mix_rate, 0.05, 2.5)
            # Gate dead silence from input
            gate = np.clip(env_in / 0.008, 0.0, 1.0)
            y = (y * ratio * gate).astype(np.float32)

        # 5. Parallel Crisp Consonant Recovery (> 4.8 kHz HPF from dry guide)
        if consonant_blend > 0.0 and len(mono_in) > 64:
            hp = butter(3, 4800.0, btype="high", fs=self.sr, output="sos")
            cons = sosfiltfilt(hp, mono_in).astype(np.float32)
            y = (y + consonant_blend * cons).astype(np.float32)

        elapsed = time.time() - t0
        return np.nan_to_num(y).astype(np.float32), {
            "src_med_f0_hz": round(src_med_f0, 1),
            "f0_up_key_st": round(f0_up_key, 2),
            "sr_rvc": sr_rvc,
            "elapsed_s": round(elapsed, 2),
        }
