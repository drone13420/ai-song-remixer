"""
Reusable F5-TTS Zero-Shot Prosody Engine (`f5_engine.py`)
=========================================================
High-expressiveness initial TTS generator using `F5-TTS` (`F5TTS_v1_Base` + Vocos)
with a swappable reference-prosody preset bank, automatic disk caching, CPU-safe
`torchaudio.load` patching, and seamless isolated-venv subprocess execution so it
can be called directly from any `ai-song-remixer` workflow without PyTorch/ONNX
dependency conflicts.

Environment Variables (all optional, portable defaults):
  - `AI_REMIXER_F5_PYTHON` : Path to Python binary with `f5-tts` + `torch` installed.
                             If omitted, uses in-process `f5_tts` if available.
  - `AI_REMIXER_REF_DIR`   : Directory holding reference `.wav` clips (default: `./refs`)
  - `AI_REMIXER_CACHE_DIR` : Disk cache directory for generated bars (default: `./.cache/f5_tts`)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


@dataclass(frozen=True)
class ProsodyPreset:
    name: str
    ref_filename: str
    ref_text: str
    default_speed: float = 1.06
    default_nfe_step: int = 16
    description: str = ""


# Built-in swappable reference-prosody preset bank (resolved inside ref_dir)
PROSODY_PRESETS: Dict[str, ProsodyPreset] = {
    "dramatic_radio": ProsodyPreset(
        name="dramatic_radio",
        ref_filename="dramatic_radio.wav",
        ref_text="new dimensions in time and space. These are stories of the future.",
        default_speed=1.08,
        default_nfe_step=16,
        description="Theatrical, resonant 1955 sci-fi radio announcer cadence (~155 Hz).",
    ),
    "hype_speech": ProsodyPreset(
        name="hype_speech",
        ref_filename="hype_speech.wav",
        ref_text="That all changes starting right here and right now.",
        default_speed=1.08,
        default_nfe_step=16,
        description="Assertive, emphatic public-address cadence with punchy stressed syllables.",
    ),
    "studio_vocal": ProsodyPreset(
        name="studio_vocal",
        ref_filename="studio_vocal.wav",
        ref_text="And I know that better days are coming soon.",
        default_speed=1.02,
        default_nfe_step=16,
        description="Airy, melodic female studio vocal timbre for hooks and softer phrasing.",
    ),
}


def _cache_key(ref_path: str, ref_text: str, gen_text: str, speed: float, nfe_step: int, seed: int) -> str:
    h = hashlib.sha256()
    h.update(f"{os.path.basename(ref_path)}|{ref_text}|{gen_text}|{speed:.3f}|{nfe_step}|{seed}".encode("utf-8"))
    if os.path.exists(ref_path):
        st = os.stat(ref_path)
        h.update(f"|{st.st_size}|{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()[:16]


def _trim_and_resample(wav: np.ndarray, sr_in: int, sr_out: int = 44100) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    y = resample_poly(wav.astype(np.float64), sr_out, sr_in).astype(np.float32) if sr_in != sr_out else wav.astype(np.float32)
    nz = np.where(np.abs(y) > 0.012)[0]
    if len(nz) > 200:
        y = y[max(0, nz[0] - 250) : min(len(y), nz[-1] + 550)]
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class F5Engine:
    """
    Portable F5-TTS Zero-Shot Prosody Cloning Engine with preset bank & disk caching.
    """

    def __init__(
        self,
        ref_dir: Optional[str] = None,
        cache_dir: Optional[str] = None,
        f5_python: Optional[str] = None,
        device: str = "cpu",
        sr_out: int = 44100,
    ):
        self.ref_dir = ref_dir or os.environ.get("AI_REMIXER_REF_DIR", os.path.join(".", "refs"))
        self.cache_dir = cache_dir or os.environ.get("AI_REMIXER_CACHE_DIR", os.path.join(".", ".cache", "f5_tts"))
        self.f5_python = f5_python or os.environ.get("AI_REMIXER_F5_PYTHON")
        self.device = device
        self.sr_out = sr_out
        self._inproc_model: Any = None
        os.makedirs(self.cache_dir, exist_ok=True)

    @staticmethod
    def list_presets() -> Dict[str, str]:
        return {k: v.description for k, v in PROSODY_PRESETS.items()}

    def resolve_preset(
        self,
        style: str = "dramatic_radio",
        ref_wav: Optional[str] = None,
        ref_text: Optional[str] = None,
        speed: Optional[float] = None,
        nfe_step: Optional[int] = None,
    ) -> Tuple[str, str, float, int]:
        if ref_wav and ref_text:
            return ref_wav, ref_text, float(speed or 1.06), int(nfe_step or 16)
        if style not in PROSODY_PRESETS:
            raise ValueError(f"Unknown style {style!r}. Available: {list(PROSODY_PRESETS.keys())}")
        p = PROSODY_PRESETS[style]
        wav_path = ref_wav or os.path.join(self.ref_dir, p.ref_filename)
        if not os.path.exists(wav_path):
            raise FileNotFoundError(
                f"Reference clip not found: {wav_path}. Place {p.ref_filename} in {self.ref_dir} "
                f"or pass explicit ref_wav + ref_text."
            )
        return (
            wav_path,
            ref_text or p.ref_text,
            float(speed if speed is not None else p.default_speed),
            int(nfe_step if nfe_step is not None else p.default_nfe_step),
        )

    def _run_batch_inproc(self, jobs: List[Dict[str, Any]]) -> None:
        import torch
        import torchaudio
        from f5_tts.api import F5TTS

        # Patch torchaudio.load on CPU-only Linux hosts where torchcodec looks for libnvrtc.so
        def _sf_load(uri, *args, **kwargs):
            w, s = sf.read(str(uri), dtype="float32")
            w = w[None, :] if w.ndim == 1 else w.T
            return torch.from_numpy(w), s

        torchaudio.load = _sf_load
        if self._inproc_model is None:
            self._inproc_model = F5TTS(device=self.device)
        for job in jobs:
            wav, sr, _ = self._inproc_model.infer(
                ref_file=job["ref_wav"],
                ref_text=job["ref_text"],
                gen_text=job["gen_text"],
                nfe_step=job["nfe_step"],
                speed=job["speed"],
                seed=job["seed"],
            )
            sf.write(job["out_wav"], wav, sr)

    def _run_batch_subprocess(self, jobs: List[Dict[str, Any]]) -> None:
        """Load F5-TTS once inside `self.f5_python` and render all uncached bars in one batch."""
        manifest_fd, manifest_path = tempfile.mkstemp(prefix="f5_batch_", suffix=".json")
        os.close(manifest_fd)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"device": self.device, "jobs": jobs}, f)

        worker_code = (
            "import json, sys, torch, torchaudio, soundfile as sf\n"
            "from f5_tts.api import F5TTS\n"
            "def _sf_load(uri, *a, **kw):\n"
            "    w, s = sf.read(str(uri), dtype='float32')\n"
            "    return torch.from_numpy(w[None, :] if w.ndim == 1 else w.T), s\n"
            "torchaudio.load = _sf_load\n"
            "cfg = json.load(open(sys.argv[1]))\n"
            "f5 = F5TTS(device=cfg['device'])\n"
            "for j in cfg['jobs']:\n"
            "    wav, sr, _ = f5.infer(ref_file=j['ref_wav'], ref_text=j['ref_text'], "
            "gen_text=j['gen_text'], nfe_step=j['nfe_step'], speed=j['speed'], seed=j['seed'])\n"
            "    sf.write(j['out_wav'], wav, sr)\n"
        )
        try:
            subprocess.run([self.f5_python, "-c", worker_code, manifest_path], check=True)
        finally:
            if os.path.exists(manifest_path):
                os.remove(manifest_path)

    def generate_bars(
        self,
        texts: Sequence[str],
        style: str = "dramatic_radio",
        ref_wav: Optional[str] = None,
        ref_text: Optional[str] = None,
        speed: Optional[float] = None,
        nfe_step: Optional[int] = None,
        seed_base: int = 42,
        strip_dsl: bool = True,
    ) -> List[np.ndarray]:
        """
        Generate a batch of expressive bars using F5-TTS (with automatic disk caching).
        If `strip_dsl=True`, strips inline `@step[:pitch]` markers automatically so you can
        pass the exact same beat-script list straight to both `F5Engine` and `VocalAligner`!
        """
        if strip_dsl:
            from ai_song_remixer.vocal_align import parse_beat_script
            clean_texts = [parse_beat_script(t)[0] for t in texts]
        else:
            clean_texts = list(texts)

        r_wav, r_txt, spd, nfe = self.resolve_preset(style, ref_wav, ref_text, speed, nfe_step)

        out_paths: List[str] = []
        pending_jobs: List[Dict[str, Any]] = []
        for idx, txt in enumerate(clean_texts):
            seed = seed_base + idx
            key = _cache_key(r_wav, r_txt, txt, spd, nfe, seed)
            out_p = os.path.join(self.cache_dir, f"f5_{style}_{key}.wav")
            out_paths.append(out_p)
            if not os.path.exists(out_p):
                pending_jobs.append(
                    {
                        "ref_wav": r_wav,
                        "ref_text": r_txt,
                        "gen_text": txt,
                        "speed": spd,
                        "nfe_step": nfe,
                        "seed": seed,
                        "out_wav": out_p,
                    }
                )

        if pending_jobs:
            if self.f5_python and os.path.abspath(self.f5_python) != os.path.abspath(sys.executable):
                self._run_batch_subprocess(pending_jobs)
            else:
                self._run_batch_inproc(pending_jobs)

        results: List[np.ndarray] = []
        for p in out_paths:
            wav, sr_in = sf.read(p, dtype="float32")
            results.append(_trim_and_resample(wav, sr_in, self.sr_out))
        return results
