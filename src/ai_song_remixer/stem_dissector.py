"""
Stem Separation & Per-Stem Mastering Dissector (`stem_dissector.py`)
====================================================================
Splits any full mix into isolated stems using open-source `Demucs`
(`htdemucs_6s` 6-stem: drums, bass, guitar, piano, vocals, other; or `htdemucs`
4-stem) and dissects every stem's mastering profile relative to the master:
  - Relative loudness (`rel_lufs_vs_mix`, `rel_rms_vs_mix`, `energy_share_pct`)
  - Per-stem crest factor & dynamics
  - Per-stem 8-band spectral energy distribution & tilt
  - Per-stem M/S stereo width & phase correlation (Low / Mid / High)
  - 1:1 Stem-by-Stem comparison against your own mix stems (`compare_stem_dissections`)

Uses `soundfile` I/O inside the Demucs worker to bypass CPU-only PyTorch 2.10+
`torchaudio.load` (`libnvrtc.so.13`) failures, and supports isolated-venv
execution via `AI_REMIXER_DEMUCS_PYTHON` (falling back to `AI_REMIXER_F5_PYTHON`
or `sys.executable`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

import soundfile as sf

from .reference_analyzer import analyze_master_profile


_DEMUCS_WORKER_CODE = r'''
import json, os, sys
import numpy as np
import soundfile as sf
import torch
from demucs.pretrained import get_model
from demucs.apply import apply_model

cfg = json.loads(sys.argv[1])
torch.set_num_threads(int(cfg.get("threads", 4)))

model = get_model(cfg["model_name"])
model.eval()

wav, sr = sf.read(cfg["audio_path"], dtype="float32")
if wav.ndim == 1:
    wav = np.stack([wav, wav], axis=1)
elif wav.shape[1] > 2:
    wav = wav[:, :2]

mix = torch.from_numpy(wav.T).unsqueeze(0)
with torch.no_grad():
    sources = apply_model(
        model,
        mix,
        shifts=int(cfg.get("shifts", 1)),
        split=True,
        overlap=float(cfg.get("overlap", 0.25)),
        progress=False,
    )[0]

out_dir = cfg["out_dir"]
os.makedirs(out_dir, exist_ok=True)
result = {}
for stem_name, tensor in zip(model.sources, sources):
    out_path = os.path.join(out_dir, f"{stem_name}.wav")
    sf.write(out_path, tensor.numpy().T, sr)
    result[stem_name] = out_path

print("STEM_RESULT_JSON:" + json.dumps(result))
'''


def _resolve_demucs_python(python_bin: Optional[str] = None) -> str:
    if python_bin:
        return python_bin
    for env_key in ("AI_REMIXER_DEMUCS_PYTHON", "AI_REMIXER_F5_PYTHON"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return sys.executable


def separate_stems_demucs(
    audio_path: str,
    out_dir: str,
    model_name: str = "htdemucs_6s",
    shifts: int = 1,
    overlap: float = 0.25,
    threads: int = 4,
    python_bin: Optional[str] = None,
) -> Dict[str, str]:
    """Separate `audio_path` into stems using Demucs (`htdemucs_6s` or `htdemucs`)."""
    py = _resolve_demucs_python(python_bin)
    payload = json.dumps(
        {
            "audio_path": os.path.abspath(audio_path),
            "out_dir": os.path.abspath(out_dir),
            "model_name": model_name,
            "shifts": shifts,
            "overlap": overlap,
            "threads": threads,
        }
    )
    proc = subprocess.run(
        [py, "-c", _DEMUCS_WORKER_CODE, payload],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Demucs stem separation failed (exit {proc.returncode}):\n"
            f"{proc.stderr[-1500:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("STEM_RESULT_JSON:"):
            return json.loads(line[len("STEM_RESULT_JSON:") :])
    raise RuntimeError("Demucs worker completed without returning STEM_RESULT_JSON.")


def dissect_stems(
    mix_path: str,
    stem_paths: Dict[str, str],
) -> Dict[str, Any]:
    """Analyze a full mix and each of its stems to extract relative balance, EQ, and width."""
    mix, sr = sf.read(mix_path, dtype="float32")
    mix_prof = analyze_master_profile(mix, sr)
    mix_rms = mix_prof["loudness"]["rms_db"]
    mix_lufs = mix_prof["loudness"]["lufs_int"]

    stems: Dict[str, Dict[str, Any]] = {}
    for sname, spath in stem_paths.items():
        if not os.path.exists(spath):
            continue
        aud, ssr = sf.read(spath, dtype="float32")
        prof = analyze_master_profile(aud, ssr)
        slufs = prof["loudness"]["lufs_int"]
        srms = prof["loudness"]["rms_db"]
        prof["rel_lufs_vs_mix"] = round(slufs - mix_lufs, 2)
        prof["rel_rms_vs_mix"] = round(srms - mix_rms, 2)
        prof["energy_share_pct"] = round(
            100.0 * (10.0 ** ((srms - mix_rms) / 10.0)), 1
        )
        stems[sname] = prof

    return {"mix": mix_prof, "stems": stems}


def dissect_reference_track_stems(
    audio_path: str,
    model_name: str = "htdemucs_6s",
    shifts: int = 1,
    overlap: float = 0.25,
    threads: int = 4,
    python_bin: Optional[str] = None,
    cleanup_temp: bool = True,
) -> Dict[str, Any]:
    """Split a reference track into stems, dissect every stem, and optionally delete temp WAVs."""
    tmp_dir = tempfile.mkdtemp(prefix="ai_remixer_stems_")
    try:
        stem_paths = separate_stems_demucs(
            audio_path=audio_path,
            out_dir=tmp_dir,
            model_name=model_name,
            shifts=shifts,
            overlap=overlap,
            threads=threads,
            python_bin=python_bin,
        )
        report = dissect_stems(audio_path, stem_paths)
        report["model_name"] = model_name
        if not cleanup_temp:
            report["stem_paths"] = stem_paths
        return report
    finally:
        if cleanup_temp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def compare_stem_dissections(
    ref_report: Dict[str, Any],
    cand_report: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Compare candidate mix stems against reference separated stems (candidate - reference)."""
    deltas: Dict[str, Dict[str, Any]] = {}
    ref_stems = ref_report.get("stems", {})
    cand_stems = cand_report.get("stems", {})
    for sname, cprof in cand_stems.items():
        if sname not in ref_stems:
            continue
        rprof = ref_stems[sname]
        deltas[sname] = {
            "delta_rel_lufs_db": round(
                cprof["rel_lufs_vs_mix"] - rprof["rel_lufs_vs_mix"], 2
            ),
            "delta_rel_rms_db": round(
                cprof["rel_rms_vs_mix"] - rprof["rel_rms_vs_mix"], 2
            ),
            "delta_crest_db": round(
                cprof["loudness"]["crest_db"] - rprof["loudness"]["crest_db"], 2
            ),
            "delta_mid_width_db": round(
                cprof["stereo"]["mid_150_2k"]["side_vs_mid_db"]
                - rprof["stereo"]["mid_150_2k"]["side_vs_mid_db"],
                2,
            ),
            "delta_high_width_db": round(
                cprof["stereo"]["high_gt2k"]["side_vs_mid_db"]
                - rprof["stereo"]["high_gt2k"]["side_vs_mid_db"],
                2,
            ),
        }
    return deltas


_DEEPFILTER_WORKER_CODE = r'''
import json, sys, types
from dataclasses import dataclass
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

@dataclass
class AudioMetaData:
    sample_rate: int = 48000
    num_frames: int = 0
    num_channels: int = 1
    bits_per_sample: int = 16
    encoding: str = "PCM_S"

if "torchaudio.backend.common" not in sys.modules:
    sys.modules["torchaudio.backend"] = types.ModuleType("torchaudio.backend")
    mod_c = types.ModuleType("torchaudio.backend.common")
    mod_c.AudioMetaData = AudioMetaData
    sys.modules["torchaudio.backend.common"] = mod_c

from df.enhance import enhance, init_df

cfg = json.loads(sys.argv[1])
torch.set_num_threads(int(cfg.get("threads", 4)))
model, df_state, _ = init_df()
sr_df = df_state.sr()

wav, sr = sf.read(cfg["in_path"], dtype="float32")
mono = wav.mean(axis=1) if wav.ndim > 1 else wav
mono_48 = resample_poly(mono, sr_df, sr).astype(np.float32) if sr != sr_df else mono

chunk_n = sr_df * int(cfg.get("chunk_sec", 30))
atten_lim = float(cfg.get("atten_lim_db", 45.0))
chunks = []
for i in range(0, len(mono_48), chunk_n):
    ch = torch.from_numpy(mono_48[i : i + chunk_n]).unsqueeze(0)
    enh = enhance(model, df_state, ch, atten_lim_db=atten_lim).squeeze(0).numpy()
    chunks.append(enh)

enh_48 = np.concatenate(chunks)
enh_out = resample_poly(enh_48, sr, sr_df).astype(np.float32)[: len(mono)] if sr != sr_df else enh_48[: len(mono)]
sf.write(cfg["out_path"], enh_out, sr, subtype="PCM_16")
print("DF_RESULT_JSON:" + json.dumps({"out_path": cfg["out_path"], "sr": sr, "samples": int(len(enh_out))}))
'''


def denoise_speech_deepfilternet(
    in_path: str,
    out_path: str,
    atten_lim_db: float = 45.0,
    chunk_sec: int = 30,
    threads: int = 4,
    python_bin: Optional[str] = None,
) -> Dict[str, Any]:
    """Denoise archival/Demucs-isolated speech using DeepFilterNet3 (strips film hiss, hum, & room noise)."""
    py = _resolve_demucs_python(python_bin)
    payload = json.dumps(
        {
            "in_path": os.path.abspath(in_path),
            "out_path": os.path.abspath(out_path),
            "atten_lim_db": atten_lim_db,
            "chunk_sec": chunk_sec,
            "threads": threads,
        }
    )
    proc = subprocess.run(
        [py, "-c", _DEEPFILTER_WORKER_CODE, payload],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"DeepFilterNet3 denoising failed (exit {proc.returncode}):\n"
            f"{proc.stderr[-1500:]}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("DF_RESULT_JSON:"):
            return json.loads(line[len("DF_RESULT_JSON:") :])
    raise RuntimeError("DeepFilterNet3 worker completed without returning DF_RESULT_JSON.")

