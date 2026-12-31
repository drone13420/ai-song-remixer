"""
Whisper Vocal Intelligibility & Word-Verification QA (`vocal_qa.py`)
====================================================================
Runs `faster-whisper` (via `soundfile` + 16 kHz float32 numpy array, bypassing
PyAV `metadata_errors` crashes) on a rendered vocal stem or full mix to verify
that the audio actually contains the intended words:
  - Normalized Word Recall % and Word Error Rate (WER)
  - Missing / mismatched word diff
  - Optional per-cue `(start_sec, end_sec, expected_text)` timestamped verification
    to pinpoint clipped syllables, over-gated phrases, or buried lines in the mix.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly


_MODEL_CACHE: Dict[Tuple[str, str, str], WhisperModel] = {}


def _get_whisper_model(
    model_size: str = "base.en",
    device: str = "cpu",
    compute_type: str = "int8",
) -> WhisperModel:
    key = (model_size, device, compute_type)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _MODEL_CACHE[key]


def _normalize_words(text: str) -> List[str]:
    clean = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    return [w.strip("'") for w in clean.split() if w.strip("'")]


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def _load_audio_16k(audio_path: str) -> np.ndarray:
    wav, sr = sf.read(audio_path, dtype="float32")
    mono = wav.mean(axis=1) if wav.ndim > 1 else wav
    if sr != 16000:
        mono = resample_poly(mono, 16000, sr).astype(np.float32)
    return np.nan_to_num(mono.astype(np.float32))


def verify_vocal_transcript(
    audio_path: str,
    expected_text: Optional[str] = None,
    cues: Optional[Sequence[Tuple[float, float, str]]] = None,
    model_size: str = "base.en",
    min_word_recall: float = 0.80,
    cue_pad_sec: float = 0.45,
) -> Dict[str, Any]:
    """Verify rendered vocal audio against expected text and/or timestamped `(t0, t1, text)` cues."""
    audio_16k = _load_audio_16k(audio_path)
    model = _get_whisper_model(model_size=model_size)

    # Whole-track transcription (vad_filter=False so reverb tails never trigger false VAD drops)
    segs, _ = model.transcribe(
        audio_16k, beam_size=3, vad_filter=False, condition_on_previous_text=False
    )
    heard_full = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
    heard_words = _normalize_words(heard_full)

    if expected_text is None and cues:
        expected_text = " ".join(c[2] for c in cues)
    exp_words = _normalize_words(expected_text or "")

    cue_reports: List[Dict[str, Any]] = []
    if cues:
        sr16 = 16000
        for idx, (t0, t1, ctext) in enumerate(cues):
            i0 = max(0, int(round((t0 - cue_pad_sec) * sr16)))
            i1 = min(len(audio_16k), int(round((t1 + cue_pad_sec) * sr16)))
            seg_aud = audio_16k[i0:i1]
            csegs, _ = model.transcribe(
                seg_aud, beam_size=3, vad_filter=False, condition_on_previous_text=False
            )
            cheard = " ".join(s.text.strip() for s in csegs if s.text.strip()).strip()
            cexp_w = _normalize_words(ctext)
            cheard_w = _normalize_words(cheard)
            pool = list(cheard_w)
            cmiss = []
            cmatch = 0
            for w in cexp_w:
                if w in pool:
                    pool.remove(w)
                    cmatch += 1
                else:
                    cmiss.append(w)
            crecall = round(cmatch / max(len(cexp_w), 1), 3)
            cue_reports.append(
                {
                    "cue_index": idx,
                    "start_s": round(t0, 2),
                    "end_s": round(t1, 2),
                    "expected": ctext,
                    "heard": cheard,
                    "word_recall": crecall,
                    "missing_words": cmiss,
                    "passed": crecall >= min_word_recall,
                }
            )
        # When cues are given, aggregate heard text across cues for accurate overall recall/WER
        heard_words = _normalize_words(" ".join(c["heard"] for c in cue_reports))
        heard_full = " | ".join(c["heard"] for c in cue_reports)

    # Multiset word recall (robust to repeated refrains) + Levenshtein WER
    heard_pool = list(heard_words)
    missing_words: List[str] = []
    matched = 0
    for w in exp_words:
        if w in heard_pool:
            heard_pool.remove(w)
            matched += 1
        else:
            missing_words.append(w)

    recall = round(matched / max(len(exp_words), 1), 4)
    wer = round(_levenshtein(exp_words, heard_words) / max(len(exp_words), 1), 4)

    passed_cues = sum(1 for c in cue_reports if c["passed"])
    return {
        "audio_path": audio_path,
        "model_size": model_size,
        "passed": recall >= min_word_recall,
        "word_recall": recall,
        "wer": wer,
        "expected_word_count": len(exp_words),
        "heard_word_count": len(heard_words),
        "missing_words": missing_words,
        "heard_text": heard_full,
        "cues_passed": f"{passed_cues}/{len(cue_reports)}" if cue_reports else None,
        "cues": cue_reports,
    }


def format_qa_summary(report: Dict[str, Any]) -> str:
    """Render a compact, readable console summary of a Whisper vocal QA report."""
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"=== WHISPER VOCAL QA [{status}] ({report['model_size']}) ===",
        f"  Word Recall: {report['word_recall']*100:.1f}% | WER: {report['wer']*100:.1f}% | "
        f"Words: {report['heard_word_count']} heard / {report['expected_word_count']} expected",
    ]
    if report["missing_words"]:
        lines.append(f"  Missing: {', '.join(report['missing_words'][:20])}")
    if report["cues"]:
        lines.append(f"  Per-Cue Verification ({report['cues_passed']} passed):")
        for c in report["cues"]:
            mark = "OK  " if c["passed"] else "WARN"
            lines.append(
                f"    [{mark}] {c['start_s']:5.1f}s ({c['word_recall']*100:5.1f}%) "
                f"exp='{c['expected']}' | heard='{c['heard']}'"
            )
    return "\n".join(lines)
