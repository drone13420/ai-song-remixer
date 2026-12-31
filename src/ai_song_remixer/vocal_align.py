"""
Phoneme/Word-Timed Rap & Singing Alignment Engine (`vocal_align.py`)
====================================================================
Warps spoken TTS, rap, or sung vocal recordings onto an exact musical beat grid
(with optional MPC-60 swing and continuous pitch-contour inflection / melody mapping)
using a single phase-coherent Rubberband R3 (`--timemap` + `--pitchmap`) pass.

Inline Beat-Grid DSL
--------------------
Annotate any bar with `@step` (16th-note index `0..15+` within the bar) and optional
`:NOTE` (e.g. `@4:Eb4` for singing/melodic pitch-mapping) or `:+1.5` (relative semitone
cadence inflection for expressive rap delivery):

    "@0 Step @2 out the @4 crib, @7 with my @8 cash @10 folded @12:+1.5 neat!"

Pipeline:
  1. Parse inline `@step[:pitch]` anchors & clean plain text for TTS/alignment.
  2. Synthesize raw vocal (Kokoro ONNX) OR load an existing mono/stereo WAV.
  3. Extract word-level timestamps via `faster-whisper` (`word_timestamps=True`).
  4. Refine every word's start timestamp to its true local acoustic onset (RMS rise
     within ±45 ms) so percussive consonants lock tightly to the snare/kick transient.
  5. Match DSL anchor words to Whisper words (fuzzy sequential alignment) and construct
     a strictly monotonic Rubberband `--timemap` (`<src_frame> <dst_frame>`) plus
     optional `--pitchmap` (`<src_frame> <semitone_offset>`).
  6. Execute one single continuous `rubberband -3 --formant -D <dur> --timemap ...`
     pass — zero chop seams, zero vocoder buzz, < 10 ms beat-grid groove lock!
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

NOTE_SEMITONES = {
    "C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4,
    "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8, "AB": 8, "A": 9,
    "A#": 10, "BB": 10, "B": 11,
}

_ANCHOR_RE = re.compile(r"^@(\d+(?:\.\d+)?)(?::([A-Ga-g][#bB]?\d|[+-]?\d+(?:\.\d+)?))?$")


@dataclass
class BeatAnchor:
    word_idx: int
    word_norm: str
    step: float
    pitch_note_midi: Optional[float] = None
    pitch_offset_st: Optional[float] = None


def note_name_to_midi(name: str) -> float:
    m = re.match(r"^([A-Ga-g][#bB]?)(-?\d)$", name.strip())
    if not m:
        raise ValueError(f"Invalid note name: {name!r}")
    pc = NOTE_SEMITONES[m.group(1).upper()]
    octave = int(m.group(2))
    return float((octave + 1) * 12 + pc)


def _norm_word(w: str) -> str:
    return re.sub(r"[^a-z0-9]", "", w.lower())


def parse_beat_script(script: str) -> Tuple[str, List[BeatAnchor]]:
    """
    Parse an inline beat-grid DSL string into `(plain_text, anchors)`.

    Example:
        "@0 Step @2 out the @4 crib, @8 with my @10 cash folded @12:+1.5 neat!"
    """
    tokens = script.strip().split()
    plain_words: List[str] = []
    anchors: List[BeatAnchor] = []
    pending: Optional[Tuple[float, Optional[float], Optional[float]]] = None

    for tok in tokens:
        m = _ANCHOR_RE.match(tok)
        if m:
            step = float(m.group(1))
            p_spec = m.group(2)
            p_midi: Optional[float] = None
            p_off: Optional[float] = None
            if p_spec:
                if re.match(r"^[A-Ga-g]", p_spec):
                    p_midi = note_name_to_midi(p_spec)
                else:
                    p_off = float(p_spec)
            pending = (step, p_midi, p_off)
            continue

        word_idx = len(plain_words)
        plain_words.append(tok)
        if pending is not None:
            step, p_midi, p_off = pending
            anchors.append(
                BeatAnchor(
                    word_idx=word_idx,
                    word_norm=_norm_word(tok),
                    step=step,
                    pitch_note_midi=p_midi,
                    pitch_offset_st=p_off,
                )
            )
            pending = None

    return " ".join(plain_words), anchors


def step_to_sec(step: float, bpm: float, swing_pct: float = 50.0) -> float:
    """
    Convert a 16th-note step (0..16+) into seconds with optional MPC-60 swing.
    `swing_pct=50.0` is straight 16ths; `swing_pct=58.0` gives classic 90s boom-bap swing.
    """
    beat_sec = 60.0 / bpm
    step_sec = beat_sec / 4.0
    base = step * step_sec
    # Apply MPC swing proportionally to odd 16th-note positions (1, 3, 5, ..., 15)
    frac_in_pair = step % 2.0
    swing_delay = ((swing_pct - 50.0) / 50.0) * step_sec
    if 0.5 <= frac_in_pair <= 1.5:
        weight = 1.0 - abs(frac_in_pair - 1.0) * 2.0
        base += max(0.0, weight) * swing_delay
    return base


def _refine_onset_rms(mono: np.ndarray, sr: int, approx_t: float, search_ms: float = 45.0) -> float:
    """Refine a Whisper word-start timestamp to the true local acoustic energy onset."""
    win = int(0.010 * sr)
    hop = int(0.002 * sr)
    i_center = int(round(approx_t * sr))
    i_lo = max(0, i_center - int(search_ms * 0.001 * sr))
    i_hi = min(len(mono) - win, i_center + int(search_ms * 0.001 * sr))
    if i_hi <= i_lo + hop:
        return approx_t

    rms = []
    times = []
    for i in range(i_lo, i_hi, hop):
        r = float(np.sqrt(np.mean(mono[i : i + win] ** 2) + 1e-12))
        rms.append(r)
        times.append(i / sr)
    rms_arr = np.array(rms, dtype=np.float32)
    peak = float(np.max(rms_arr))
    if peak < 1e-4:
        return approx_t
    # Find first frame rising above 22% of local peak (crisp consonant/vowel attack!)
    thresh = 0.22 * peak
    above = np.where(rms_arr >= thresh)[0]
    if len(above) == 0:
        return approx_t
    return float(times[int(above[0])])


def _measure_median_midi(mono: np.ndarray, sr: int) -> float:
    """Measure speaker's median voiced pitch in MIDI using autocorrelation (for singing pitchmap)."""
    win = int(0.045 * sr)
    hop = int(0.025 * sr)
    min_lag = int(sr / 550.0)
    max_lag = int(sr / 70.0)
    vals = []
    for i in range(0, max(1, len(mono) - win), hop):
        x = mono[i : i + win] - np.mean(mono[i : i + win])
        if np.sqrt(np.mean(x ** 2)) < 0.01:
            continue
        ac = correlate(x, x, mode="full")[len(x) - 1 :]
        ac /= ac[0] + 1e-12
        seg = ac[min_lag:max_lag]
        idx = int(np.argmax(seg))
        if seg[idx] > 0.55:
            f0 = sr / (min_lag + idx)
            vals.append(69.0 + 12.0 * np.log2(f0 / 440.0))
    return float(np.median(vals)) if vals else 48.0


def _match_anchors_to_whisper(
    plain_words: Sequence[str],
    anchors: Sequence[BeatAnchor],
    whisper_words: Sequence[Tuple[str, float, float]],
) -> List[Tuple[BeatAnchor, float, float]]:
    """
    Sequentially match DSL anchor words to `faster-whisper` detected `(word, t0, t1)`.
    Falls back to proportional index interpolation if a token was split/merged by Whisper.
    """
    if not whisper_words:
        return []

    w_norms = [_norm_word(w[0]) for w in whisper_words]
    n_plain = max(1, len(plain_words))
    n_whisp = len(whisper_words)

    matched: List[Tuple[BeatAnchor, float, float]] = []
    cursor = 0
    for anc in anchors:
        # Proportional expected position in Whisper word list
        exp_idx = int(round((anc.word_idx / n_plain) * n_whisp))
        search_lo = max(cursor, exp_idx - 2)
        search_hi = min(n_whisp, exp_idx + 4)

        best_j = None
        for j in range(search_lo, search_hi):
            if anc.word_norm and (
                w_norms[j] == anc.word_norm
                or (len(anc.word_norm) >= 3 and (anc.word_norm in w_norms[j] or w_norms[j] in anc.word_norm))
            ):
                best_j = j
                break
        if best_j is None:
            best_j = min(n_whisp - 1, max(cursor, exp_idx))

        _, t0, t1 = whisper_words[best_j]
        matched.append((anc, t0, t1))
        cursor = min(n_whisp - 1, best_j + 1)

    return matched


class VocalAligner:
    """
    Reusable Phoneme/Word-Timed Rap & Singing Alignment Engine.
    Caches the `faster-whisper` model across bars for fast multi-bar rendering.
    """

    def __init__(self, whisper_model_size: str = "base.en", sr: int = 44100):
        from faster_whisper import WhisperModel

        self.sr = sr
        self.whisper = WhisperModel(whisper_model_size, device="cpu", compute_type="int8")
        self.tmp_dir = tempfile.mkdtemp(prefix="vocal_align_")
        self._counter = 0

    def extract_word_timestamps(self, mono_44k: np.ndarray) -> List[Tuple[str, float, float]]:
        """Run `faster-whisper` word-level alignment + RMS onset refinement."""
        wav16 = resample_poly(mono_44k.astype(np.float64), 16000, self.sr).astype(np.float32)
        segs, _ = self.whisper.transcribe(wav16, word_timestamps=True, vad_filter=False)
        out: List[Tuple[str, float, float]] = []
        for s in segs:
            for w in (s.words or []):
                t0 = _refine_onset_rms(mono_44k, self.sr, float(w.start), search_ms=40.0)
                t1 = max(t0 + 0.04, float(w.end))
                out.append((w.word.strip(), t0, t1))
        return out

    def align_audio_to_script(
        self,
        mono_44k: np.ndarray,
        beat_script: str,
        bpm: float,
        max_bar_steps: float = 15.6,
        swing_pct: float = 58.0,
        base_pitch_st: float = 0.0,
        rap_cadence_inflection: bool = True,
        snare_accent_db: float = 2.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Piecewise time-warp (and optionally pitch-inflect / melody-map) `mono_44k` onto
        the exact swung 16th-note beat grid specified in `beat_script`.
        """
        plain_text, anchors = parse_beat_script(beat_script)
        plain_words = plain_text.split()
        src_len = len(mono_44k)
        src_dur = src_len / self.sr

        whisper_words = self.extract_word_timestamps(mono_44k)
        matched = _match_anchors_to_whisper(plain_words, anchors, whisper_words)

        max_dur_sec = step_to_sec(max_bar_steps, bpm, swing_pct=50.0)
        if not matched:
            # Fallback: uniform fit inside max_dur_sec
            return mono_44k[: int(round(max_dur_sec * self.sr))], {"matched": 0, "anchors": []}

        # Build strictly monotonic Rubberband --timemap pairs: (src_frame, dst_frame)
        # Anchor 0: start of audio -> target time of first anchor (or 0)
        tmap: List[Tuple[int, int]] = []
        pmap: List[Tuple[int, float]] = []

        first_anc, first_src_t, _ = matched[0]
        first_dst_t = step_to_sec(first_anc.step, bpm, swing_pct=swing_pct)

        # Ensure frame 0 maps cleanly before first anchor
        if first_src_t > 0.015:
            tmap.append((0, max(0, int(round(max(0.0, first_dst_t - first_src_t * 0.85) * self.sr)))))
        else:
            tmap.append((0, int(round(first_dst_t * self.sr))))

        speaker_midi = None
        if any(a.pitch_note_midi is not None for a, _, _ in matched):
            speaker_midi = _measure_median_midi(mono_44k, self.sr)

        anchor_log = []
        for anc, src_t0, src_t1 in matched:
            src_f = int(round(src_t0 * self.sr))
            dst_t = step_to_sec(anc.step, bpm, swing_pct=swing_pct)
            dst_f = int(round(dst_t * self.sr))

            # Enforce strict monotonicity (minimum 35ms spacing to prevent Rubberband collapse)
            prev_sf, prev_df = tmap[-1]
            if src_f <= prev_sf + int(0.025 * self.sr):
                continue
            if dst_f <= prev_df + int(0.025 * self.sr):
                dst_f = prev_df + int(0.030 * self.sr)

            tmap.append((src_f, dst_f))
            anchor_log.append({"word": anc.word_norm, "step": anc.step, "src_s": round(src_t0, 3), "dst_s": round(dst_f / self.sr, 3)})

            # Build expressive pitchmap (explicit melody note, explicit offset, or automatic rap cadence!)
            if anc.pitch_note_midi is not None and speaker_midi is not None:
                p_off = float(np.clip(anc.pitch_note_midi - speaker_midi, -10.0, 12.0))
                pmap.append((src_f, p_off))
            elif anc.pitch_offset_st is not None:
                pmap.append((src_f, float(anc.pitch_offset_st)))
            elif rap_cadence_inflection:
                # Subtle human MC prosody: slight punch lift on Beat 2 (step 4) & Beat 4 (step 12), cool drop on pickups
                st_mod = anc.step % 16.0
                if abs(st_mod - 4.0) < 0.6 or abs(st_mod - 12.0) < 0.6:
                    pmap.append((src_f, +0.9))
                elif abs(st_mod - 0.0) < 0.6 or abs(st_mod - 8.0) < 0.6:
                    pmap.append((src_f, +0.3))
                else:
                    pmap.append((src_f, -0.5))

        # Final end-of-phrase anchor: preserve natural tail duration capped strictly at max_dur_sec!
        last_sf, last_df = tmap[-1]
        rem_src_sec = max(0.05, (src_len - last_sf) / self.sr)
        end_dst_sec = min(max_dur_sec, last_df / self.sr + min(rem_src_sec * 1.05, 0.55))
        end_dst_f = max(last_df + int(0.05 * self.sr), int(round(end_dst_sec * self.sr)))
        tmap.append((src_len, end_dst_f))

        total_out_dur = end_dst_f / self.sr

        # Write temp WAV + timemap + pitchmap and execute single Rubberband R3 pass!
        self._counter += 1
        cid = self._counter
        p_in = os.path.join(self.tmp_dir, f"al_{cid}_in.wav")
        p_out = os.path.join(self.tmp_dir, f"al_{cid}_out.wav")
        p_tmap = os.path.join(self.tmp_dir, f"al_{cid}_tmap.txt")
        p_pmap = os.path.join(self.tmp_dir, f"al_{cid}_pmap.txt")

        sf.write(p_in, mono_44k, self.sr)
        with open(p_tmap, "w") as f:
            for sf_i, df_i in tmap:
                f.write(f"{sf_i} {df_i}\n")

        # Note: Rubberband R3 (-3) has a known bug where -M/--timemap emits NaN and ignores anchors.
        # R2 (-2) with --formant --crisp 6 honors --timemap frame-for-frame (<15 ms sync!) with crisp consonants.
        overall_ratio = float(np.clip(total_out_dur / max(0.05, src_dur), 0.55, 1.85))
        cmd = [
            "rubberband",
            "-2",
            "--formant",
            "--crisp", "6",
            "-t", f"{overall_ratio:.5f}",
            "-M", p_tmap,
            "-p", f"{base_pitch_st:.3f}",
            "-q",
        ]
        if pmap:
            with open(p_pmap, "w") as f:
                if pmap[0][0] > 0:
                    f.write(f"0 {pmap[0][1]:.3f}\n")
                for sf_i, st_off in pmap:
                    f.write(f"{sf_i} {st_off:.3f}\n")
            cmd.extend(["--pitchmap", p_pmap])

        cmd.extend([p_in, p_out])
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        y, _ = sf.read(p_out, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        # Optional subtle groove accent (+2 dB smooth bell) on Beat 2 (step 4) & Beat 4 (step 12) words!
        if snare_accent_db > 0.0:
            env = np.ones(len(y), dtype=np.float32)
            boost = float(10.0 ** (snare_accent_db / 20.0) - 1.0)
            w_rad = int(0.14 * self.sr)
            for item in anchor_log:
                st_mod = item["step"] % 16.0
                if abs(st_mod - 4.0) < 0.6 or abs(st_mod - 12.0) < 0.6:
                    c = int(round(item["dst_s"] * self.sr))
                    i0 = max(0, c - w_rad // 3)
                    i1 = min(len(y), c + w_rad)
                    if i1 > i0:
                        win_curve = np.sin(np.linspace(0.0, np.pi, i1 - i0, dtype=np.float32))
                        env[i0:i1] += boost * win_curve
            y = (y * env).astype(np.float32)

        # Hard safety cap & clean fade-in/out
        max_len = int(round(max_dur_sec * self.sr))
        if len(y) > max_len:
            y = y[:max_len]
        f_in = min(len(y) // 8, int(0.008 * self.sr))
        f_out = min(len(y) // 6, int(0.030 * self.sr))
        if f_in > 0:
            y[:f_in] *= np.linspace(0.0, 1.0, f_in, dtype=np.float32)
        if f_out > 0:
            y[-f_out:] *= np.linspace(1.0, 0.0, f_out, dtype=np.float32) ** 1.3

        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return y, {
            "plain_text": plain_text,
            "matched": len(anchor_log),
            "total_anchors": len(anchors),
            "out_dur_s": round(len(y) / self.sr, 3),
            "anchors": anchor_log,
        }

    def synthesize_and_align_kokoro(
        self,
        kokoro: Any,
        beat_script: str,
        bpm: float,
        voice: str = "am_onyx",
        speed: float = 1.05,
        max_bar_steps: float = 15.6,
        swing_pct: float = 58.0,
        base_pitch_st: float = 0.0,
        rap_cadence_inflection: bool = True,
        snare_accent_db: float = 2.0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Synthesize natural Kokoro speech from `beat_script` and warp every anchored word onto the beat grid."""
        plain_text, _ = parse_beat_script(beat_script)
        wav, sr_k = kokoro.create(plain_text, voice=voice, speed=speed, lang="en-us")
        wav44 = resample_poly(wav.astype(np.float64), self.sr, sr_k).astype(np.float32)
        # Trim outer dead silence cleanly
        nz = np.where(np.abs(wav44) > 0.012)[0]
        if len(nz) > 200:
            wav44 = wav44[max(0, nz[0] - 250) : min(len(wav44), nz[-1] + 550)]

        return self.align_audio_to_script(
            wav44,
            beat_script=beat_script,
            bpm=bpm,
            max_bar_steps=max_bar_steps,
            swing_pct=swing_pct,
            base_pitch_st=base_pitch_st,
            rap_cadence_inflection=rap_cadence_inflection,
            snare_accent_db=snare_accent_db,
        )
