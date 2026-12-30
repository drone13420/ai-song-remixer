"""
ai_song_remixer.vital_engine — Headless Real Vital (Vitalium VST3) Synthesizer Driver
=====================================================================================
Drives the real open-source Vital spectral-warping wavetable synthesizer (`vitalium.vst3`)
headlessly in Python via Spotify `Pedalboard`, with 4 handcrafted custom Vital patches:

  1. `vital_hyper_supersaw` — 9-voice + octave 7-voice unison supersaw + Chorus + OTT Comp + Reverb
  2. `vital_bounce_bass`    — Sub + 3-voice warped wavetable bass + Filter 1 + Distortion + snappy env
  3. `vital_future_lead`    — 7-voice + octave lead + Portamento glide + Distortion + Delay + Reverb
  4. `vital_crystal_pluck`  — Snappy short-decay stereo unison pluck + Chorus + Delay + lush Reverb
"""

from __future__ import annotations

import os
from typing import Dict, Iterable, Tuple

import mido
import numpy as np
import pedalboard as pb

DEFAULT_VITAL_PATH = os.path.expanduser("~/.vst3/vitalium.vst3")

# Patch definitions using verified `vitalium.vst3` raw parameter values ([0.0, 1.0])
VITAL_PATCHES: Dict[str, Dict[str, float]] = {
    "vital_hyper_supersaw": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.72,
        "oscillator_1_unison_voices": 0.53,   # ~9 voices
        "oscillator_1_unison_detune": 0.42,
        "oscillator_1_stereo_spread": 1.0,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.48,
        "oscillator_2_transpose": 0.625,      # +12 semitones (range -48..+48 -> 0.5 + 12/96)
        "oscillator_2_unison_voices": 0.40,   # ~7 voices
        "oscillator_2_unison_detune": 0.48,
        "oscillator_2_stereo_spread": 1.0,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.78,
        "filter_1_resonance": 0.18,
        "envelope_1_attack": 0.08,
        "envelope_1_decay": 0.55,
        "envelope_1_sustain": 0.85,
        "envelope_1_release": 0.30,
        "chorus_switch": 1.0,
        "chorus_mix": 0.35,
        "compressor_switch": 1.0,
        "compressor_mix": 0.55,
        "reverb_switch": 1.0,
        "reverb_mix": 0.22,
        "reverb_decay_time": 0.45,
        "reverb_size": 0.55,
    },
    "vital_bounce_bass": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.85,
        "oscillator_1_transpose": 0.50,       # 0 st
        "oscillator_1_unison_voices": 0.0,    # tight mono center
        "oscillator_1_phase_randomization": 0.0,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.65,
        "oscillator_2_transpose": 0.625,      # +12 st octave grit
        "oscillator_2_unison_voices": 0.15,   # 3 voices
        "oscillator_2_unison_detune": 0.26,
        "oscillator_2_distortion_amount": 0.68,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.54,
        "filter_1_resonance": 0.42,
        "filter_1_drive": 0.30,
        "envelope_1_attack": 0.01,
        "envelope_1_decay": 0.34,
        "envelope_1_sustain": 0.28,
        "envelope_1_release": 0.14,
        "distortion_switch": 1.0,
        "distortion_drive": 0.64,
        "distortion_mix": 0.45,
        "compressor_switch": 1.0,
        "compressor_mix": 0.50,
    },
    "vital_future_lead": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.78,
        "oscillator_1_unison_voices": 0.42,   # ~7 voices
        "oscillator_1_unison_detune": 0.38,
        "oscillator_1_stereo_spread": 0.85,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.42,
        "oscillator_2_transpose": 0.625,      # +12 st bright top layer
        "oscillator_2_unison_voices": 0.28,
        "oscillator_2_unison_detune": 0.45,
        "portamento_force": 1.0,
        "portamento_time": 0.22,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.82,
        "filter_1_resonance": 0.28,
        "envelope_1_attack": 0.02,
        "envelope_1_decay": 0.42,
        "envelope_1_sustain": 0.65,
        "envelope_1_release": 0.24,
        "distortion_switch": 1.0,
        "distortion_drive": 0.60,
        "distortion_mix": 0.35,
        "delay_switch": 1.0,
        "delay_mix": 0.20,
        "delay_feedback": 0.62,
        "reverb_switch": 1.0,
        "reverb_mix": 0.24,
        "reverb_decay_time": 0.42,
    },
    "vital_crystal_pluck": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.78,
        "oscillator_1_unison_voices": 0.28,   # ~5 voices
        "oscillator_1_unison_detune": 0.30,
        "oscillator_1_stereo_spread": 0.90,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.45,
        "oscillator_2_transpose": 0.625,      # +12 st crystal sparkle
        "oscillator_2_unison_voices": 0.15,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.70,
        "filter_1_resonance": 0.22,
        "envelope_1_attack": 0.005,
        "envelope_1_decay": 0.28,
        "envelope_1_sustain": 0.0,            # Pure percussive pluck!
        "envelope_1_release": 0.22,
        "chorus_switch": 1.0,
        "chorus_mix": 0.32,
        "delay_switch": 1.0,
        "delay_mix": 0.24,
        "delay_feedback": 0.64,
        "reverb_switch": 1.0,
        "reverb_mix": 0.30,
        "reverb_decay_time": 0.50,
    },
    # --- PC Music / Hyperpop / Bubblegum Bass Patches ---
    "vital_bubblegum_donk": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.90,
        "oscillator_1_transpose": 0.50,       # 0 st sub/donk core
        "oscillator_1_unison_voices": 0.0,
        "oscillator_1_phase_randomization": 0.0,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.72,
        "oscillator_2_transpose": 0.625,      # +12 st hollow latex snap
        "oscillator_2_unison_voices": 0.15,
        "oscillator_2_unison_detune": 0.20,
        "oscillator_2_distortion_amount": 0.78,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.58,
        "filter_1_resonance": 0.58,           # High rubbery resonance!
        "filter_1_drive": 0.42,
        "envelope_1_attack": 0.005,
        "envelope_1_decay": 0.26,
        "envelope_1_sustain": 0.10,           # Snappy rubbery donk bounce!
        "envelope_1_release": 0.12,
        "distortion_switch": 1.0,
        "distortion_drive": 0.68,
        "distortion_mix": 0.55,
        "compressor_switch": 1.0,             # OTT punch!
        "compressor_mix": 0.72,
    },
    "vital_pc_supersaw": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.76,
        "oscillator_1_unison_voices": 0.65,   # ~11 voices
        "oscillator_1_unison_detune": 0.50,
        "oscillator_1_stereo_spread": 1.0,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.60,
        "oscillator_2_transpose": 0.625,      # +12 st blindingly bright plastic top!
        "oscillator_2_unison_voices": 0.53,   # ~9 voices
        "oscillator_2_unison_detune": 0.56,
        "oscillator_2_stereo_spread": 1.0,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.88,
        "filter_1_resonance": 0.20,
        "envelope_1_attack": 0.02,
        "envelope_1_decay": 0.50,
        "envelope_1_sustain": 0.90,
        "envelope_1_release": 0.22,
        "chorus_switch": 1.0,
        "chorus_mix": 0.45,
        "compressor_switch": 1.0,             # Heavy OTT "wall of plastic" sheen!
        "compressor_mix": 0.80,
        "reverb_switch": 1.0,
        "reverb_mix": 0.24,
        "reverb_decay_time": 0.40,
    },
    "vital_rave_screech": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.85,
        "oscillator_1_unison_voices": 0.48,
        "oscillator_1_unison_detune": 0.46,
        "oscillator_1_distortion_amount": 0.82,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.52,
        "oscillator_2_transpose": 0.625,      # +12 st rave bite
        "oscillator_2_unison_voices": 0.32,
        "portamento_force": 1.0,
        "portamento_time": 0.28,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.86,
        "filter_1_resonance": 0.62,           # Screeching hyperpop resonance!
        "filter_1_drive": 0.55,
        "envelope_1_attack": 0.01,
        "envelope_1_decay": 0.38,
        "envelope_1_sustain": 0.72,
        "envelope_1_release": 0.18,
        "distortion_switch": 1.0,
        "distortion_drive": 0.74,
        "distortion_mix": 0.55,
        "delay_switch": 1.0,
        "delay_mix": 0.24,
        "delay_feedback": 0.65,
        "reverb_switch": 1.0,
        "reverb_mix": 0.22,
    },
    "vital_sparkle_bells": {
        "oscillator_1_switch": 1.0,
        "oscillator_1_level": 0.78,
        "oscillator_1_unison_voices": 0.28,
        "oscillator_1_unison_detune": 0.24,
        "oscillator_1_stereo_spread": 0.95,
        "oscillator_2_switch": 1.0,
        "oscillator_2_level": 0.55,
        "oscillator_2_transpose": 0.75,       # +24 st (+2 octaves!) toy-box crystal shimmer!
        "oscillator_2_unison_voices": 0.20,
        "filter_1_switch": 1.0,
        "filter_1_cutoff": 0.85,
        "filter_1_resonance": 0.28,
        "envelope_1_attack": 0.004,
        "envelope_1_decay": 0.24,
        "envelope_1_sustain": 0.0,
        "envelope_1_release": 0.25,
        "chorus_switch": 1.0,
        "chorus_mix": 0.40,
        "delay_switch": 1.0,
        "delay_mix": 0.28,
        "delay_feedback": 0.66,
        "reverb_switch": 1.0,
        "reverb_mix": 0.34,
        "reverb_decay_time": 0.52,
    },
}


def render_vital_track(
    patch_name: str,
    notes: Iterable[Tuple[float, float, int, int]],
    total_dur: float,
    bpm: float = 128.0,
    sr: int = 44100,
    vst3_path: str = DEFAULT_VITAL_PATH,
    extra_params: Dict[str, float] | None = None,
) -> np.ndarray:
    """
    Render a list of `(start_sec, dur_sec, midi_note, velocity)` events through a fresh
    `vitalium.vst3` instance configured with `patch_name`. Returns (N, 2) float32 stereo audio.
    """
    if patch_name not in VITAL_PATCHES:
        raise ValueError(f"Unknown Vital patch '{patch_name}'. Available: {list(VITAL_PATCHES)}")

    plug = pb.load_plugin(vst3_path)
    # Set BPM and patch parameters via raw_value
    if "beats_per_minute" in plug.parameters:
        try:
            plug.beats_per_minute = bpm
        except Exception:
            pass

    params = dict(VITAL_PATCHES[patch_name])
    if extra_params:
        params.update(extra_params)

    for k, raw_v in params.items():
        if k in plug.parameters:
            plug.parameters[k].raw_value = float(np.clip(raw_v, 0.0, 1.0))

    # Build timestamped MIDI messages (pedalboard expects absolute seconds in msg.time!)
    msgs = []
    for t_start, dur, midi_note, vel in notes:
        if t_start >= total_dur:
            continue
        t_end = min(total_dur - 0.01, t_start + max(0.02, dur))
        msgs.append(mido.Message("note_on", note=int(midi_note), velocity=int(vel), time=float(t_start)))
        msgs.append(mido.Message("note_off", note=int(midi_note), velocity=0, time=float(t_end)))

    msgs.sort(key=lambda m: m.time)
    if not msgs:
        return np.zeros((int(round(total_dur * sr)), 2), dtype=np.float32)

    audio = plug(msgs, duration=float(total_dur), sample_rate=float(sr))
    stereo = audio.T.astype(np.float32)
    target_n = int(round(total_dur * sr))
    if len(stereo) < target_n:
        stereo = np.pad(stereo, ((0, target_n - len(stereo)), (0, 0)))
    return stereo[:target_n].copy()
