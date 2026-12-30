"""
ai_song_remixer.external_synths — Headless Csound, FluidSynth, and Pedalboard Drivers
=====================================================================================
Drives real open-source audio engines from `drone13420/awesome-audio-software` headlessly:
  - Csound 6: Real Moog 24dB ladder bass (`moogladder`), ZDF-ladder 7-voice supersaw brass
    (`zdf_ladder`), physical-modeling waveguide pluck (`wgpluck2`), analog PWM pad, and
    Sean Costello studio reverb (`reverbsc`).
  - FluidSynth: Real multi-instrument SoundFont (`FluidR3_GM.sf2`) rendering from MIDI
    (Concert Grand Piano, Lush String Ensemble, Brass Section).
  - Pedalboard (Spotify): Studio C++ bus FX and mastering chain (Compressor, EQ, Limiter).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from typing import Iterable, Tuple

import mido
import numpy as np
import soundfile as sf

DEFAULT_SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"

CSOUND_ORCHESTRA = r"""
sr = 44100
ksmps = 32
nchnls = 2
0dbfs = 1.0

gaRevL init 0
gaRevR init 0

; ---------------------------------------------------------------------------
; instr 1: Moog 24dB/oct Ladder Melbourne Bounce Bass (vco2 + moogladder + sub)
; p4 = midi note, p5 = amp, p6 = cutoff_peak_hz
; ---------------------------------------------------------------------------
instr 1
  iFreq = cpsmidinn(p4)
  iAmp  = p5
  iPeak = (p6 > 0 ? p6 : 3400)

  ; Elastic Melbourne pitch-blip attack (+9 st -> 0 st in 11ms)
  kPitchEnv expseg 1.68, 0.011, 1.0, p3, 1.0
  kF = iFreq * kPitchEnv

  ; Band-limited saw + narrow pulse + FM hollow rubber attack
  aSawL vco2 0.45, kF * 0.996, 0
  aSawR vco2 0.45, kF * 1.004, 0
  aPls  vco2 0.25, kF, 2, 0.30
  kFmIdx expseg 2.4, 0.032, 0.01, p3, 0.01
  aFm   foscili 0.35, kF, 1, 2, kFmIdx

  ; True 24dB/oct Huovilainen Moog ladder resonant filter sweep!
  kCut expseg iPeak, 0.055, 195, p3, 160
  aFiltL moogladder (aSawL + aPls + aFm), kCut, 0.62
  aFiltR moogladder (aSawR + aPls + aFm), kCut, 0.62

  ; Clean mono sub-sine underneath for massive club weight
  aSub oscili 0.58, iFreq * (1 + 0.25 * (kPitchEnv - 1))

  aEnv linsegr 0, 0.003, 1, p3 - 0.02, 0.45, 0.018, 0
  aOutL = tanh((aFiltL * 1.15 + aSub) * 1.35) * aEnv * iAmp
  aOutR = tanh((aFiltR * 1.15 + aSub) * 1.35) * aEnv * iAmp
  outs aOutL, aOutR
endin

; ---------------------------------------------------------------------------
; instr 2: ZDF-Ladder 7-Voice Supersaw Brass Drop Lead (vco2 + zdf_ladder)
; p4 = midi note, p5 = amp, p6 = glide_from_midi (0 = brass lip scoop)
; ---------------------------------------------------------------------------
instr 2
  iFreq = cpsmidinn(p4)
  iAmp  = p5
  iStartFreq = (p6 > 0 ? cpsmidinn(p6) : iFreq * 0.972)

  kF expseg iStartFreq, 0.024, iFreq, p3, iFreq
  kVib lfo 0.0035, 5.6
  kF = kF * (1 + kVib)

  ; 7-voice stereo detuned band-limited vco2 saws
  a1 vco2 0.16, kF * 0.991, 0
  a2 vco2 0.16, kF * 0.995, 0
  a3 vco2 0.16, kF * 0.998, 0
  a4 vco2 0.18, kF,         0
  a5 vco2 0.16, kF * 1.002, 0
  a6 vco2 0.16, kF * 1.005, 0
  a7 vco2 0.16, kF * 1.009, 0

  aMixL = a1*0.9 + a2*0.8 + a3*0.65 + a4*0.7 + a5*0.35 + a6*0.2 + a7*0.1
  aMixR = a1*0.1 + a2*0.2 + a3*0.35 + a4*0.7 + a5*0.65 + a6*0.8 + a7*0.9

  kCut expseg 1400, 0.020, 6200, p3, 2100
  aL zdf_ladder aMixL, kCut, 2.2
  aR zdf_ladder aMixR, kCut, 2.2
  aL butterhp aL, 260
  aR butterhp aR, 260

  aEnv linsegr 0, 0.008, 1, p3 - 0.025, 0.65, 0.022, 0
  aOutL = tanh(aL * 1.8) * aEnv * iAmp
  aOutR = tanh(aR * 1.8) * aEnv * iAmp
  outs aOutL, aOutR
  gaRevL += aOutL * 0.24
  gaRevR += aOutR * 0.24
endin

; ---------------------------------------------------------------------------
; instr 3: Physical-Modeling Waveguide Crystal Pluck (wgpluck2)
; p4 = midi note, p5 = amp, p6 = pan (0..1)
; ---------------------------------------------------------------------------
instr 3
  iFreq = cpsmidinn(p4)
  iAmp  = p5
  iPan  = (p6 >= 0 ? p6 : 0.5)

  aPlk wgpluck2 0.72, 0.85, iFreq, 0.28, 0.22
  aChime oscili 0.18 * expseg(1, 0.08, 0.001), iFreq * 2.0
  aSig = (aPlk + aChime) * linsegr(0, 0.002, 1, p3 - 0.04, 0.6, 0.038, 0) * iAmp
  aL, aR pan2 aSig, iPan
  outs aL, aR
  gaRevL += aL * 0.28
  gaRevR += aR * 0.28
endin

; ---------------------------------------------------------------------------
; instr 4: Lush Analog PWM Pad (vco2 PWM + moogladder + stereo detune)
; p4 = midi note, p5 = amp
; ---------------------------------------------------------------------------
instr 4
  iFreq = cpsmidinn(p4)
  iAmp  = p5

  kPw lfo 0.22, 0.45
  aSawL vco2 0.35, iFreq * 0.997, 0
  aSawR vco2 0.35, iFreq * 1.003, 0
  aPwmL vco2 0.35, iFreq * 1.002, 2, 0.5 + kPw
  aPwmR vco2 0.35, iFreq * 0.998, 2, 0.5 - kPw

  kCut expseg 900, 0.25, 3600, p3, 1800
  aL moogladder (aSawL + aPwmL), kCut, 0.22
  aR moogladder (aSawR + aPwmR), kCut, 0.22
  aL butterhp aL, 220
  aR butterhp aR, 220

  aEnv linsegr 0, 0.06, 1, p3 - 0.16, 0.85, 0.12, 0
  aOutL = aL * aEnv * iAmp
  aOutR = aR * aEnv * iAmp
  outs aOutL, aOutR
  gaRevL += aOutL * 0.26
  gaRevR += aOutR * 0.26
endin

; ---------------------------------------------------------------------------
; instr 99: Sean Costello Studio Reverb Bus (reverbsc)
; ---------------------------------------------------------------------------
instr 99
  aRevL, aRevR reverbsc gaRevL, gaRevR, 0.82, 9500
  aRevL butterhp aRevL, 340
  aRevR butterhp aRevR, 340
  outs aRevL * 0.42, aRevR * 0.42
  gaRevL = 0
  gaRevR = 0
endin
"""


def render_csound_score(score_lines: Iterable[str], total_dur: float, sr: int = 44100) -> np.ndarray:
    """Render a list of Csound score `i` events using `CSOUND_ORCHESTRA` and return stereo float32."""
    score_body = f"i 99 0 {total_dur + 2.5:.4f}\n" + "\n".join(score_lines) + f"\ne {total_dur + 2.5:.4f}\n"
    csd = f"""<CsoundSynthesizer>
<CsOptions>
-W -f -m0 --sample-rate={sr}
</CsOptions>
<CsInstruments>
{CSOUND_ORCHESTRA}
</CsInstruments>
<CsScore>
{score_body}
</CsScore>
</CsoundSynthesizer>
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csd", delete=False) as cf:
        csd_path = cf.name
        cf.write(csd)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name

    try:
        subprocess.run(["csound", "-W", "-f", "-m0", "-o", wav_path, csd_path], check=True)
        audio, _ = sf.read(wav_path, dtype="float32")
    finally:
        for p in (csd_path, wav_path):
            if os.path.exists(p):
                os.remove(p)

    target_n = int(round(total_dur * sr))
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    if len(audio) < target_n:
        audio = np.pad(audio, ((0, target_n - len(audio)), (0, 0)))
    return audio[:target_n].copy()


def render_fluidsynth_events(
    events: Iterable[Tuple[int, int, float, float, int, int]],
    total_dur: float,
    bpm: float = 128.0,
    sr: int = 44100,
    sf2_path: str = DEFAULT_SF2,
) -> np.ndarray:
    """
    Render multi-channel SoundFont instruments via FluidSynth.
    `events`: iterable of (channel, program, start_sec, dur_sec, midi_note, velocity).
    """
    tpb = 480
    mid = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    tempo = mido.bpm2tempo(bpm)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))

    raw_msgs = []
    seen_progs = set()
    for ch, prog, t_start, dur, note, vel in events:
        if (ch, prog) not in seen_progs:
            raw_msgs.append((0, mido.Message("program_change", channel=ch, program=prog, time=0)))
            seen_progs.add((ch, prog))
        t0 = int(round(mido.second2tick(t_start, tpb, tempo)))
        t1 = int(round(mido.second2tick(t_start + dur, tpb, tempo)))
        raw_msgs.append((t0, mido.Message("note_on", channel=ch, note=int(note), velocity=int(vel), time=0)))
        raw_msgs.append((t1, mido.Message("note_off", channel=ch, note=int(note), velocity=0, time=0)))

    raw_msgs.sort(key=lambda x: x[0])
    last_tick = 0
    for tick, msg in raw_msgs:
        msg.time = max(0, tick - last_tick)
        track.append(msg)
        last_tick = tick

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as mf:
        mid_path = mf.name
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wf:
        wav_path = wf.name

    try:
        mid.save(mid_path)
        subprocess.run(
            ["fluidsynth", "-ni", "-g", "0.75", "-r", str(sr), "-F", wav_path, sf2_path, mid_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        audio, _ = sf.read(wav_path, dtype="float32")
    finally:
        for p in (mid_path, wav_path):
            if os.path.exists(p):
                os.remove(p)

    target_n = int(round(total_dur * sr))
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    if len(audio) < target_n:
        audio = np.pad(audio, ((0, target_n - len(audio)), (0, 0)))
    return audio[:target_n].copy()


def apply_pedalboard_master(stereo: np.ndarray, sr: int = 44100) -> np.ndarray:
    """Apply Spotify Pedalboard C++ studio mastering chain (HPF, Compressor, Air Shelf, Limiter)."""
    from pedalboard import Compressor, HighShelfFilter, HighpassFilter, Limiter, Pedalboard

    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=28.0),
        Compressor(threshold_db=-12.0, ratio=2.4, attack_ms=12.0, release_ms=95.0),
        HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=2.2),
        Limiter(threshold_db=-1.0, release_ms=60.0),
    ])
    # Pedalboard expects (channels, samples) float32
    proc = board(stereo.T.astype(np.float32), sr)
    return proc.T.astype(np.float32)
