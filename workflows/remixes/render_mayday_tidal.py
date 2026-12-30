"""
TheFatRat — MAYDAY (TidalCycles / Strudel Algorave Remix @ 140 BPM)
===================================================================
Evaluates real TidalCycles / Strudel mini-notation (`mayday_tidal_pattern.mjs`)
using `@strudel/core` + `@strudel/mini` and renders all 3,900+ cycle-accurate haps through:
  - Csound 6.18 (`moogladder` bass, `zdf_ladder` lead, `wgpluck2` harp, `vco2` PWM pad, `reverbsc`)
  - Real sliced Laura Brehm vocal buffers (`mayday_chop` bank 0..7)
  - Real WSOLA-calibrated 150 -> 140 BPM MAYDAY stems (`KEY_1-4`, `VOX_HOOK_LEAD`, `VOX_ADLIB`)
  - Real VST3 Bus FX (`ZamDelay.vst3`, `DragonflyPlateReverb.vst3`, `DragonflyHallReverb.vst3`)
  - 6-Stage VST3 Studio Mastering (`ZamAutoSat`, `ZaMultiCompX2`, `ZamEQ2`, Mid/Side, `-8.5 LUFS`)
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

REPO = "/home/antigravity/drone13420/ai-song-remixer"
REPO_SRC = os.path.join(REPO, "src")
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from ai_song_remixer.external_synths import render_csound_score
from ai_song_remixer.mastering import (
    master_track_vst3,
    process_hall_fx_vst3,
    process_vocal_fx_vst3,
)
from ai_song_remixer.sync import measure_grid_error_ms
from ai_song_remixer.synth import patch_metallic_909_hat

sys.path.insert(0, os.path.join(REPO, "workflows", "remixes"))
import render_mayday_melbourne_bounce as mb

SR = 44100
SRC_BPM = 150.0
SRC_T0 = 0.090
SRC_BAR = (60.0 / SRC_BPM) * 4.0

BPM = 140.0
ATEMPO_RATIO = BPM / SRC_BPM           # 0.9333333
BEAT = 60.0 / BPM                      # 0.428571 s
CYCLE_SEC = BEAT * 4.0                 # 1 cycle = 1 bar = 1.714286 s
N_CYCLES = 64
TOTAL_DUR = N_CYCLES * CYCLE_SEC       # 109.714 s (~1:50)
TOTAL_LEN = int(round(TOTAL_DUR * SR))

# 64-cycle arrangement matching mayday_tidal_pattern.mjs
# (dst_cycle, src_bar, n_cycles, section)
ARRANGEMENT = [
    (0,  0,   8,  "intro"),
    (8,  24,  16, "hook_1"),
    (24, 40,  16, "drop_1"),
    (40, 104, 8,  "breakdown"),
    (48, 120, 12, "final_drop"),
    (60, 136, 4,  "outro"),
]

rng = np.random.default_rng(140)

NOTE_BASE = {
    "c": 0, "cs": 1, "db": 1, "d": 2, "ds": 3, "eb": 3, "e": 4,
    "f": 5, "fs": 6, "gb": 6, "g": 7, "gs": 8, "ab": 8, "a": 9,
    "as": 10, "bb": 10, "b": 11,
}


def note_to_midi(val) -> int:
    if isinstance(val, (int, float)):
        return int(round(val))
    s = str(val).strip().lower().replace("#", "s")
    m = re.match(r"^([a-g][sb]?)(-?\d+)$", s)
    if not m:
        return 60
    pitch, octv = m.group(1), int(m.group(2))
    return (octv + 1) * 12 + NOTE_BASE.get(pitch, 0)


def stretch_stem_140(wav_path: str, src_bar: int, n_bars: int, trim_ms: float) -> np.ndarray:
    ss = SRC_T0 + src_bar * SRC_BAR
    dur = n_bars * SRC_BAR + 0.50
    target_n = int(round(n_bars * CYCLE_SEC * SR))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_path = tf.name
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{ss:.6f}", "-i", wav_path, "-t", f"{dur:.6f}",
                "-filter:a", f"atempo={ATEMPO_RATIO:.6f}", "-ar", str(SR), tmp_path,
            ],
            check=True,
        )
        audio, _ = sf.read(tmp_path, dtype="float32")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    trim_s = max(0, int(round((trim_ms / 1000.0) * SR)))
    audio = audio[trim_s : trim_s + target_n].copy()
    if len(audio) < target_n:
        audio = np.pad(audio, ((0, target_n - len(audio)), (0, 0)))
    fade = min(len(audio) // 8, int(0.006 * SR))
    audio[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
    audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]
    return audio


def synth_perc_wood(dur: float = 0.085) -> np.ndarray:
    """Crisp algorave metallic/wood Euclidean rim perc."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float64) / SR
    f = 740.0 * np.exp(-t / 0.014) + 520.0
    sig = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.022)
    sig += 0.45 * np.sin(2.0 * np.pi * 1680.0 * t) * np.exp(-t / 0.012)
    return (sig / (np.max(np.abs(sig)) + 1e-9) * 0.78).astype(np.float32)


def build_vocal_chop_bank() -> list[np.ndarray]:
    """Slice 8 clean, punchy Laura Brehm vocal chop buffers from MAYDAY stems for Tidal `n("0..7")`."""
    adlib, _ = sf.read(os.path.join(mb.MAY_DIR, "VOX_ADLIB_STEM_PM.wav"), dtype="float32")
    hook, _ = sf.read(os.path.join(mb.MAY_DIR, "VOX_HOOK_LEAD_STEM_PM.wav"), dtype="float32")
    a_mono = adlib.mean(axis=1) if adlib.ndim == 2 else adlib
    h_mono = hook.mean(axis=1) if hook.ndim == 2 else hook

    def peak_slice(mono, t_lo, t_hi, dur_s=0.22):
        seg = mono[int(t_lo * SR) : int(t_hi * SR)]
        win = int(dur_s * SR)
        idx = int(np.argmax(np.convolve(seg ** 2, np.ones(win), mode="valid")))
        out = seg[idx : idx + win].copy()
        fade = int(0.008 * SR)
        out[:fade] *= np.linspace(0.0, 1.0, fade)
        out[-int(0.03 * SR):] *= np.linspace(1.0, 0.0, int(0.03 * SR))
        return mb.norm_rms(out, -12.0)

    # 8 distinct melodic/rhythmic vocal phrases across MAYDAY
    specs = [
        (a_mono, 76.0, 79.0),
        (a_mono, 80.0, 83.0),
        (h_mono, 39.0, 42.0),
        (h_mono, 52.0, 55.0),
        (a_mono, 144.0, 147.0),
        (a_mono, 152.0, 155.0),
        (h_mono, 128.0, 131.0),
        (a_mono, 204.0, 207.0),
    ]
    return [peak_slice(m, lo, hi, 0.21) for m, lo, hi in specs]


def main():
    t0 = time.time()
    print(f"1. Evaluating TidalCycles/Strudel pattern ({N_CYCLES} cycles @ {BPM:.0f} BPM)...")
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as jf:
        haps_json = jf.name
    try:
        subprocess.run(
            [
                "node",
                os.path.join(REPO, "tidal_runner", "eval_pattern.mjs"),
                os.path.join(REPO, "workflows", "remixes", "mayday_tidal_pattern.mjs"),
                str(N_CYCLES),
                haps_json,
            ],
            check=True,
        )
        with open(haps_json, "r", encoding="utf-8") as f:
            data = json.load(f)
    finally:
        if os.path.exists(haps_json):
            os.remove(haps_json)

    events = data["events"]
    print(f"   Loaded {len(events)} Tidal haps")

    # 2. Calibrate & stretch real MAYDAY stems to 140.0 BPM
    print("2. Calibrating & stretching real MAYDAY stems (150 -> 140 BPM)...")
    raw_k1 = stretch_stem_140(os.path.join(mb.MAY_DIR, "KEY_1_STEM_PM.wav"), 0, 8, trim_ms=0.0)
    wsola_ms = max(0.0, measure_grid_error_ms(raw_k1, SR, BPM, subdiv=2, max_seconds=8.0))

    stems_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    vox_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    chops_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)
    drums_bus = np.zeros((TOTAL_LEN, 2), dtype=np.float32)

    for dst_c, src_b, nb, sec in ARRANGEMENT:
        pos = int(round(dst_c * CYCLE_SEC * SR))
        for fname, g in [("KEY_1_STEM_PM.wav", 0.90), ("KEY_2_STEM_PM.wav", 0.78), ("KEY_3_STEM_PM.wav", 0.85), ("KEY_4_STEM_PM.wav", 0.88)]:
            mb.add_stereo(stems_bus, stretch_stem_140(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)
        for fname, g in [("VOX_HOOK_LEAD_STEM_PM.wav", 1.15), ("VOX_ADLIB_STEM_PM.wav", 0.92)]:
            mb.add_stereo(vox_bus, stretch_stem_140(os.path.join(mb.MAY_DIR, fname), src_b, nb, trim_ms=wsola_ms), pos, gain=g)

    res_err = measure_grid_error_ms(stems_bus[: int(8 * CYCLE_SEC * SR)], SR, BPM, subdiv=2, max_seconds=8.0)
    print(f"   Stems ready (WSOLA trim={wsola_ms:+.2f} ms -> residual={res_err:+.2f} ms)")

    hp_keys = butter(2, 220, btype="highpass", fs=SR, output="sos")
    stems_bus[:, 0] = sosfiltfilt(hp_keys, stems_bus[:, 0])
    stems_bus[:, 1] = sosfiltfilt(hp_keys, stems_bus[:, 1])
    hp_vox = butter(2, 180, btype="highpass", fs=SR, output="sos")
    vox_bus[:, 0] = sosfiltfilt(hp_vox, vox_bus[:, 0])
    vox_bus[:, 1] = sosfiltfilt(hp_vox, vox_bus[:, 1])

    # 3. Render all Tidal haps into drums, vocal chops, and Csound 6.18 scores!
    print("3. Dispatching Tidal haps to Drums, Sliced Vocal Bank & Csound 6.18...")
    drum_bank = {
        "bd": mb.synth_melbourne_kick(0.28),
        "cp": mb.synth_club_clap(0.18),
        "sd": mb.synth_snare_build(0.13),
        "hh": patch_metallic_909_hat(0.045, open_hat=False, rng=rng),
        "oh": patch_metallic_909_hat(0.15, open_hat=True, rng=rng),
        "perc": synth_perc_wood(0.085),
    }
    chop_bank = build_vocal_chop_bank()

    cs_bass_lines = []
    cs_synth_lines = []

    for ev in events:
        t_start = ev["begin"] * CYCLE_SEC
        dur_s = max(0.05, ev["dur"] * CYCLE_SEC)
        val = ev["value"]
        snd = str(val.get("s", "")).strip()
        gain = float(val.get("gain", 0.8))
        pan_01 = float(val.get("pan", 0.5))
        pan_lr = np.clip((pan_01 - 0.5) * 2.0, -1.0, 1.0)
        pos = int(round(t_start * SR))

        if snd in drum_bank:
            mb.add_stereo(drums_bus, drum_bank[snd], pos, gain=gain, pan=pan_lr)
        elif snd == "mayday_chop":
            idx = int(val.get("n", 0)) % len(chop_bank)
            c_sig = chop_bank[idx]
            max_len = min(len(c_sig), int(round(max(0.09, dur_s * 1.15) * SR)))
            seg = c_sig[:max_len].copy()
            f_out = min(len(seg) // 3, int(0.015 * SR))
            if f_out > 0:
                seg[-f_out:] *= np.linspace(1.0, 0.0, f_out)
            mb.add_stereo(chops_bus, seg, pos, gain=gain, pan=pan_lr)
        elif snd == "moog":
            midi = note_to_midi(val.get("note", "d2"))
            lpf = float(val.get("lpf", 3200.0))
            cs_bass_lines.append(f"i 1 {t_start:.4f} {min(0.45, dur_s * 0.92):.4f} {midi} {gain:.3f} {lpf:.1f}")
        elif snd == "lead":
            midi = note_to_midi(val.get("note", "d5"))
            cs_synth_lines.append(f"i 2 {t_start:.4f} {min(0.42, dur_s * 0.90):.4f} {midi} {gain * 0.72:.3f} 0")
        elif snd == "wgpluck":
            midi = note_to_midi(val.get("note", "d5"))
            cs_synth_lines.append(f"i 3 {t_start:.4f} {min(0.55, dur_s * 1.4):.4f} {midi} {gain * 0.65:.3f} {pan_01:.3f}")
        elif snd == "pad":
            midi = note_to_midi(val.get("note", "d3"))
            cs_synth_lines.append(f"i 4 {t_start:.4f} {dur_s * 0.94:.4f} {midi} {gain:.3f}")

    print(f"   Rendering Csound 6.18 ({len(cs_bass_lines)} bass + {len(cs_synth_lines)} synth haps)...")
    cs_bass_bus = render_csound_score(cs_bass_lines, total_dur=TOTAL_DUR, sr=SR)
    cs_synth_bus = render_csound_score(cs_synth_lines, total_dur=TOTAL_DUR, sr=SR)

    # 4. Sidechain pumping locked to 140 BPM beats during drops/hooks
    sc_env = np.ones(TOTAL_LEN, dtype=np.float32)
    for dst_c, _, nb, sec in ARRANGEMENT:
        if sec in ("hook_1", "drop_1", "final_drop"):
            depth = 0.72 if "drop" in sec else 0.42
            for lc in range(nb):
                cyc = dst_c + lc
                for beat in range(4):
                    s0 = int(round((cyc * CYCLE_SEC + beat * BEAT) * SR))
                    s1 = min(TOTAL_LEN, s0 + int(round(BEAT * SR)))
                    sc_env[s0:s1] = 1.0 - depth * np.exp(-np.linspace(0.0, 1.0, s1 - s0) * 5.6)

    stems_bus *= (0.38 + 0.62 * sc_env)[:, None]
    cs_synth_bus *= (0.32 + 0.68 * sc_env)[:, None]

    # 5. Real VST3 Bus FX + 6-Stage VST3 Studio Mastering!
    print("4. Applying VST3 Bus FX (ZamDelay + DragonflyPlate + DragonflyHall)...")
    vox_fx = process_vocal_fx_vst3(vox_bus + chops_bus * 0.85, sr=SR, bpm=BPM)
    stems_fx = process_hall_fx_vst3(stems_bus, sr=SR, wet_pct=16.0)

    mix_sum = (
        mb.norm_rms(drums_bus, -14.8)
        + mb.norm_rms(cs_bass_bus, -15.0)
        + mb.norm_rms(stems_fx, -16.8)
        + mb.norm_rms(vox_fx, -15.2)
        + mb.norm_rms(cs_synth_bus, -16.2)
    )
    fade_start = int(round(61.5 * CYCLE_SEC * SR))
    mix_sum[fade_start:] *= np.linspace(1.0, 0.0, TOTAL_LEN - fade_start, dtype=np.float32)[:, None]

    print("5. Running 6-Stage VST3 Studio Mastering Chain...")
    mastered, report = master_track_vst3(mix_sum, sr=SR, target_lufs=-8.5, ceiling_db=-1.0)

    out_mp3 = os.path.join(mb.ART_DIR, "mayday_tidal_140bpm.mp3")
    sf.write(out_mp3, mastered, SR, format="MP3", compression_level=0.8)
    print(f"\nSaved TidalCycles MAYDAY Remix: {out_mp3} ({TOTAL_DUR:.2f}s, {os.path.getsize(out_mp3)/1e6:.2f} MB) in {time.time() - t0:.1f}s")
    print("Master metrics:", report["after"])


if __name__ == "__main__":
    main()
