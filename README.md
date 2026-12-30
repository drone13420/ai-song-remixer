# ai-song-remixer

CPU-friendly open-source AI vocal synthesis, RVC voice conversion, and stem-synced electronic remix workflows.

Built for programmatic / agent-driven music production using Python, NumPy/SciPy, WORLD vocoder, FFmpeg, and ONNX Runtime (no GPU required).

## Repository Layout

- **`src/ai_song_remixer/`** — Reusable Python utilities:
  - `sync.py`: Automatic stem downbeat detection, pitch-preserving `ffmpeg atempo` time-stretching, and WSOLA buffer-latency calibration/trimming so stretched stems lock within `< 3 ms` of the target BPM grid.
- **`workflows/vocal_cover/`** — End-to-end CPU ONNX vocal cover pipeline:
  - Stem separation (`Kim_Vocal_2.onnx`) -> Pitch extraction (`rmvpe.onnx`) -> Word alignment (`faster-whisper`) -> DiffSinger singing synthesis (**TIGER Electric** + **PC-HiFiGAN**) -> 100% scale hard auto-tune (WORLD) -> HuBERT (`vec-768-layer-12.onnx`) + Direct-F0 RVC v2.
- **`workflows/diffsinger/`** — OpenVPI DiffSinger ONNX testing & voicebank comparison scripts (`Indigo V5`, `CHiAKi v1.8.3`, `TIGER v106`).
- **`workflows/remixes/`** — Stem-synced maximalist electronic, hyperpop, PC Music, and glitchpop remix engines (WORLD 0.0-cent hard-tuned formant-shifted soprano vocal chops, clipped 808s, FM donks, metallic snares, supersaws, bitcrush stutters, tape-stops, and sidechain bus mixing).
- **`docs/PIPELINE_NOTES.md`** — Hard-won DSP and ONNX model fixes discovered while building these pipelines.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# System dependency: ffmpeg (for pitch-preserving atempo time-stretching & audio conversion)
```

## Key Verified Pipeline Fixes

1. **DiffSinger TIGER muffled/underwater fix**: Replace default `tgm_hifigan.onnx` with `pc_tgm_hifigan_100.onnx` and convert mel-spectrograms from log10 to natural log (`mel * np.log(10.0)`), followed by a 2–6 kHz studio presence EQ + soft compression.
2. **Eliminating RVC pitch glitches**: Extract per-syllable median notes with `rmvpe.onnx` (not `pyworld.harvest`), synthesize guide vocals with DiffSinger, apply 100% scale hard auto-tune via WORLD, and feed the exact target F0 directly into RVC v2 (`convert_rvc_direct_f0`) instead of re-estimating F0.
3. **Locking time-stretched stems to the remix grid**: Always detect and strip raw WAV leading pre-roll silence (e.g., `+90 ms` in commercial stem packs) *before* running `ffmpeg -filter:a "atempo=..."`, then measure and trim `atempo`'s WSOLA buffer latency (`~15–25 ms`) so Beat 1 lands at `0.000s`.
