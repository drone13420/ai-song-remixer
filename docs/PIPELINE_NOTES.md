# Pipeline & DSP Engineering Notes

Hard-won fixes from building and debugging CPU-only AI vocal covers and stem-synced remixes.

## 1. DiffSinger ONNX (TIGER Electric) — Fixing Muffled / Underwater Audio
- **Symptom**: TIGER v106 with its bundled `tgm_hifigan.onnx` sounded dark, muffled, and underwater.
- **Root cause**: Mel-spectrogram log base mismatch (`log10` vs `ln`) and vocoder bandwidth roll-off.
- **Fix**: Swap to `pc_tgm_hifigan_100.onnx` and scale acoustic mel output by `np.log(10.0)` before vocoding, then apply a studio presence EQ boost (2–6 kHz) + gentle compression (`~70x` more presence energy).

## 2. DiffSinger -> Auto-Tune -> RVC v2 — Eliminating Pitch Glitches
- **Symptom**: Running `pyworld.harvest` on separated stems caused octave jumps; running `harvest` a second time inside RVC caused warbly/glitchy pitch.
- **Fix**:
  1. Extract reference F0 using `rmvpe.onnx` and take per-syllable median MIDI notes.
  2. Align lyrics with `faster-whisper` (pass 16 kHz float32 NumPy array directly to `model.transcribe(wav_16k, ...)` to avoid `av.open` `metadata_errors` `TypeError`).
  3. Synthesize guide vocals with DiffSinger TIGER Electric.
  4. Apply a **100% hard scale auto-tune** stage (WORLD vocoder) *between* DiffSinger and RVC.
  5. Feed the exact cleaned F0 directly into RVC v2 (`convert_rvc_direct_f0`) with HuBERT `vec-768-layer-12.onnx`.

## 3. Stem-Synced Electronic Remixes — Pitch, Harmony & Timing
- **Always match the stem's real chord progression**: Don't assume a single key label from metadata matches every bar. For example, TheFatRat's *MAYDAY* `KEY_1_STEM_PM.wav` cycles `Dmaj7 -> Bm7 -> F# Major -> F# Major`. Hard-tune vocal chops to exact 0.0-cent Hz per bar via WORLD (`hard_tune_chop_world`).
- **Use true pitch-preserving time-stretching (`ffmpeg -filter:a "atempo=..."`)**, not naive beat-slicing, when changing BPM (e.g., 150 BPM -> 165 BPM = `atempo=1.1`).
- **Always strip BOTH raw pre-roll silence AND `atempo` WSOLA latency**:
  - Commercial stem WAVs often have `+50–100 ms` of leading silence before Bar 1 Beat 1 (e.g., `+90 ms` in MAYDAY).
  - `ffmpeg atempo` also introduces `~15–25 ms` of WSOLA frame-buffering delay.
  - Use `ai_song_remixer.sync.stretch_and_sync_stem()` to detect pre-roll, stretch, and trim WSOLA latency automatically so transients lock within `< 3 ms` of the target grid.
- **Give original stems their own upfront bus**: Put stems on a dedicated `mayday_bus` / `stem_bus` (`-12.5 dBFS`) and carve a `700 Hz – 2.8 kHz` EQ pocket in competing supersaws so the remix stays recognizable and clear.
