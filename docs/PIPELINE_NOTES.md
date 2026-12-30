# Pipeline & DSP Engineering Notes

Hard-won, verified fixes from building and debugging CPU-only AI vocal covers, headless VST3 synth/FX pipelines, TidalCycles/Strudel algorave engines, and stem-synced remixes.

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

## 3. Stem Synchronization — Pre-Roll, WSOLA Latency & Varispeed
- **Always match the stem's real chord progression**: Never assume a single key label from metadata matches every bar (e.g., TheFatRat's *MAYDAY* `KEY_1_STEM_PM.wav` cycles `Dmaj7 -> Bm7 -> F# Major -> F# Major`).
- **True Varispeed (Nightcore / Exact Semitone Shifts)**:
  - Use exact 12-TET speed ratios `2**(n/12)` (e.g., `+3.00 st = 1.189207115x` -> `150 -> 178.38 BPM`) via `ffmpeg -af "asetrate=...,aresample=44100"`.
  - Produces **0.00 ms WSOLA latency**, **0.00 ms drift**, and **0.0 cents detuning** against standard 12-TET synths.
- **Pitch-Preserving Time-Stretching (`ffmpeg atempo`)**:
  - Commercial stem WAVs often have `+50–100 ms` of leading silence before Bar 1 Beat 1 (e.g., `+90 ms` in MAYDAY).
  - `ffmpeg atempo` also introduces `+5` to `+25 ms` of WSOLA frame-buffering delay depending on the ratio.
  - **Fix**: Use `ai_song_remixer.sync.measure_grid_error_ms()` to calibrate the exact WSOLA offset once on a rhythmic stem (`KEY_1`) and trim **all** stems uniformly so they stay 100% phase-locked to each other and within `< 3 ms` of the target grid.

## 4. Headless Linux VST3 Hosting (`Pedalboard` + Vital + ZamAudio + Dragonfly)
- **Real Vital (`vitalium.vst3`)**:
  - Prebuilt Linux `x86_64` VST3 is packaged in KXStudio's `vitalium-vst_20210315_amd64.deb` (`./usr/lib/vst3/vitalium.vst3`).
  - Loads cleanly in `pedalboard.load_plugin()` with **772 parameters**.
  - **Gotcha**: Many Vital parameters (unison voices, filter cutoff, envelope times, portamento) report `[None, None]` min/max bounds. Always set parameters via `plug.parameters[k].raw_value = val` (`[0.0, 1.0]`).
  - Pass MIDI as a sorted list of `mido.Message` objects with **absolute seconds** in `msg.time`.
- **Mono vs. Stereo VST3 Plugins**:
  - Several ZamAudio VST3 plugins (`ZamDelay.vst3`, `ZamAutoSat.vst3`, `ZamEQ2.vst3`, `ZamPhono.vst3`) are **1-in / 1-out mono**. `_run_vst3()` in `mastering.py` automatically falls back to dual-mono processing (independent L & R instances) when a plugin rejects 2-channel input.
- **Exact VST3 Parameter Traps**:
  - `ZamDelay.vst3`: `feedback` and `dry_wet` are normalized `[0.0, 1.0]`, not percentages.
  - `DragonflyPlateReverb.vst3` & `DragonflyHallReverb.vst3`: `low_cut_hz` max is `200.0 Hz`.
  - `ZaMultiCompX2.vst3`: All 3 compressor bands default to **OFF** (`zamcomp_1_on..3_on = 0.0`) — you must explicitly set them to `1.0` to engage multiband compression!
  - **NaN / LAME Crash Guard**: Partial band configs on `ZamEQ2.vst3` (e.g., setting `frequency_1_hz > 1400 Hz` without initializing all bands) or `ZamTube.vst3`'s WDF solver can output `NaN`, which crashes `libmp3lame` (`psymodel.c: calc_energy: Assertion 'el >= 0' failed`). Always sanitize with `np.nan_to_num()` + `np.clip()` before LUFS metering / MP3 export, verify non-silent RMS on every rendered file, and prefer `Pedalboard` `PeakFilter`/`HighShelfFilter` when you only need 1–2 EQ bands.
  - **Harmless DPF Stderr Noise**: `DPF warning: asked to delete component while audio processor still active` (GC teardown order between JUCE and DPF) and `assertion failure: "read > 0" in DistrhoPluginVST3.cpp` (empty state stream on `ZamAutoSat.vst3`) are cosmetic console warnings with zero impact on audio.

## 5. External Synth & Pattern Engines (`Csound`, `FluidSynth`, `TidalCycles / Strudel`)
- **Csound 6.18**: Headless `.csd` rendering with `moogladder` (24 dB/oct Huovilainen Moog ladder), `zdf_ladder`, `wgpluck2`, `vco2`, and `reverbsc` renders 72 bars in ~13s with zero errors.
- **FluidSynth (`FluidR3_GM.sf2`)**: Renders multi-channel MIDI (`Grand Piano`, `String Ensemble`, `Brass Section`) in <2s.
- **TidalCycles / Strudel (`@strudel/core` + `@strudel/mini`)**: Evaluate real Tidal mini-notation (`bd(5,16)`, `jux(rev)`, `every(4, ply(2))`, `off(1/8, ...)`) via Node.js `queryArc(0, N)` into JSON haps. Always filter `whole.begin == part.begin` so split/continuous haps never double-trigger.

## 6. Sampling, Vocal Integration & Mastering Hygiene
- **Slice acapella phrases on exact integer source-BPM bars — NOT Whisper timestamps**: `faster-whisper` timestamps start on breaths/pickups and easily land 0.5–1.5 beats off the bar grid, making some sections groove and others clash. Always check `t % src_bar_sec`, slice exact integer bar windows (`src_bar * bar_sec`, duration `8 * bar_sec`), and place them on exact integer destination bars.
- **Snap spoken-word slices to RMS silence valleys**: For non-musical speech (e.g., radio/NASA/prank calls), Whisper word-end timestamps often overshoot into the next word and cause harsh mid-word cuts. Always inspect a 50–80 ms RMS envelope to snap slice boundaries to true silence valleys (`<-25 dB`) and apply a smooth **40–55 ms exponential fade-out** (`linspace(1, 0)**1.4`).
- **Consonant-Preserving Speech-to-Melody (WORLD)**: When vocoding non-musical speech into a singing hook, only pitch-map **genuinely voiced vowel frames** (`f0 > 55 Hz`), leave unvoiced consonants (`s`/`t`/`sh`) at `f0 = 0.0` for crisp intelligibility, apply a **25 ms pitch glide** across target melody notes, and add subtle stereo chorus.
- **Upfront Vocal Balance & Dynamic Vocal-Pocket Ducking (`600 Hz – 4.2 kHz`)**: Against dense EDM/hyperpop drops, keep lead vocals upfront (`-10.2` to `-10.8 dBFS`) with a `+2.6–2.8 dB` presence lift @ `2.8–3.2 kHz`, limit vocal kick-sidechain to `<= 12%` so consonants stay sharp, and dynamically duck `600 Hz – 4.2 kHz` (`75–80%`) in wide supersaws and drop leads using a smooth 6 Hz vocal envelope.
- **Shared Bus Glue & Drop Contrast**: Glue `synths + vocals` together through a gentle `2.0–2.2:1` bus compressor (`15–18 ms` attack / `85 ms` release) before summing with kick/bass. Before major drops, add a `40–50 ms` micro-breath cut on risers and trigger a `90 Hz -> 36 Hz` sub-boom + stereo crash cymbal right on Beat 1.
- **Don't loop mismatched meters behind a `4/4` beat**: Never leave a `3/4` rubato classical sample (like a waltz) looping behind a `4/4` 128 BPM track; use it as a brief interrupted intro gag or drop it completely once the electronic groove enters.
- **Dedicated upfront stem bus**: Give original remix stems their own bus (`-12.5` to `-13.5 dBFS`) and carve a `700 Hz – 2.8 kHz` pocket in competing supersaws.
- **Fair A/B comparison**: Always normalize A/B vocal FX or mastering chains to exact ITU-R BS.1770-4 Integrated LUFS (`pyloudnorm`, e.g., `-14.0 LUFS` for FX labs, or provide a level-match toggle for `-9.0 LUFS` club masters) and check rendered RMS levels before shipping.
