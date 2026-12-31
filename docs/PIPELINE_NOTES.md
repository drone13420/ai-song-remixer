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
- **Real-Sung Melodic Vocal Chops (`Rubberband R3` > `WORLD + TTS`)**: Never force short spoken TTS vowels up an octave through the WORLD vocoder for melodic Future Bass / EDM vocal chops — WORLD's flat harmonic excitation creates harsh, buzzy, synthetic upper harmonics (`>13%` top air). Instead, slice **real sustained human studio singing vowels** and process them with **`rubberband -3 --formant -p <delta> -t <stretch>`** (R3 Finest engine) in the singer's natural sweet-spot register (`±1 to ±5 st` shift max, e.g., `Eb4–Eb5`), with a subtle `+11 ms` Haas stereo double and dotted-8th delay + hall reverb.
- **Audit Internal Pitch Contours Before Slicing Vocal Chops (`< 0.02 st` Lock)**: A single median `f0` value (`np.median(f0)`) hides internal 2–3.4 semitone vocal scoops/glides inside a sung phrase that will pull every downbeat out of tune. Before slicing vocal-chop cores, measure `f0` across 50 ms windows using **parabolic-interpolated autocorrelation**, discard any slice with internal pitch span `> 1.0 st` or `std > 0.28 st`, and verify the post-Rubberband output pitch is within **`< 0.05 st` (5 cents)** of the target MIDI note.
- **Phoneme/Word-Timed Rap & Singing Alignment (`vocal_align.py` + Rubberband R2 `-2 --timemap`)**: Uniform bar-stretching leaves TTS stressed syllables drifting off the snare pocket. Use `VocalAligner` with inline `@step[:pitch]` beat-grid anchors (`@0`, `@4` Beat-2 snare, `@8`, `@12` Beat-4 snare), `faster-whisper` word extraction + ±40 ms RMS onset refinement, and single-pass `rubberband -2 --formant --crisp 6 -t <ratio> -M <timemap> --pitchmap <pitchmap>`. **Critical gotcha**: Rubberband R3 (`-3`) has a bug where `-M/--timemap` emits a `NaN` time-ratio warning and ignores anchor frames; always use **R2 (`-2 --crisp 6`)** for frame-accurate (`< 15 ms`) `--timemap` warping!
- **Strict Non-Overlapping Bar Budgets for Multi-Voice Rap**: Always partition each bar into hard-capped non-overlapping time slots (e.g. `Slot A / Slot B / Slot Crew`) and normalize sparse ad-lib/crew tracks on **active (non-silent) frames only** (`norm_active_rms()`) so secondary voices neither collide with the next bar nor sit 6–8 dB buried beneath a compressed lead.
- **Expressive Initial TTS Sources (`Kokoro Blending` & `F5-TTS` on CPU)**:
  - **Kokoro Style Blending**: Average style vectors directly via `kokoro.get_voice_style("am_onyx")` + `kokoro.get_voice_style("am_puck")` (`0.55 * v1 + 0.45 * v2`) and pass the blended `float32` array straight into `kokoro.create(..., voice=v_blend)` for richer prosody with zero extra latency.
  - **F5-TTS CPU (`torch 2.10+` `torchcodec` fix)**: On CPU-only Linux hosts, `torchaudio.load()` fails trying to load CUDA-linked `libtorchcodec_image.so` (`libnvrtc.so`). Monkey-patch `torchaudio.load` with `soundfile.read` before calling `F5TTS(device="cpu").infer(..., nfe_step=16)`. F5-TTS clones the cadence/energy of a 5 s reference clip and naturally lands around `~155 Hz`, requiring only a gentle `+4.8 st` shift into 48 kHz RVC v2 models instead of `+14 st`.

## 7. Genre-Specific Synthesis & Production Recipes (`workflows/originals/`)
- **Drift Phonk / Heavy Overdrive Phonk** (`render_executive_drift_phonk.py`, `render_executive_drift_phonk_heavy.py` @ 148 BPM, F# Minor):
  - **Chromatic TR-808 Cowbell**: Dual square oscillators locked at the classic `800:540` (`1.4815:1`) metallic ratio; for Heavy Overdrive, stack `±6 cent` detuned dual voices, drive `tanh * 4.2`, boost `1.45 kHz`, and layer `-1 oct` downbeats + wide `+1 oct / +5th` power-chord cowbells in the Final Drop.
  - **Split-Band Blown-Out 808**: Pair a clean mono `<130 Hz` sub foundation with a heavily distorted (`drive 5.4–6.8`) `105–820 Hz` saw/square mid-bass growl layer so the 808 slams on both subs and laptop speakers.
  - **Memphis Vocals & Loudness**: Pitch archival speech `-2.5` to `-3.5 st` (and `-6.5 st` for a chopped-and-screwed outro) with megaphone saturation (`+10 dB` drive), machine-gun 1/16th pre-drop stutters into dead silence, pre-master soft bus clipper (`tanh * 1.25`), and `-5.0` to `-6.5 LUFS` mastering.
- **LapFox Trax / Renard Breakcore-Hardcore** (`render_x_minus_rave_lapfox.py` @ 185 BPM, E Minor / G Major):
  - **Breakcore + Hardcore Collision**: Pair synthesized dusty Amen breakbeats featuring pitch-swept 1/32nd & 1/64th snare drill rushes with distorted 4-on-the-floor Happy Hardcore/Gabber kicks, offbeat donk bass (`vital_bubblegum_donk`), offbeat `vital_pc_supersaw` chords, `vital_rave_screech` 16th-note Makina leads, and FluidSynth M1-style bright rave piano stabs (`program=1`).
  - **Sci-Fi Radio Mashcore Vocals**: Mix original dramatic radio speech (beat-locked countdown into both drops) with pitched-up `+5 / +7 st` squeaky Renard vocal stutters.
- **John Kenza / Melodic Future Bass** (`render_wicked_skies_john_kenza.py` @ 150 BPM / 75 half-time, F Minor / Ab Major):
  - **LFO-Swelling Supersaws**: Modulate wide `vital_pc_supersaw` 7th/9th chord stacks (`Fm9 → DbMaj7 → AbMaj7 → Eb6/9`) with rhythmic dotted-8th / 1/8th Future Bass volume swells + deep kick & Beat-3 snare sidechain (`82%`).
  - **Arrangement Polish**: Contrast lush `FluidR3_GM.sf2` Grand Piano + `vital_crystal_pluck` intros/breakdowns against gated `DragonflyPlateReverb` Beat-3 Future Bass snares, warm musical gliding 808 subs, and sub-2-cent pitch-locked Rubberband R3 vocal chops.
- **Soviet Post-Punk / Coldwave Mastering Targets** (verified via `reference_analyzer.py` on lossless FLAC references):
  - **Loudness & Dynamics**: `-5.4` to `-6.4 LUFS`, `8.2–9.2 dB` crest, `1.6–3.0 LU` LRA.
  - **Spectral Tilt (Lo-Fi Analog Midrange Focus — NOT an EDM smile curve!)**: Relative to `300–800 Hz = 0 dB`, real Soviet Post-Punk rolls off deep sub (`20–60 Hz ≈ -26 dB`, `60–120 Hz ≈ -8 to -14 dB`) AND high air (`5–10 kHz ≈ -20 to -22 dB`, `10–20 kHz ≈ -37 to -40 dB`), keeping energy concentrated in `120 Hz – 2.5 kHz`.
  - **Tight, Focused Stereo Image**: Pure mono `<150 Hz` (`side/mid ≈ -35 dB`, `corr ≈ 1.00`), narrow vintage stereo mids (`side/mid ≈ -14 dB`, `corr ≈ 0.92`), and controlled high stereo (`side/mid ≈ -9 to -10 dB`, `corr ≈ 0.77–0.84` — avoid negative-correlation super-wide chorus + EDM wideners!).
  - **Per-Stem Mix Balance (measured via `stem_dissector.py` + Demucs `htdemucs_6s`, using `soundfile` I/O to bypass CPU `torchaudio` `libnvrtc.so.13` errors)**:
    - **Drums**: `-9.5` to `-10.4 LUFS` below master (`~9–10%` energy share), high transient crest (`18.4–18.5 dB`), nearly mono (`Mid S/M ≈ -37 dB`, `Hi S/M ≈ -27 to -29 dB`), `~80%` energy in Low-Mid (`120–300 Hz`) + `~10%` Presence (`2–5 kHz`) — woody vintage drum machine, NOT booming `<120 Hz` sub-kick.
    - **Bass**: `-6.5` to `-8.0 LUFS` below master (`~19–24%` energy share), dead mono (`Mid S/M ≤ -41 dB`), `11–12.5 dB` crest, `73–88%` energy in Low-Mid (`120–300 Hz`).
    - **Chorus Guitar / Lead**: `-3.9` to `-6.7 LUFS` below master (`~22–34%` energy share), warm Mid-centric (`300–800 Hz`, 43–68%), subtle focused stereo (`Mid S/M ≈ -15 to -17 dB`, `Hi S/M ≈ -12.5 to -16 dB` — never `> 0 dB` Side/Mid!).
    - **Vocals (when present)**: `-4.6` to `-5.7 LUFS` below master (`~13–23%` energy share), Mid + Upper-Mid (`300 Hz–2 kHz`, ~82%), and the **widest** element in the mix via dark hall reverb (`Mid S/M ≈ -9 dB`, `Hi S/M ≈ -5.5 to -8.3 dB`).
  - **Stem-Dissected Remix & Found-Speech Integration** (`render_panelka_soviet_postpunk_v2.py`, `render_panelka_coldwar_vox.py`): Calibrating each stem's LUFS, spectral band focus, and M/S width *before* the master bus (woody mono LinnDrum, dead-mono `120–300 Hz` bass, mid-neck `-15.4 dB` S/M chorus guitar, and `-9.1 dB` S/M dark-hall English Cold War narration with smooth `-2.4 dB` RMS vocal-pocket ducking on guitar/synths) hits reference targets within `0.0–0.1 dB` without EDM smile-curve distortion.

## 8. Archival Speech Denoising & CPU PyTorch / Whisper Fixes
- **Two-Stage Archival Speech Cleanup (`Demucs -> DeepFilterNet3 -> NoiseGate`)**:
  - **Why Demucs alone is NOT enough:** `htdemucs` strips musical instruments/scores, but leaves broadband optical-film hiss, projector hum, and engine/room rumble inside the `vocals` stem (e.g. `SNR ≈ 8.0 dB`), which vocal compression and hall reverb then amplify between every word.
  - **Solution (`stem_dissector.denoise_speech_deepfilternet`):** Chain `htdemucs` → **DeepFilterNet3** (`atten_lim_db=45.0`, 30s chunks @ 48 kHz; drops noise floor by **`-25.6 dB`** and lifts SNR `8.0 → 30.9 dB` in ~4.5s on CPU) → pre-compression `pb.NoiseGate(threshold_db=-46.0, ratio=6.0, attack_ms=3.0, release_ms=180.0)` before any vocal drive or reverb.
- **`torchaudio 2.11+` + `DeepFilterNet` Compatibility Shim**: `deepfilternet` imports the removed `torchaudio.backend.common.AudioMetaData`. Inject a 3-line `sys.modules["torchaudio.backend.common"]` dataclass shim before `from df.enhance import enhance, init_df` (built into `denoise_speech_deepfilternet`).
- **`faster-whisper` + `PyAV` `metadata_errors` Crash**: On newer `av` builds, passing a file path string to `WhisperModel.transcribe()` fails with `TypeError: av.open() got an unexpected keyword argument 'metadata_errors'`. Always load audio with `soundfile.read()`, resample to 16 kHz mono via `scipy.signal.resample_poly`, and pass the `float32` numpy array directly to `model.transcribe(audio_16k, ...)`.
- **`DragonflyPlateReverb.vst3` Parameter Limit**: `low_cut_hz` has a hard upper bound of `200.0 Hz` — passing values `> 200.0` raises `ValueError` in `pedalboard`.
- **Automated Post-Render Whisper Word Verification (`vocal_qa.py`)**:
  - Always run `verify_vocal_transcript(stem_path, cues=...)` on rendered vocal stems to automatically catch clipped syllables, preceding-word bleed, over-gated consonants, or garbled TTS/RVC outputs (`PASS` threshold `>= 80%` word recall; verified `95.1%` recall / `7.3%` WER on *PANELKA v3.2*).
  - **Reverb-Wet Speech & Consonant Survival Rules**: Disable Silero VAD (`vad_filter=False`, `condition_on_previous_text=False`) when verifying hall-reverb vocals (VAD falsely drops wet phrases); give sliced spoken phrases **`+350–450 ms` trailing consonant tails**, keep vocal `LowpassFilter >= 6.4 kHz` (cutting at `4.5 kHz` clips `-ts`/`-sh` endings like *"facts"* → *"back"*), and use a `>= 180 ms` `NoiseGate` release so trailing sibilants are never truncated.

