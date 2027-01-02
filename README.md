# ai-song-remixer

> Clankers got my daw, switching to analog audio workstation!

CPU-friendly open-source AI vocal synthesis, RVC voice conversion, headless VST3 synthesizers/FX, TidalCycles/Strudel algorave patterns, and stem-synced remix/original production workflows.

Built for programmatic / agent-driven music production using Python, Spotify `Pedalboard`, real Linux VST3 plugins (**Vital**, **Dragonfly Reverb**, **ZamAudio**), **Csound 6.18**, **FluidSynth**, **TidalCycles / Strudel**, WORLD vocoder, FFmpeg, and ONNX Runtime (no GPU required).

## Repository Layout

- **`src/ai_song_remixer/`** — Reusable Python audio production library:
  - [`sync.py`](src/ai_song_remixer/sync.py): Stem downbeat detection, pitch-preserving `ffmpeg atempo` stretching, and automatic WSOLA buffer-latency calibration (`< 3 ms` grid lock).
  - [`synth.py`](src/ai_song_remixer/synth.py): Custom modular CPU synthesizer engine (PolyBLEP oscillators, resonant SVF, fractional-delay Karplus-Strong harp, 4-Op DX7 FM EP, Roland Juno-106 stereo BBD chorus, 6-oscillator 909 metallic hats).
  - [`vital_engine.py`](src/ai_song_remixer/vital_engine.py): Headless driver for real **Vital** (`vitalium.vst3`, 772 parameters) via Spotify `Pedalboard` with 4 custom wavetable patches.
  - [`external_synths.py`](src/ai_song_remixer/external_synths.py): Headless drivers for **Csound 6.18** (`moogladder`, `zdf_ladder`, `wgpluck2`, `reverbsc`) and **FluidSynth** (`FluidR3_GM.sf2`).
  - [`mastering.py`](src/ai_song_remixer/mastering.py): Studio VST3 FX & 6-stage mastering chain (`ZamDelay`, `DragonflyPlate/Hall`, Mid/Side imaging, `ZamAutoSat`, `ZaMultiCompX2`, `ZamEQ2`, `pyloudnorm` LUFS calibration, `Pedalboard` Limiter) with auto dual-mono VST3 support.
  - [`vocal_align.py`](src/ai_song_remixer/vocal_align.py): Phoneme/word-timed rap & singing alignment engine (`@step[:pitch]` inline beat-grid DSL, `faster-whisper` word extraction + RMS onset refinement, single-pass Rubberband R2 `--timemap` + `--pitchmap` groove warping with MPC swing & Beat-2/4 snare accents).
  - [`rvc_engine.py`](src/ai_song_remixer/rvc_engine.py): CPU ONNX RVC v1/v2 voice conversion engine (ContentVec-768/256 auto-detection, neural `rmvpe.onnx` pitch tracking with median despiking, native RMVPE-stage hard Auto-Tune scale quantization, auto-register matching, `rms_mix_rate` envelope preservation, and `>4.8 kHz` consonant recovery).
  - [`f5_engine.py`](src/ai_song_remixer/f5_engine.py): Reusable **F5-TTS** zero-shot prosody cloning engine with swappable reference-prosody presets (`dramatic_radio`, `hype_speech`, `studio_vocal`), automatic disk caching, inline `@step[:pitch]` DSL stripping, CPU `torchaudio.load` patching, and isolated-venv subprocess execution.
  - [`graph.py`](src/ai_song_remixer/graph.py): Declarative audio toolchain node graph (`ChainGraph`) & self-contained Blender-style HTML viewer compiler with pan/zoom SVG Bezier wires, click-to-probe intermediate node audio taps, and synced multi-recipe A/B/C/D switching.
  - [`reference_analyzer.py`](src/ai_song_remixer/reference_analyzer.py): Reference track mastering dissector (ITU-R BS.1770-4 LUFS/LRA/crest, 8-band spectral tilt, per-band M/S stereo width & correlation) + 6-band musical reference EQ & loudness matcher (`match_master_to_reference`).
  - [`stem_dissector.py`](src/ai_song_remixer/stem_dissector.py): Open-source **Demucs (`htdemucs_6s` / `htdemucs`)** stem separation, per-stem mastering dissection (`dissect_stems`, `compare_stem_dissections`), and **DeepFilterNet3** neural archival speech denoising (`denoise_speech_deepfilternet`, `+22.9 dB` SNR cleanup).
  - [`vocal_qa.py`](src/ai_song_remixer/vocal_qa.py): Post-render **Whisper (`faster-whisper`)** vocal intelligibility & word-verification QA (`verify_vocal_transcript`, `format_qa_summary`) checking whole-track & per-cue Word Recall %, WER, and missing words on both isolated vocal stems and full mixes.
  - [`mix_critic.py`](src/ai_song_remixer/mix_critic.py): Objective DSP mix & mastering auditor measuring LUFS/crest/peak/clipping, `<150 Hz` sub-bass stereo correlation, 6-band spectral balance, vocal-to-instrumental & `1.5–5 kHz` presence ratios, pitch-class chroma lock, DC offset, intro dead air, and silence gaps.
  - [`glitch_fx.py`](src/ai_song_remixer/glitch_fx.py): 16-effect CPU glitch, spectral, tempo-delay, and micro-buffer DSP engine + post-RVC hyperpop vocal chains (`process_hyperpop_vocal`) and 28-band stereo darkwave channel vocoder (`apply_darkwave_vocoder`).
- **`.agents/`** — Automated QA subagent & workspace skill:
  - [`agents/song-production-critic.md`](.agents/agents/song-production-critic.md): Independent, read-only mastering & production critic subagent definition (6-axis 1–5 rubric, `PASS / REVISE` gate, backed by `mix_critic.py` & `vocal_qa.py`).
  - [`skills/song-production-critic/SKILL.md`](.agents/skills/song-production-critic/SKILL.md): Workspace-discoverable skill automating the `Render -> Audit -> Revise -> PASS` production loop.
- **`tidal_runner/`** — Node.js **TidalCycles / Strudel** (`@strudel/core`, `@strudel/mini`) pattern evaluator (`eval_pattern.mjs`) exporting cycle-accurate JSON haps.
- **`workflows/`**:
  - `vocal_cover/`: End-to-end CPU ONNX vocal cover pipeline (`Kim_Vocal_2` -> `rmvpe` -> `faster-whisper` -> DiffSinger TIGER + PC-HiFiGAN -> 100% Hard Auto-Tune -> HuBERT + Direct-F0 RVC v2).
  - `vocal_fx/`: 7-chain loudness-matched (`-14.0 LUFS`) VST3 & DSP vocal effects lab (`render_vocal_fx_lab.py`).
  - `diffsinger/`: OpenVPI DiffSinger ONNX voicebank comparison & showcase scripts.
  - `remixes/`: Nightcore (varispeed `+3 st`), Melbourne Bounce (128 BPM), Custom Synth Bounce, Csound+FluidSynth, VST3 Mastering A/B, TidalCycles/Strudel (140 BPM), Real Vital VST3, Hyperpop/Glitchcore (150 BPM), and 134 BPM G-Minor Trance-Darkwave remixes (Original, RVC v2, Hard Auto-Tune RVC v2, and Mr.Kitty Vocoder).
  - `originals/`: Original tracks built from free sample archives & Vital VST3 — including *Wrong Number (Op. 69)*, *Plastic Candy* (158 BPM PC Music), *Better Days* (bar-locked acapella PC Music), *Main Engine Start* (Apollo 11 found-speech), *Executive Drift* & *Overdrive* (148 BPM Drift Phonk), *X Minus Rave* (185 BPM LapFox/Renard Breakcore-Hardcore), *Wicked Skies* (150 BPM John Kenza Future Bass), and *PANELKA (BLOK 7)* v1–v3 (142 BPM Soviet Post-Punk stem-dissected remix + DeepFilterNet3-cleaned 1960 Cold War English found-speech).
- **`docs/PIPELINE_NOTES.md`** — Hard-won DSP, VST3 parameter, ONNX model, and stem-sync lessons.

## Quick Start

```bash
# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# System audio engines & Linux VST3 plugins (Ubuntu/Debian)
sudo apt-get install -y ffmpeg csound fluidsynth fluid-soundfont-gm \
  dragonfly-reverb-vst3 zam-plugins rubberband-cli

# Optional: Node.js TidalCycles / Strudel pattern runner
cd tidal_runner && npm install
```

To use **Vital (`vitalium.vst3`)** headlessly with `vital_engine.py`, extract `vitalium.vst3` from KXStudio's `vitalium-vst` package into `~/.vst3/vitalium.vst3`.
