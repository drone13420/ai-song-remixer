---
name: song-production-critic
description: Runs an independent, read-only music production and mastering critic subagent after rendering a track to audit loudness, stereo sub-bass mono, spectral balance, vocal presence/tuning, intro dead air, and technical hygiene using mix_critic.py and vocal_qa.py. Use whenever automating song production, verifying a new render/remix, or running a Render -> Audit -> Revise loop.
---

# Song Production Critic Workflow

Use this skill to automate quality control on every rendered track or remix in `ai-song-remixer`.

## 1. Define the `song-production-critic` Subagent (once per session)
Read [`.agents/agents/song-production-critic.md`](../../agents/song-production-critic.md) and register it via `define_subagent`:
- `name`: `song-production-critic`
- `enable_write_tools`: `true` (so it can run read-only DSP diagnostic commands like `mix_critic.py` and `vocal_qa.py`; its system prompt strictly forbids modifying any project files)
- `system_prompt`: contents of `.agents/agents/song-production-critic.md`

## 2. Export Matching QA Stems During Render
Whenever rendering a full track, export matched-scale stems alongside the master WAV/MP3:
- Full mastered mix (`<track>.wav`)
- Isolated vocal bus at final mix gain (`<track>_vox_only.wav`)
- Isolated instrumental mix (`<track>_inst_only.wav`)

## 3. Invoke the Critic & Iterate Until `PASS`
Invoke `song-production-critic` with:
- Paths to the rendered mix WAV, optional isolated vocal & instrumental WAVs, and the render script
- Target genre, target LUFS, target key/scale, and optional expected lyrics/transcript

If the critic returns **`VERDICT: REVISE`**:
1. Apply its concrete priority DSP fixes to the render script.
2. Re-render the track.
3. Re-audit with the same `song-production-critic` subagent via `send_message` until it returns **`VERDICT: PASS` (`>= 4.0 / 5.0` overall and every axis `>= 3`)**.

## 4. Inline Player Size Check
When building a self-contained HTML comparison player, transcode embedded preview MP3s to `128k` (mixes) / `96k` (stems) so 3–4 track players stay cleanly under the `20 MB` inline embed limit while keeping standalone master MP3s at `320k`.
