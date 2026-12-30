import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/diffsinger-test")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/rvc-test")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/ref_upload")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/gotye_stems")
import render_voice_showcase as rvs
import render_full_song as rfs
import render_synced_cover_v2 as rsc2
import render_gotye_cover as rgc

SR = 44100
HOP = 512
FRAME_SEC = HOP / SR
STEM_DIR = rgc.STEM_DIR
OUT_DIR = os.path.join(STEM_DIR, "autotune_test")
os.makedirs(OUT_DIR, exist_ok=True)

# D natural minor / F major pitch classes: D(2), E(4), F(5), G(7), A(9), Bb(10), C(0)
D_MINOR_PCS = np.array([0, 2, 4, 5, 7, 9, 10], dtype=np.float32)


def autotune_f0(
    f0_hz: np.ndarray,
    scale_pcs: np.ndarray = D_MINOR_PCS,
    strength: float = 0.85,
    glide_ms: float = 40.0,
) -> np.ndarray:
    """
    Scale-locked Auto-Tune on continuous F0 (86.13 Hz frame grid).
    - Snaps each frame's MIDI pitch toward the nearest pitch class in `scale_pcs`.
    - Smooths the target scale step with an exponential glide (`glide_ms`) so note transitions
      sound musical instead of robotic clicks.
    - Blends `strength` between original pitch and scale-locked target.
    """
    if strength <= 0.0:
        return f0_hz.copy()

    midi = 69.0 + 12.0 * np.log2(np.maximum(f0_hz, 20.0) / 440.0)
    # Build full table of valid scale MIDI notes from 24 to 96
    valid_notes = np.concatenate([scale_pcs + 12 * octv for octv in range(2, 9)])
    # Nearest scale note per frame
    idx = np.argmin(np.abs(midi[:, None] - valid_notes[None, :]), axis=1)
    target = valid_notes[idx].astype(np.float32)

    # Apply exponential glide filter to target steps (retune speed!)
    tau_frames = max(0.5, (glide_ms / 1000.0) / FRAME_SEC)
    alpha = 1.0 - np.exp(-1.0 / tau_frames)
    smoothed = np.empty_like(target)
    smoothed[0] = target[0]
    for i in range(1, len(target)):
        smoothed[i] = smoothed[i - 1] + alpha * (target[i] - smoothed[i - 1])

    tuned_midi = (1.0 - strength) * midi + strength * smoothed
    return rvs.midi_to_hz(tuned_midi).astype(np.float32)


def synth_chunk_with_autotune(
    pipe, chunk_words, f0_rmvpe, en_dict, overrides,
    shift_semitones=-12, lo_midi=60, hi_midi=75,
    pitch_steps=15, acoustic_steps=35,
    autotune_strength=0.0, glide_ms=40.0,
):
    pad_sec = 0.12
    t0 = max(0.0, chunk_words[0]["start"] - pad_sec)
    t1 = chunk_words[-1]["end"] + pad_sec

    items = []
    cur_t = t0
    last_midi = int(round((lo_midi + hi_midi) * 0.5))
    for w in chunk_words:
        m = rsc2.median_midi_in_window(f0_rmvpe, w["start"], w["end"], lo_midi, hi_midi)
        if m is not None:
            last_midi = m
            break

    for w in chunk_words:
        ws = max(cur_t, w["start"])
        we = max(ws + 0.06, w["end"])
        if ws - cur_t > 0.03:
            items.append({"phonemes": ["SP" if (ws - cur_t) > 0.18 else "AP"], "midi": 0, "dur_sec": ws - cur_t, "rest": True})
        syls = rfs.word_to_syllables(w["word"], en_dict, overrides)
        syl_dur = (we - ws) / len(syls)
        for si, phs in enumerate(syls):
            st = ws + si * syl_dur
            et = st + syl_dur
            m = rsc2.median_midi_in_window(f0_rmvpe, st, et, lo_midi, hi_midi)
            if m is None:
                m = rsc2.median_midi_in_window(f0_rmvpe, ws, we, lo_midi, hi_midi)
            if m is None:
                m = last_midi
            else:
                last_midi = m
            items.append({"phonemes": phs, "midi": int(np.clip(m + shift_semitones, 36, 80)), "dur_sec": syl_dur, "rest": False})
        cur_t = we
    if t1 > cur_t:
        items.append({"phonemes": ["SP"], "midi": 0, "dur_sec": t1 - cur_t, "rest": True})

    dur_tok, word_div, word_dur, ph_midi, note_midi, note_rest, note_dur = rvs.prep_note_tensors(items, lambda p: pipe.dur_ph[p])
    pit_tok, *_ = rvs.prep_note_tensors(items, lambda p: pipe.pit_ph[p])
    ac_tok, *_ = rvs.prep_note_tensors(items, lambda p: pipe.ac_ph[p])
    n_tokens, n_frames = len(ac_tok), sum(word_dur)
    dur_emb, pit_emb, ac_emb = pipe.emb_cache["tiger_electric"]

    enc, xm = pipe.s_dl.run(None, {"tokens": np.array([dur_tok], np.int64), "word_div": np.array([word_div], np.int64), "word_dur": np.array([word_dur], np.int64)})
    ph_dur = rvs.align_ph_dur(pipe.s_dur.run(None, {"encoder_out": enc, "x_masks": xm, "ph_midi": np.array([ph_midi], np.int64), "spk_embed": np.tile(dur_emb, (1, n_tokens, 1))})[0][0], word_div, word_dur)

    base_midi = np.repeat(np.array(note_midi, np.float32), note_dur)
    rest_mask = np.repeat(np.array(note_rest, bool), note_dur)
    pe, _ = pipe.s_pl.run(None, {"tokens": np.array([pit_tok], np.int64), "ph_dur": np.array([ph_dur], np.int64)})
    pp = pipe.s_pitch.run(None, {
        "encoder_out": pe, "ph_dur": np.array([ph_dur], np.int64),
        "note_midi": np.array([note_midi], np.float32), "note_rest": np.array([note_rest], bool),
        "note_dur": np.array([note_dur], np.int64), "pitch": base_midi[None, :],
        "expr": np.full((1, n_frames), 0.9, np.float32), "retake": np.ones((1, n_frames), bool),
        "spk_embed": np.tile(pit_emb, (1, n_frames, 1)), "steps": np.array(pitch_steps, np.int64),
    })[0][0]

    raw_f0_hz = rvs.midi_to_hz(np.clip(pp, 34.0, 88.0)).astype(np.float32)

    # --- AUTO-TUNE STAGE (prior to vocoder & RVC!) ---
    tuned_f0_hz = autotune_f0(raw_f0_hz, D_MINOR_PCS, strength=autotune_strength, glide_ms=glide_ms)

    # Measure mean pitch correction in cents
    diff_cents = np.abs(1200.0 * np.log2(tuned_f0_hz / np.maximum(raw_f0_hz, 1.0)))
    voiced_c = diff_cents[~rest_mask]
    mean_c = float(voiced_c.mean()) if len(voiced_c) else 0.0

    mel_10 = pipe.s_ac.run(None, {
        "tokens": np.array([ac_tok], np.int64), "durations": np.array([ph_dur], np.int64),
        "f0": tuned_f0_hz[None, :], "gender": np.zeros((1, n_frames), np.float32),
        "velocity": np.ones((1, n_frames), np.float32),
        "spk_embed": np.tile(ac_emb, (1, n_frames, 1)),
        "depth": np.array(0.6, np.float32), "steps": np.array(acoustic_steps, np.int64),
    })[0]
    mel_ln = (mel_10 * np.log(10.0)).astype(np.float32)
    wav = pipe.s_voc.run(None, {"mel": mel_ln, "f0": tuned_f0_hz[None, :]})[0][0]
    return wav, t0, tuned_f0_hz, rest_mask, mean_c


def main():
    t_all = time.time()
    _, kimbra_words = rgc.build_complete_word_lists()
    verse_words = [w for w in kimbra_words if w["start"] < 190.0]
    k_chunks = rgc.group_words(verse_words, max_gap=0.55, max_chunk_dur=13.5)
    kimbra_f0 = np.load(os.path.join(STEM_DIR, "kimbra_f0_rmvpe.npy"))
    inst_full, _ = sf.read(os.path.join(STEM_DIR, "gotye_instrumental.wav"), dtype="float32")

    pipe = rfs.FullSongVocalPipeline()
    en_dict, overrides = rfs.load_en_dict(set(pipe.ac_ph.keys()))
    overrides.update({
        "ache": [["ey", "k"]], "addicted": [["ax"], ["d", "ih", "k"], ["t", "ih", "d"]], "ahhhhhhhhhhh": [["aa"]],
        "believing": [["b", "ih"], ["l", "iy"], ["v", "ih", "ng"]], "collect": [["k", "ax"], ["l", "eh", "k", "t"]],
        "hung": [["hh", "ah", "ng"]], "resignation": [["r", "eh"], ["z", "ih", "g"], ["n", "ey"], ["sh", "ax", "n"]],
        "sadness": [["s", "ae", "d"], ["n", "ih", "s"]], "stoop": [["s", "t", "uw", "p"]], "stranger": [["s", "t", "r", "ey", "n"], ["jh", "er"]],
        "treat": [["t", "r", "iy", "t"]], "somebody": [["s", "ah", "m"], ["b", "aa"], ["d", "iy"]], "together": [["t", "ax"], ["g", "eh"], ["dh", "er"]],
        "remember": [["r", "ih"], ["m", "eh", "m"], ["b", "er"]], "company": [["k", "ah", "m"], ["p", "ax"], ["n", "iy"]],
        "happened": [["hh", "ae"], ["p", "ax", "n", "d"]], "nothing": [["n", "ah"], ["th", "ih", "ng"]], "records": [["r", "eh"], ["k", "er", "d", "z"]],
        "number": [["n", "ah", "m"], ["b", "er"]], "reading": [["r", "iy"], ["d", "ih", "ng"]], "wouldn't": [["w", "uh"], ["d", "ax", "n", "t"]],
        "didn't": [["d", "ih"], ["d", "ax", "n", "t"]], "i'd": [["ay", "d"]], "something": [["s", "ah", "m"], ["th", "ih", "ng"]],
        "over": [["ow"], ["v", "er"]], "lonely": [["l", "ow", "n"], ["l", "iy"]], "happy": [["hh", "ae"], ["p", "iy"]],
        "certain": [["s", "er"], ["t", "ax", "n"]], "admit": [["ax", "d"], ["m", "ih", "t"]], "even": [["iy"], ["v", "ax", "n"]],
        "myself": [["m", "ay"], ["s", "eh", "l", "f"]], "screwed": [["s", "k", "r", "uw", "d"]],
    })

    t_clip0, t_clip1 = 155.5, 189.0
    clip_len = int(round((t_clip1 - t_clip0) * SR))
    inst_seg = rvs.norm_rms(inst_full[int(round(t_clip0 * SR)) : int(round(t_clip0 * SR)) + clip_len], -14.0)
    fi, fo = int(0.4 * SR), int(0.8 * SR)
    inst_seg[:fi] *= np.linspace(0, 1, fi)[:, None]
    inst_seg[-fo:] *= np.linspace(1, 0, fo)[:, None]
    ir_l, ir_r = rvs.make_plate_ir(SR, rt60=1.5)

    hp_sos = butter(2, 95, btype="highpass", fs=SR, output="sos")
    mud_sos = butter(2, [180, 420], btype="bandpass", fs=SR, output="sos")
    pres_sos = butter(2, [2600, 5500], btype="bandpass", fs=SR, output="sos")
    air_sos = butter(2, 7500, btype="highpass", fs=SR, output="sos")

    def polish(x):
        y = sosfiltfilt(hp_sos, x).astype(np.float32)
        y = y - 0.22 * sosfiltfilt(mud_sos, y).astype(np.float32)
        y = y + 0.28 * sosfiltfilt(pres_sos, y).astype(np.float32)
        y = y + 0.20 * sosfiltfilt(air_sos, y).astype(np.float32)
        y = rvs.norm_rms(y, -13.0)
        return rfs.soft_comp(y, thresh=0.24, ratio=2.5)

    modes = [
        ("at_studio", "Studio Auto-Tune (80%, 45ms)", 0.80, 45.0),
        ("at_hard", "Hard Auto-Tune (100%, 15ms)", 1.00, 15.0),
    ]

    for key, label, strength, glide in modes:
        tm = time.time()
        print(f"\nRendering {label}...")
        rvc_bus = np.zeros(clip_len, dtype=np.float32)
        cents_log = []
        for idx, ch in enumerate(k_chunks, 1):
            wav_g, t_s, f0_hz, rest_mask, mean_c = synth_chunk_with_autotune(
                pipe, ch, kimbra_f0, en_dict, overrides,
                shift_semitones=-12, lo_midi=60, hi_midi=75,
                pitch_steps=15, acoustic_steps=35,
                autotune_strength=strength, glide_ms=glide,
            )
            cents_log.append(mean_c)
            wav_rvc = rsc2.convert_rvc_direct_f0(pipe, wav_g, f0_hz, rest_mask, f0_up_key=12, seed=400 + idx)
            fade = min(int(0.015 * SR), len(wav_rvc) // 4)
            if fade > 1:
                wav_rvc[:fade] *= np.linspace(0, 1, fade)
                wav_rvc[-fade:] *= np.linspace(1, 0, fade)
            wav_rvc = rvs.norm_rms(wav_rvc, -13.0)
            s0 = int(round((t_s - t_clip0) * SR))
            s1 = min(clip_len, s0 + len(wav_rvc))
            if s1 > max(0, s0):
                src0 = max(0, -s0)
                rvc_bus[max(0, s0) : s1] += wav_rvc[src0 : src0 + (s1 - max(0, s0))]

        pol = polish(rvc_bus)
        dry = rvs.norm_rms(pol, -14.0)
        pk = np.max(np.abs(dry))
        if pk > 0.92:
            dry *= 0.92 / pk
        sf.write(os.path.join(OUT_DIR, f"{key}_dry.mp3"), dry, SR, format="MP3", compression_level=0.75)

        lead = rvs.norm_rms(pol, -11.5)
        rl = fftconvolve(lead, ir_l, mode="full")[:clip_len]
        rr = fftconvolve(lead, ir_r, mode="full")[:clip_len]
        vox_st = np.stack([lead + 0.20 * rl, lead + 0.20 * rr], axis=1)
        mix = rvs.norm_rms(inst_seg + vox_st, -11.2)
        mix = (np.tanh(mix * 0.92) / np.tanh(0.92) * 0.94).astype(np.float32)
        sf.write(os.path.join(OUT_DIR, f"{key}_mix.mp3"), mix, SR, format="MP3", compression_level=0.75)
        print(f"  {key} done in {time.time()-tm:.1f}s | avg pitch correction = {np.mean(cents_log):.1f} cents")

    # Also save matching 'Off' (no autotune) mix & dry slice from v2 cover
    off_mix_all, _ = sf.read(os.path.join(rgc.ART_DIR, "gotye_diffsinger_rvc_v2_cover.mp3"), dtype="float32")
    off_dry_all, _ = sf.read(os.path.join(rgc.ART_DIR, "gotye_diffsinger_rvc_v2_vocals.mp3"), dtype="float32")
    s0 = int(round(t_clip0 * SR))
    sf.write(os.path.join(OUT_DIR, "at_off_mix.mp3"), off_mix_all[s0 : s0 + clip_len], SR, format="MP3", compression_level=0.75)
    sf.write(os.path.join(OUT_DIR, "at_off_dry.mp3"), off_dry_all[s0 : s0 + clip_len], SR, format="MP3", compression_level=0.75)
    print(f"\nAll 3 Auto-Tune variants saved in {time.time()-t_all:.1f}s!")


if __name__ == "__main__":
    main()
