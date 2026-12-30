import json
import os
import re
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve, resample_poly

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/diffsinger-test")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/rvc-test")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/ref_upload")
import render_voice_showcase as rvs
import render_full_song as rfs
import render_synced_cover as rsc

REF_DIR = rsc.REF_DIR
ART_DIR = rsc.ART_DIR
SR = 44100
HOP = 512
FRAME_SEC = HOP / SR


def median_midi_in_window(f0_100hz: np.ndarray, t0: float, t1: float, lo_midi: int, hi_midi: int):
    i0 = max(0, int(round(t0 * 100.0)))
    i1 = min(len(f0_100hz), max(i0 + 1, int(round(t1 * 100.0))))
    seg = f0_100hz[i0:i1]
    voiced = seg[seg > 65.0]
    if len(voiced) == 0:
        return None
    midi = float(np.median(69.0 + 12.0 * np.log2(voiced / 440.0)))
    # Fold stray octave errors into the singer's natural range
    while midi < lo_midi:
        midi += 12.0
    while midi > hi_midi:
        midi -= 12.0
    return int(round(midi))


def convert_rvc_direct_f0(pipe, wav_44k: np.ndarray, f0_86hz: np.ndarray, rest_mask_86hz: np.ndarray, f0_up_key: int = 12, seed: int = 42):
    """
    Run RVC v2 ONNX using the EXACT clean DiffSinger F0 curve (ZERO pyworld.harvest re-estimation!).
    """
    wav_16k = resample_poly(wav_44k.astype(np.float64), 16000, SR).astype(np.float32)
    feats = pipe.vec_sess.run(None, {"source": wav_16k[None, None, :]})[0]
    phone = np.repeat(feats, 2, axis=1).astype(np.float32)
    T = phone.shape[1]

    # Resample 86.13 Hz F0 & rest mask to exact 100 Hz RVC frame grid of length T
    x_old = np.linspace(0.0, 1.0, len(f0_86hz))
    x_new = np.linspace(0.0, 1.0, T)
    f0_100 = np.interp(x_new, x_old, f0_86hz).astype(np.float32)
    rest_100 = np.interp(x_new, x_old, rest_mask_86hz.astype(np.float32)) > 0.5

    f0_shifted = f0_100 * (2.0 ** (f0_up_key / 12.0))
    f0_shifted[rest_100] = 0.0

    rng = np.random.default_rng(seed)
    rnd = rng.standard_normal((1, 192, T)).astype(np.float32)
    out = pipe.rvc_sess.run(None, {
        "phone": phone,
        "phone_lengths": np.array([T], np.int64),
        "pitch": rfs.f0_to_coarse(f0_shifted)[None, :],
        "pitchf": f0_shifted.astype(np.float32)[None, :],
        "ds": np.array([0], np.int64),
        "rnd": rnd,
    })[0].squeeze().astype(np.float32)
    hop_out = int(round(len(out) / T))
    sr_rvc = hop_out * 100
    return resample_poly(out.astype(np.float64), SR, sr_rvc).astype(np.float32)


def synth_chunk_clean(pipe, chunk_words, f0_rmvpe, en_dict, overrides, shift_semitones=0, lo_midi=44, hi_midi=72, pitch_steps=15, acoustic_steps=35):
    """
    1. Extract exact per-syllable RMVPE median MIDI notes (clamped to singer range -> zero octave glitches!).
    2. Run TIGER's own dur.onnx + pitch.onnx -> silky-smooth, studio-tuned singing pitch curves & vibrato!
    3. Synthesize with TIGER acoustic.onnx + pc_tgm_hifigan_100.onnx, returning (wav, t0, f0_hz, rest_mask).
    """
    pad_sec = 0.12
    t0 = max(0.0, chunk_words[0]["start"] - pad_sec)
    t1 = chunk_words[-1]["end"] + pad_sec

    items = []
    cur_t = t0
    last_midi = int(round((lo_midi + hi_midi) * 0.5))
    # Pre-find first valid midi in chunk
    for w in chunk_words:
        m = median_midi_in_window(f0_rmvpe, w["start"], w["end"], lo_midi, hi_midi)
        if m is not None:
            last_midi = m
            break

    for w in chunk_words:
        ws = max(cur_t, w["start"])
        we = max(ws + 0.06, w["end"])
        if ws - cur_t > 0.03:
            items.append({"phonemes": ["SP" if (ws - cur_t) > 0.18 else "AP"], "midi": 0, "dur_sec": ws - cur_t, "rest": True})
        syls = rfs.word_to_syllables(w["word"], en_dict, overrides)
        n_s = len(syls)
        syl_dur = (we - ws) / n_s
        for si, phs in enumerate(syls):
            st = ws + si * syl_dur
            et = st + syl_dur
            m = median_midi_in_window(f0_rmvpe, st, et, lo_midi, hi_midi)
            if m is None:
                m = median_midi_in_window(f0_rmvpe, ws, we, lo_midi, hi_midi)
            if m is None:
                m = last_midi
            else:
                last_midi = m
            m_shifted = int(np.clip(m + shift_semitones, 36, 80))
            items.append({"phonemes": phs, "midi": m_shifted, "dur_sec": syl_dur, "rest": False})
        cur_t = we
    if t1 > cur_t:
        items.append({"phonemes": ["SP"], "midi": 0, "dur_sec": t1 - cur_t, "rest": True})

    dur_tok, word_div, word_dur, ph_midi, note_midi, note_rest, note_dur = rvs.prep_note_tensors(items, lambda p: pipe.dur_ph[p])
    pit_tok, *_ = rvs.prep_note_tensors(items, lambda p: pipe.pit_ph[p])
    ac_tok, *_ = rvs.prep_note_tensors(items, lambda p: pipe.ac_ph[p])
    n_tokens, n_frames = len(ac_tok), sum(word_dur)
    dur_emb, pit_emb, ac_emb = pipe.emb_cache["tiger_electric"]

    # 1. Duration
    enc, xm = pipe.s_dl.run(None, {
        "tokens": np.array([dur_tok], np.int64),
        "word_div": np.array([word_div], np.int64),
        "word_dur": np.array([word_dur], np.int64),
    })
    ph_dur = rvs.align_ph_dur(pipe.s_dur.run(None, {
        "encoder_out": enc, "x_masks": xm,
        "ph_midi": np.array([ph_midi], np.int64),
        "spk_embed": np.tile(dur_emb, (1, n_tokens, 1)),
    })[0][0], word_div, word_dur)

    # 2. Silky-smooth singing pitch curve via TIGER pitch.onnx!
    base_midi = np.repeat(np.array(note_midi, np.float32), note_dur)
    rest_mask = np.repeat(np.array(note_rest, bool), note_dur)
    pe, _ = pipe.s_pl.run(None, {"tokens": np.array([pit_tok], np.int64), "ph_dur": np.array([ph_dur], np.int64)})
    pp = pipe.s_pitch.run(None, {
        "encoder_out": pe, "ph_dur": np.array([ph_dur], np.int64),
        "note_midi": np.array([note_midi], np.float32),
        "note_rest": np.array([note_rest], bool),
        "note_dur": np.array([note_dur], np.int64),
        "pitch": base_midi[None, :],
        "expr": np.full((1, n_frames), 0.9, np.float32),
        "retake": np.ones((1, n_frames), bool),
        "spk_embed": np.tile(pit_emb, (1, n_frames, 1)),
        "steps": np.array(pitch_steps, np.int64),
    })[0][0]
    f0_hz = rvs.midi_to_hz(np.clip(pp, 34.0, 88.0)).astype(np.float32)

    # 3. Acoustic + PC-HiFiGAN 100
    mel_10 = pipe.s_ac.run(None, {
        "tokens": np.array([ac_tok], np.int64),
        "durations": np.array([ph_dur], np.int64),
        "f0": f0_hz[None, :],
        "gender": np.zeros((1, n_frames), np.float32),
        "velocity": np.ones((1, n_frames), np.float32),
        "spk_embed": np.tile(ac_emb, (1, n_frames, 1)),
        "depth": np.array(0.6, np.float32),
        "steps": np.array(acoustic_steps, np.int64),
    })[0]
    mel_ln = (mel_10 * np.log(10.0)).astype(np.float32)
    wav = pipe.s_voc.run(None, {"mel": mel_ln, "f0": f0_hz[None, :]})[0][0]
    return wav, t0, f0_hz, rest_mask


def main():
    t_all = time.time()
    raw_words = json.load(open(os.path.join(REF_DIR, "word_alignment.json")))
    f0_rmvpe = np.load(os.path.join(REF_DIR, "ref_f0_rmvpe_100hz.npy"))
    inst, sr = sf.read(os.path.join(REF_DIR, "ref_instrumental.wav"))
    assert sr == SR
    total_len = len(inst)

    pipe = rfs.FullSongVocalPipeline()
    en_dict, overrides = rfs.load_en_dict(set(pipe.ac_ph.keys()))
    overrides.update({
        "you've": [["y", "uw", "v"]],
        "till": [["t", "ih", "l"]],
        "want": [["w", "aa", "n", "t"]],
        "owlet": [["aw"], ["l", "ih", "t"]],
        "owlette": [["aw"], ["l", "ih", "t"]],
    })

    words = rsc.clean_and_fix_words(raw_words)
    chunks = rsc.group_into_chunks(words, max_gap=0.45, max_chunk_dur=13.5)
    print(f"Rendering {len(chunks)} chunks with RMVPE notes + TIGER pitch.onnx + direct-F0 RVC...")

    stolas_bus = np.zeros(total_len, dtype=np.float32)
    octavia_bus = np.zeros(total_len, dtype=np.float32)

    def place_on_bus(bus, wav, t_start):
        fade = min(int(0.015 * SR), len(wav) // 4)
        if fade > 1:
            wav[:fade] *= np.linspace(0, 1, fade)
            wav[-fade:] *= np.linspace(1, 0, fade)
        s0 = int(round(t_start * SR))
        s1 = min(total_len, s0 + len(wav))
        if s1 > s0:
            bus[s0:s1] += wav[: s1 - s0]

    for idx, ch in enumerate(chunks, 1):
        singer = ch[0]["singer"]
        ts = time.time()
        snippet = " ".join(w["word"] for w in ch[:5])
        if singer == "stolas":
            wav, t0, _, _ = synth_chunk_clean(pipe, ch, f0_rmvpe, en_dict, overrides, shift_semitones=0, lo_midi=43, hi_midi=69)
            wav = rvs.norm_rms(wav, -14.0)
            place_on_bus(stolas_bus, wav, t0)
        elif singer == "octavia":
            # Octavia's natural range: 55-74 (G3-D5); shift -12 into TIGER tenor (43-62), then RVC +12 with DIRECT F0!
            wav_guide, t0, f0_hz, rest_mask = synth_chunk_clean(pipe, ch, f0_rmvpe, en_dict, overrides, shift_semitones=-12, lo_midi=55, hi_midi=74)
            wav_rvc = convert_rvc_direct_f0(pipe, wav_guide, f0_hz, rest_mask, f0_up_key=12, seed=100 + idx)
            wav_rvc = rvs.norm_rms(wav_rvc, -14.0)
            place_on_bus(octavia_bus, wav_rvc, t0)
        else:  # duet finale: Stolas + Octavia locked together!
            wav_s, t0, _, _ = synth_chunk_clean(pipe, ch, f0_rmvpe, en_dict, overrides, shift_semitones=0, lo_midi=45, hi_midi=69)
            wav_s = rvs.norm_rms(wav_s, -15.0)
            place_on_bus(stolas_bus, wav_s, t0)

            wav_g, _, f0_g, rm_g = synth_chunk_clean(pipe, ch, f0_rmvpe, en_dict, overrides, shift_semitones=-12, lo_midi=55, hi_midi=74)
            wav_o = convert_rvc_direct_f0(pipe, wav_g, f0_g, rm_g, f0_up_key=12, seed=200 + idx)
            wav_o = rvs.norm_rms(wav_o, -14.5)
            place_on_bus(octavia_bus, wav_o, t0)

        print(f"[{idx:2d}/{len(chunks)}] {singer:7s} [{ch[0]['start']:6.2f}-{ch[-1]['end']:6.2f}s] {snippet!r:35s} ({time.time()-ts:4.1f}s)")

    # Polish vocal buses with Studio Rock EQ + Compression
    hp_sos = butter(2, 95, btype="highpass", fs=SR, output="sos")
    mud_sos = butter(2, [180, 420], btype="bandpass", fs=SR, output="sos")
    pres_sos = butter(2, [2600, 5500], btype="bandpass", fs=SR, output="sos")
    air_sos = butter(2, 7500, btype="highpass", fs=SR, output="sos")

    def polish_vocal(x, mud_cut=0.28, pres_boost=0.34, air_boost=0.22):
        y = sosfiltfilt(hp_sos, x).astype(np.float32)
        y = y - mud_cut * sosfiltfilt(mud_sos, y).astype(np.float32)
        y = y + pres_boost * sosfiltfilt(pres_sos, y).astype(np.float32)
        y = y + air_boost * sosfiltfilt(air_sos, y).astype(np.float32)
        y = rvs.norm_rms(y, -13.5)
        return rfs.soft_comp(y, thresh=0.22, ratio=2.6)

    s_pol = polish_vocal(stolas_bus, mud_cut=0.30, pres_boost=0.35, air_boost=0.22)
    o_pol = polish_vocal(octavia_bus, mud_cut=0.22, pres_boost=0.28, air_boost=0.20)

    ir_l, ir_r = rvs.make_plate_ir(SR, rt60=1.45)
    s_lead = rvs.norm_rms(s_pol, -11.8)
    o_lead = rvs.norm_rms(o_pol, -11.5)

    s_rl = fftconvolve(s_lead, ir_l, mode="full")[:total_len]
    s_rr = fftconvolve(s_lead, ir_r, mode="full")[:total_len]
    o_rl = fftconvolve(o_lead, ir_l, mode="full")[:total_len]
    o_rr = fftconvolve(o_lead, ir_r, mode="full")[:total_len]

    vox_stereo = np.stack([
        0.95 * s_lead + 0.88 * o_lead + 0.18 * (s_rl + o_rl),
        0.88 * s_lead + 0.95 * o_lead + 0.18 * (s_rr + o_rr),
    ], axis=1).astype(np.float32)

    inst_norm = rvs.norm_rms(inst.astype(np.float32), -14.2)
    mix = inst_norm + vox_stereo
    mix = rvs.norm_rms(mix, -11.2)
    mix = (np.tanh(mix * 0.92) / np.tanh(0.92) * 0.94).astype(np.float32)

    end_samp = min(total_len, int(202.0 * SR))
    mix = mix[:end_samp]
    fo = int(2.5 * SR)
    mix[-fo:] *= np.linspace(1, 0, fo)[:, None]

    vox_dry = rvs.norm_rms(((s_lead + o_lead) * 0.72)[:end_samp], -14.0)
    pk = np.max(np.abs(vox_dry))
    if pk > 0.92:
        vox_dry *= 0.92 / pk

    out_mix = os.path.join(ART_DIR, "what_went_wrong_synced_v2.mp3")
    out_dry = os.path.join(ART_DIR, "what_went_wrong_synced_v2_vocals.mp3")
    sf.write(out_mix, mix, SR, format="MP3", compression_level=0.75)
    sf.write(out_dry, vox_dry.astype(np.float32), SR, format="MP3", compression_level=0.75)

    print(f"\nSaved v2 clean cover: {out_mix} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mix)/1e6:.2f} MB)")
    print(f"Saved v2 vocals:      {out_dry} ({os.path.getsize(out_dry)/1e6:.2f} MB)")
    print(f"Total wall time: {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
