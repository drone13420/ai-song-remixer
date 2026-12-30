import json
import os
import re
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/diffsinger-test")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/rvc-test")
sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/ref_upload")
import render_voice_showcase as rvs
import render_full_song as rfs
import render_synced_cover_v2 as rsc2

STEM_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/gotye_stems"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b"
SR = 44100


def group_words(words, max_gap=0.55, max_chunk_dur=13.5):
    chunks, cur = [], []
    for w in words:
        if not cur:
            cur = [w]
            continue
        gap = w["start"] - cur[-1]["end"]
        dur = w["end"] - cur[0]["start"]
        if gap <= max_gap and dur <= max_chunk_dur:
            cur.append(w)
        else:
            chunks.append(cur)
            cur = [w]
    if cur:
        chunks.append(cur)
    return chunks


def build_complete_word_lists():
    wally_raw = json.load(open(os.path.join(STEM_DIR, "wally_words.json")))
    kimbra_verse = json.load(open(os.path.join(STEM_DIR, "kimbra_words_full.json")))
    patched = json.load(open(os.path.join(STEM_DIR, "patched_windows.json")))

    # --- Patch Wally ---
    # 1. Keep Verse 1 & 2 (< 94.0s)
    w_before_c1 = [w for w in wally_raw if w["start"] < 94.0]
    # 2. Extract Chorus 2 opening ("You didn't have to cut me off / Make out like it never happened and that we were nothing")
    #    at 186.55-193.33s and fix "Now" -> "and that"
    c2_open = []
    for w in wally_raw:
        if 186.0 <= w["start"] <= 193.8:
            if w["word"].strip().lower() == "now":
                mid = round((w["start"] + w["end"]) * 0.5, 3)
                c2_open.append({"word": "and", "start": w["start"], "end": mid, "midi": w["midi"]})
                c2_open.append({"word": "that", "start": mid, "end": w["end"], "midi": w["midi"]})
            else:
                c2_open.append(dict(w))

    # 3. Build Chorus 1 opening (97.20-104.42s) using exact relative word timings from Chorus 2!
    c1_shift = 97.20 - c2_open[0]["start"]
    c1_open = [
        {"word": w["word"], "start": round(w["start"] + c1_shift, 3), "end": round(w["end"] + c1_shift, 3), "midi": w["midi"]}
        for w in c2_open
    ]
    # Prepend "But" pick-up right before "You" if helpful
    c1_open.insert(0, {"word": "But", "start": 96.95, "end": 97.20, "midi": 59.0})
    c2_open_fixed = [{"word": "But", "start": round(c2_open[0]["start"] - 0.25, 3), "end": c2_open[0]["start"], "midi": 59.0}] + c2_open

    # 4. Keep rest of Chorus 1 (104.8s - 186.0s) and rest of Chorus 2 (193.8s - 213.0s)
    w_mid1 = [w for w in wally_raw if 104.8 <= w["start"] < 186.0]
    w_mid2 = [w for w in wally_raw if 193.8 <= w["start"] < 213.0]

    # 5. Complete Wally Outro from patched_windows.json (213.0s - 243.0s), deduping rapid end echoes
    w_outro = []
    for w in patched["w_out"]:
        if w["start"] > 241.9:
            continue
        w_outro.append(w)

    wally_complete = w_before_c1 + c1_open + w_mid1 + c2_open_fixed + w_mid2 + w_outro
    wally_complete.sort(key=lambda x: x["start"])

    # --- Patch Kimbra ---
    # Keep her full verse (156.28 - 187.98s including the A4 belt!) + add her outro echoes (216 - 242s)
    kimbra_outro = [
        {"word": "I", "start": 216.65, "end": 216.95, "midi": 69.0},
        {"word": "used", "start": 216.95, "end": 217.35, "midi": 69.0},
        {"word": "to", "start": 217.35, "end": 217.65, "midi": 67.0},
        {"word": "know", "start": 217.65, "end": 218.55, "midi": 65.0},
        {"word": "That", "start": 221.80, "end": 222.05, "midi": 64.0},
        {"word": "I", "start": 222.05, "end": 222.35, "midi": 65.0},
        {"word": "used", "start": 222.35, "end": 222.70, "midi": 65.0},
        {"word": "to", "start": 222.70, "end": 222.95, "midi": 64.0},
        {"word": "know", "start": 222.95, "end": 223.65, "midi": 64.0},
        {"word": "I", "start": 226.40, "end": 226.65, "midi": 69.0},
        {"word": "used", "start": 226.65, "end": 227.00, "midi": 69.0},
        {"word": "to", "start": 227.00, "end": 227.30, "midi": 67.0},
        {"word": "know", "start": 227.30, "end": 228.10, "midi": 65.0},
        {"word": "Somebody", "start": 240.70, "end": 242.10, "midi": 68.0},
    ]
    kimbra_complete = kimbra_verse + kimbra_outro
    kimbra_complete.sort(key=lambda x: x["start"])
    return wally_complete, kimbra_complete


def main():
    t0 = time.time()
    inst, sr = sf.read(os.path.join(STEM_DIR, "gotye_instrumental.wav"), dtype="float32")
    assert sr == SR
    total_len = len(inst)

    wally_words, kimbra_words = build_complete_word_lists()
    wally_f0 = np.load(os.path.join(STEM_DIR, "wally_f0_rmvpe.npy"))
    kimbra_f0 = np.load(os.path.join(STEM_DIR, "kimbra_f0_rmvpe.npy"))

    pipe = rfs.FullSongVocalPipeline()
    en_dict, overrides = rfs.load_en_dict(set(pipe.ac_ph.keys()))
    overrides.update({
        "ache": [["ey", "k"]],
        "addicted": [["ax"], ["d", "ih", "k"], ["t", "ih", "d"]],
        "ahhhhhhhhhhh": [["aa"]],
        "believing": [["b", "ih"], ["l", "iy"], ["v", "ih", "ng"]],
        "collect": [["k", "ax"], ["l", "eh", "k", "t"]],
        "hung": [["hh", "ah", "ng"]],
        "resignation": [["r", "eh"], ["z", "ih", "g"], ["n", "ey"], ["sh", "ax", "n"]],
        "sadness": [["s", "ae", "d"], ["n", "ih", "s"]],
        "stoop": [["s", "t", "uw", "p"]],
        "stranger": [["s", "t", "r", "ey", "n"], ["jh", "er"]],
        "treat": [["t", "r", "iy", "t"]],
        "somebody": [["s", "ah", "m"], ["b", "aa"], ["d", "iy"]],
        "together": [["t", "ax"], ["g", "eh"], ["dh", "er"]],
        "remember": [["r", "ih"], ["m", "eh", "m"], ["b", "er"]],
        "company": [["k", "ah", "m"], ["p", "ax"], ["n", "iy"]],
        "happened": [["hh", "ae"], ["p", "ax", "n", "d"]],
        "nothing": [["n", "ah"], ["th", "ih", "ng"]],
        "records": [["r", "eh"], ["k", "er", "d", "z"]],
        "number": [["n", "ah", "m"], ["b", "er"]],
        "reading": [["r", "iy"], ["d", "ih", "ng"]],
        "wouldn't": [["w", "uh"], ["d", "ax", "n", "t"]],
        "didn't": [["d", "ih"], ["d", "ax", "n", "t"]],
        "i'd": [["ay", "d"]],
        "something": [["s", "ah", "m"], ["th", "ih", "ng"]],
        "over": [["ow"], ["v", "er"]],
        "lonely": [["l", "ow", "n"], ["l", "iy"]],
        "happy": [["hh", "ae"], ["p", "iy"]],
        "certain": [["s", "er"], ["t", "ax", "n"]],
        "admit": [["ax", "d"], ["m", "ih", "t"]],
        "even": [["iy"], ["v", "ax", "n"]],
        "myself": [["m", "ay"], ["s", "eh", "l", "f"]],
        "screwed": [["s", "k", "r", "uw", "d"]],
    })

    for w in wally_words + kimbra_words:
        rfs.word_to_syllables(w["word"], en_dict, overrides)

    w_chunks = group_words(wally_words, max_gap=0.55, max_chunk_dur=13.5)
    k_chunks = group_words(kimbra_words, max_gap=0.55, max_chunk_dur=13.5)
    print(f"Complete lyrics validated: {len(wally_words)} Wally words ({len(w_chunks)} chunks) & {len(kimbra_words)} Kimbra words ({len(k_chunks)} chunks)!")

    wally_bus = np.zeros(total_len, dtype=np.float32)
    kimbra_bus = np.zeros(total_len, dtype=np.float32)

    def place(bus, wav, t_start):
        fade = min(int(0.015 * SR), len(wav) // 4)
        if fade > 1:
            wav[:fade] *= np.linspace(0, 1, fade)
            wav[-fade:] *= np.linspace(1, 0, fade)
        s0 = int(round(t_start * SR))
        s1 = min(total_len, s0 + len(wav))
        if s1 > s0:
            bus[s0:s1] += wav[: s1 - s0]

    import test_autotune_stage as tas

    for idx, ch in enumerate(w_chunks, 1):
        ts = time.time()
        snippet = " ".join(w["word"] for w in ch[:6])
        is_chorus = ch[0]["start"] > 93.5
        lo_m, hi_m = (56, 72) if is_chorus else (46, 60)
        wav, t_s, _, _, _ = tas.synth_chunk_with_autotune(
            pipe, ch, wally_f0, en_dict, overrides,
            shift_semitones=0, lo_midi=lo_m, hi_midi=hi_m,
            pitch_steps=15, acoustic_steps=35,
            autotune_strength=1.0, glide_ms=15.0,
        )
        wav = rvs.norm_rms(wav, -12.5 if is_chorus else -15.5)
        place(wally_bus, wav, t_s)
        print(f"[Wally  {idx:2d}/{len(w_chunks)}] [{ch[0]['start']:6.2f}-{ch[-1]['end']:6.2f}s] {snippet!r:40s} ({time.time()-ts:4.1f}s)")

    for idx, ch in enumerate(k_chunks, 1):
        ts = time.time()
        snippet = " ".join(w["word"] for w in ch[:6])
        wav_g, t_s, f0_hz, rest_mask, _ = tas.synth_chunk_with_autotune(
            pipe, ch, kimbra_f0, en_dict, overrides,
            shift_semitones=-12, lo_midi=60, hi_midi=75,
            pitch_steps=15, acoustic_steps=35,
            autotune_strength=1.0, glide_ms=15.0,
        )
        wav_rvc = rsc2.convert_rvc_direct_f0(pipe, wav_g, f0_hz, rest_mask, f0_up_key=12, seed=300 + idx)
        wav_rvc = rvs.norm_rms(wav_rvc, -13.0)
        place(kimbra_bus, wav_rvc, t_s)
        print(f"[Kimbra {idx:2d}/{len(k_chunks)}] [{ch[0]['start']:6.2f}-{ch[-1]['end']:6.2f}s] {snippet!r:40s} ({time.time()-ts:4.1f}s)")

    hp_sos = butter(2, 95, btype="highpass", fs=SR, output="sos")
    mud_sos = butter(2, [180, 420], btype="bandpass", fs=SR, output="sos")
    pres_sos = butter(2, [2600, 5500], btype="bandpass", fs=SR, output="sos")
    air_sos = butter(2, 7500, btype="highpass", fs=SR, output="sos")

    def polish(x, mud_cut=0.28, pres_boost=0.34, air_boost=0.22):
        y = sosfiltfilt(hp_sos, x).astype(np.float32)
        y = y - mud_cut * sosfiltfilt(mud_sos, y).astype(np.float32)
        y = y + pres_boost * sosfiltfilt(pres_sos, y).astype(np.float32)
        y = y + air_boost * sosfiltfilt(air_sos, y).astype(np.float32)
        y = rvs.norm_rms(y, -13.0)
        return rfs.soft_comp(y, thresh=0.24, ratio=2.5)

    w_pol = polish(wally_bus, mud_cut=0.30, pres_boost=0.35, air_boost=0.22)
    k_pol = polish(kimbra_bus, mud_cut=0.22, pres_boost=0.28, air_boost=0.20)

    ir_l, ir_r = rvs.make_plate_ir(SR, rt60=1.55)
    w_lead = rvs.norm_rms(w_pol, -11.5)
    k_lead = rvs.norm_rms(k_pol, -11.5)

    w_rl = fftconvolve(w_lead, ir_l, mode="full")[:total_len]
    w_rr = fftconvolve(w_lead, ir_r, mode="full")[:total_len]
    k_rl = fftconvolve(k_lead, ir_l, mode="full")[:total_len]
    k_rr = fftconvolve(k_lead, ir_r, mode="full")[:total_len]

    vox_stereo = np.stack([
        0.95 * w_lead + 0.90 * k_lead + 0.20 * (w_rl + k_rl),
        0.90 * w_lead + 0.95 * k_lead + 0.20 * (w_rr + k_rr),
    ], axis=1).astype(np.float32)

    inst_norm = rvs.norm_rms(inst, -14.0)
    mix = inst_norm + vox_stereo
    mix = rvs.norm_rms(mix, -11.2)
    mix = (np.tanh(mix * 0.92) / np.tanh(0.92) * 0.94).astype(np.float32)

    vox_dry = rvs.norm_rms((w_lead + k_lead) * 0.72, -14.0)
    pk = np.max(np.abs(vox_dry))
    if pk > 0.92:
        vox_dry *= 0.92 / pk

    out_mix = os.path.join(ART_DIR, "gotye_hard_autotune_cover.mp3")
    out_dry = os.path.join(ART_DIR, "gotye_hard_autotune_vocals.mp3")
    sf.write(out_mix, mix, SR, format="MP3", compression_level=0.75)
    sf.write(out_dry, vox_dry.astype(np.float32), SR, format="MP3", compression_level=0.75)

    print(f"\nSaved complete v2 cover: {out_mix} ({len(mix)/SR:.2f}s, {os.path.getsize(out_mix)/1e6:.2f} MB)")
    print(f"Saved complete vocals:   {out_dry} ({os.path.getsize(out_dry)/1e6:.2f} MB)")
    print(f"Total render time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
