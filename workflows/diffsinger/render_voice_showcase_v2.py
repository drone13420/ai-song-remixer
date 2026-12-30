import json
import os
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve

import render_voice_showcase as rvs

ROOT = rvs.ROOT
SCRATCH = rvs.SCRATCH
SR = rvs.SR
BAR = rvs.BAR

PC_VOCODER_PATH = os.path.join(ROOT, "indigo/dsvocoder/pc_tgm_hifigan_100.onnx")


def synth_chiaki_v2(notes, voc_sess, gender_shift=0.0):
    base = os.path.join(ROOT, "chiaki/Chiaki")
    ph_map = json.load(open(os.path.join(base, "files/phonemes.json")))
    en_lang_id = 3

    def map_ph(p):
        return ph_map[f"en/{p}"] if f"en/{p}" in ph_map else ph_map[p]

    tokens, word_div, word_dur, ph_midi, note_midi, note_rest, note_dur = rvs.prep_note_tensors(notes, map_ph)
    n_tokens, n_frames = len(tokens), sum(word_dur)
    langs = [0 if p in (ph_map["SP"], ph_map["AP"]) else en_lang_id for p in tokens]

    dur_emb = np.fromfile(os.path.join(base, "dsdur/embeds/chiaki.emb"), np.float32)
    pit_emb = np.fromfile(os.path.join(base, "dspitch/embeds/chiaki.emb"), np.float32)
    var_emb = np.fromfile(os.path.join(base, "dsvariance/embeds/chiaki.emb"), np.float32)
    ac_emb = np.fromfile(os.path.join(base, "embeds/chiaki.emb"), np.float32)

    s_dl = ort.InferenceSession(os.path.join(base, "files/linguistic-dur.onnx"), providers=["CPUExecutionProvider"])
    s_dur = ort.InferenceSession(os.path.join(base, "files/dur.onnx"), providers=["CPUExecutionProvider"])
    enc, xm = s_dl.run(None, {
        "tokens": np.array([tokens], np.int64), "languages": np.array([langs], np.int64),
        "word_div": np.array([word_div], np.int64), "word_dur": np.array([word_dur], np.int64),
    })
    ph_dur = rvs.align_ph_dur(s_dur.run(None, {
        "encoder_out": enc, "x_masks": xm, "ph_midi": np.array([ph_midi], np.int64),
        "spk_embed": np.tile(dur_emb, (1, n_tokens, 1)),
    })[0][0], word_div, word_dur)

    base_midi = np.repeat(np.array(note_midi, np.float32), note_dur)
    s_pl = ort.InferenceSession(os.path.join(base, "files/linguistic-pitch.onnx"), providers=["CPUExecutionProvider"])
    s_pitch = ort.InferenceSession(os.path.join(base, "files/pitch.onnx"), providers=["CPUExecutionProvider"])
    p_enc, _ = s_pl.run(None, {
        "tokens": np.array([tokens], np.int64), "languages": np.array([langs], np.int64),
        "ph_dur": np.array([ph_dur], np.int64),
    })
    pitch_pred = s_pitch.run(None, {
        "encoder_out": p_enc, "ph_dur": np.array([ph_dur], np.int64),
        "note_midi": np.array([note_midi], np.float32), "note_dur": np.array([note_dur], np.int64),
        "pitch": base_midi[None, :], "expr": np.ones((1, n_frames), np.float32),
        "retake": np.ones((1, n_frames), bool), "spk_embed": np.tile(pit_emb, (1, n_frames, 1)),
        "steps": np.array(15, np.int64),
    })[0][0]
    midi_curve = np.clip(pitch_pred, 36.0, 96.0).astype(np.float32)
    f0_hz = rvs.midi_to_hz(midi_curve).astype(np.float32)

    s_vl = ort.InferenceSession(os.path.join(base, "files/linguistic-variance.onnx"), providers=["CPUExecutionProvider"])
    s_var = ort.InferenceSession(os.path.join(base, "files/variance.onnx"), providers=["CPUExecutionProvider"])
    v_enc, _ = s_vl.run(None, {
        "tokens": np.array([tokens], np.int64), "languages": np.array([langs], np.int64),
        "ph_dur": np.array([ph_dur], np.int64),
    })
    breath_pred, tens_pred = s_var.run(None, {
        "encoder_out": v_enc, "ph_dur": np.array([ph_dur], np.int64),
        "pitch": midi_curve[None, :],
        "breathiness": np.zeros((1, n_frames), np.float32),
        "tension": np.zeros((1, n_frames), np.float32),
        "retake": np.ones((1, n_frames, 2), bool),
        "spk_embed": np.tile(var_emb, (1, n_frames, 1)),
        "steps": np.array(35, np.int64),
    })

    s_ac = ort.InferenceSession(os.path.join(base, "files/acoustic.onnx"), providers=["CPUExecutionProvider"])
    mel = s_ac.run(None, {
        "tokens": np.array([tokens], np.int64), "languages": np.array([langs], np.int64),
        "durations": np.array([ph_dur], np.int64), "f0": f0_hz[None, :],
        "tension": tens_pred.astype(np.float32), "breathiness": breath_pred.astype(np.float32),
        "gender": np.full((1, n_frames), gender_shift, np.float32),
        "velocity": np.ones((1, n_frames), np.float32),
        "spk_embed": np.tile(ac_emb, (1, n_frames, 1)),
        "depth": np.array(0.3, np.float32), "steps": np.array(40, np.int64),
    })[0]
    return voc_sess.run(None, {"mel": mel.astype(np.float32), "f0": f0_hz[None, :]})[0][0]


def synth_tiger_v2(notes, voc_sess, mode="tiger_mystic"):
    base = os.path.join(ROOT, "tiger/TIGER_DS_v106")
    dur_ph = {l.strip(): i for i, l in enumerate(open(os.path.join(base, "dsdur/files/phonemes.txt"))) if l.strip()}
    pit_ph = {l.strip(): i for i, l in enumerate(open(os.path.join(base, "dspitch/files/phonemes.txt"))) if l.strip()}
    ac_ph = {l.strip(): i for i, l in enumerate(open(os.path.join(base, "dsacoustic/phonemes.txt"))) if l.strip()}

    dur_tok, word_div, word_dur, ph_midi, note_midi, note_rest, note_dur = rvs.prep_note_tensors(notes, lambda p: dur_ph[p])
    pit_tok, *_ = rvs.prep_note_tensors(notes, lambda p: pit_ph[p])
    ac_tok, *_ = rvs.prep_note_tensors(notes, lambda p: ac_ph[p])
    n_tokens, n_frames = len(ac_tok), sum(word_dur)

    dur_emb = np.fromfile(os.path.join(base, f"dsdur/files/{mode}.emb"), np.float32)
    pit_emb = np.fromfile(os.path.join(base, f"dspitch/files/{mode}.emb"), np.float32)
    ac_emb = np.fromfile(os.path.join(base, f"dsacoustic/{mode}.emb"), np.float32)

    s_dl = ort.InferenceSession(os.path.join(base, "dsdur/files/linguistic.onnx"), providers=["CPUExecutionProvider"])
    s_dur = ort.InferenceSession(os.path.join(base, "dsdur/files/dur.onnx"), providers=["CPUExecutionProvider"])
    enc, xm = s_dl.run(None, {"tokens": np.array([dur_tok], np.int64), "word_div": np.array([word_div], np.int64), "word_dur": np.array([word_dur], np.int64)})
    ph_dur = rvs.align_ph_dur(s_dur.run(None, {"encoder_out": enc, "x_masks": xm, "ph_midi": np.array([ph_midi], np.int64), "spk_embed": np.tile(dur_emb, (1, n_tokens, 1))})[0][0], word_div, word_dur)

    base_midi = np.repeat(np.array(note_midi, np.float32), note_dur)
    s_pl = ort.InferenceSession(os.path.join(base, "dspitch/files/linguistic.onnx"), providers=["CPUExecutionProvider"])
    s_pitch = ort.InferenceSession(os.path.join(base, "dspitch/files/pitch.onnx"), providers=["CPUExecutionProvider"])
    pe, _ = s_pl.run(None, {"tokens": np.array([pit_tok], np.int64), "ph_dur": np.array([ph_dur], np.int64)})
    pp = s_pitch.run(None, {"encoder_out": pe, "ph_dur": np.array([ph_dur], np.int64), "note_midi": np.array([note_midi], np.float32), "note_rest": np.array([note_rest], bool), "note_dur": np.array([note_dur], np.int64), "pitch": base_midi[None, :], "expr": np.ones((1, n_frames), np.float32), "retake": np.ones((1, n_frames), bool), "spk_embed": np.tile(pit_emb, (1, n_frames, 1)), "steps": np.array(25, np.int64)})[0][0]
    f0_hz = rvs.midi_to_hz(np.clip(pp, 32.0, 96.0)).astype(np.float32)

    s_ac = ort.InferenceSession(os.path.join(base, "dsacoustic/acoustic.onnx"), providers=["CPUExecutionProvider"])
    mel_10 = s_ac.run(None, {"tokens": np.array([ac_tok], np.int64), "durations": np.array([ph_dur], np.int64), "f0": f0_hz[None, :], "gender": np.zeros((1, n_frames), np.float32), "velocity": np.ones((1, n_frames), np.float32), "spk_embed": np.tile(ac_emb, (1, n_frames, 1)), "depth": np.array(0.6, np.float32), "steps": np.array(60, np.int64)})[0]
    mel_ln = (mel_10 * np.log(10.0)).astype(np.float32)
    return voc_sess.run(None, {"mel": mel_ln, "f0": f0_hz[None, :]})[0][0]


def synth_indigo_v2(notes, voc_sess):
    base = os.path.join(ROOT, "indigo")
    ac_ph = json.load(open(os.path.join(base, "dsmain/phonemes.json")))
    dur_ph = json.load(open(os.path.join(base, "dsdur/dsmain/phonemes.json")))
    pit_ph = json.load(open(os.path.join(base, "dspitch/dsmain/phonemes.json")))

    ac_tok, word_div, word_dur, ph_midi, note_midi, note_rest, note_dur = rvs.prep_note_tensors(notes, lambda p: ac_ph[p])
    dur_tok, *_ = rvs.prep_note_tensors(notes, lambda p: dur_ph[p])
    pit_tok, *_ = rvs.prep_note_tensors(notes, lambda p: pit_ph[p])
    n_tokens, n_frames = len(ac_tok), sum(word_dur)

    def blend(folder):
        return (0.65 * np.fromfile(os.path.join(base, folder, "V5_Extra_English.emb"), np.float32) +
                0.35 * np.fromfile(os.path.join(base, folder, "V5_Solid.emb"), np.float32)).astype(np.float32)

    s_dl = ort.InferenceSession(os.path.join(base, "dsdur/dsmain/linguistic.onnx"), providers=["CPUExecutionProvider"])
    s_dur = ort.InferenceSession(os.path.join(base, "dsdur/dur.onnx"), providers=["CPUExecutionProvider"])
    enc, xm = s_dl.run(None, {"tokens": np.array([dur_tok], np.int64), "word_div": np.array([word_div], np.int64), "word_dur": np.array([word_dur], np.int64)})
    ph_dur = rvs.align_ph_dur(s_dur.run(None, {"encoder_out": enc, "x_masks": xm, "ph_midi": np.array([ph_midi], np.int64), "spk_embed": np.tile(blend("dsdur/dsmain/embeds/variance"), (1, n_tokens, 1))})[0][0], word_div, word_dur)

    base_midi = np.repeat(np.array(note_midi, np.float32), note_dur)
    s_pl = ort.InferenceSession(os.path.join(base, "dspitch/dsmain/linguistic.onnx"), providers=["CPUExecutionProvider"])
    s_pitch = ort.InferenceSession(os.path.join(base, "dspitch/pitch.onnx"), providers=["CPUExecutionProvider"])
    pe, _ = s_pl.run(None, {"tokens": np.array([pit_tok], np.int64), "ph_dur": np.array([ph_dur], np.int64)})
    pp = s_pitch.run(None, {"encoder_out": pe, "ph_dur": np.array([ph_dur], np.int64), "note_midi": np.array([note_midi], np.float32), "note_rest": np.array([note_rest], bool), "note_dur": np.array([note_dur], np.int64), "pitch": base_midi[None, :], "expr": np.ones((1, n_frames), np.float32), "retake": np.ones((1, n_frames), bool), "spk_embed": np.tile(blend("dspitch/dsmain/embeds/pitch"), (1, n_frames, 1)), "steps": np.array(25, np.int64)})[0][0]
    f0_hz = rvs.midi_to_hz(np.clip(pp, 36.0, 96.0)).astype(np.float32)

    s_ac = ort.InferenceSession(os.path.join(base, "dsmain/acoustic.onnx"), providers=["CPUExecutionProvider"])
    mel = s_ac.run(None, {"tokens": np.array([ac_tok], np.int64), "durations": np.array([ph_dur], np.int64), "f0": f0_hz[None, :], "gender": np.zeros((1, n_frames), np.float32), "velocity": np.ones((1, n_frames), np.float32), "spk_embed": np.tile(blend("dsmain/embeds/acoustic"), (1, n_frames, 1)), "depth": np.array(0.4, np.float32), "steps": np.array(50, np.int64)})[0]
    return voc_sess.run(None, {"mel": mel.astype(np.float32), "f0": f0_hz[None, :]})[0][0]


def soft_comp(x, thresh=0.22, ratio=2.6):
    env = np.sqrt(np.convolve(x**2, np.ones(1024) / 1024, mode="same") + 1e-10)
    gain = np.where(env > thresh, (thresh + (env - thresh) / ratio) / (env + 1e-10), 1.0)
    return (x * gain).astype(np.float32)


def main():
    t0 = time.time()
    voc_sess = ort.InferenceSession(PC_VOCODER_PATH, providers=["CPUExecutionProvider"])

    lead_in_sec = BAR * 0.5
    clip_start_sec = 16 * BAR - lead_in_sec
    clip_len = int(round(BAR * 5.2 * SR))
    off = int(round(lead_in_sec * SR))
    s0 = int(round(clip_start_sec * SR))
    s1 = s0 + clip_len

    def load_stem(name, db):
        d, _ = sf.read(os.path.join(SCRATCH, f"www_{name}.wav"))
        seg = d[s0:s1]
        if seg.ndim == 1:
            seg = np.stack([seg, seg], axis=1)
        return rvs.norm_rms(seg, db)

    drums, bass, guitar, piano, strings = (
        load_stem("drums", -16.5),
        load_stem("bass", -19.0),
        load_stem("guitar", -18.0),
        load_stem("piano", -20.5),
        load_stem("strings", -20.0),
    )
    g_mid = butter(2, [1600, 4200], btype="bandpass", fs=SR, output="sos")
    guitar[:, 0] -= 0.25 * sosfiltfilt(g_mid, guitar[:, 0])
    guitar[:, 1] -= 0.25 * sosfiltfilt(g_mid, guitar[:, 1])
    backing = drums + bass + guitar + piano + strings
    fi, fo = int(0.5 * SR), int(1.2 * SR)
    backing[:fi] *= np.linspace(0, 1, fi)[:, None]
    backing[-fo:] *= np.linspace(1, 0, fo)[:, None]
    ir_l, ir_r = rvs.make_plate_ir(SR)

    hp_sos = butter(2, 95, btype="highpass", fs=SR, output="sos")
    mud_sos = butter(2, [180, 420], btype="bandpass", fs=SR, output="sos")
    pres_sos = butter(2, [2600, 5500], btype="bandpass", fs=SR, output="sos")
    air_sos = butter(2, 7500, btype="highpass", fs=SR, output="sos")

    def studio_chain(x):
        y = sosfiltfilt(hp_sos, x).astype(np.float32)
        y = y - 0.30 * sosfiltfilt(mud_sos, y).astype(np.float32)
        y = y + 0.35 * sosfiltfilt(pres_sos, y).astype(np.float32)
        y = y + 0.25 * sosfiltfilt(air_sos, y).astype(np.float32)
        y = rvs.norm_rms(y, -14.0)
        return soft_comp(y, thresh=0.22, ratio=2.6)

    notes_hi = rvs.build_phrase_notes(0)
    notes_lo = rvs.build_phrase_notes(-12)

    # Reuse already-computed 60-step PC-HiFiGAN TIGER Electric wav
    w_tiger_elec, _ = sf.read(os.path.join(ROOT, "tiger_fix/pc_tgm_hifigan_100.wav"))

    voices = [
        ("tiger_electric", "TIGER Electric", lambda: w_tiger_elec.astype(np.float32)),
        ("tiger_mystic", "TIGER Mystic", lambda: synth_tiger_v2(notes_lo, voc_sess, mode="tiger_mystic")),
        ("chiaki_bright", "CHiAKi Bright", lambda: synth_chiaki_v2(notes_hi, voc_sess, gender_shift=0.0)),
        ("chiaki_boyish", "CHiAKi Boyish", lambda: synth_chiaki_v2(notes_hi, voc_sess, gender_shift=-5.4)),
        ("indigo_solid", "Indigo V5 Solid", lambda: synth_indigo_v2(notes_hi, voc_sess)),
    ]

    out_dir = os.path.join(ROOT, "showcase_v2")
    os.makedirs(out_dir, exist_ok=True)

    for key, label, fn in voices:
        tv = time.time()
        print(f"Rendering {label} (PC-HiFiGAN + Studio EQ)...")
        raw = fn()
        buf = np.zeros(clip_len, np.float32)
        buf[off : min(clip_len, off + len(raw))] = raw[: min(len(raw), clip_len - off)]
        clean = studio_chain(buf)

        dry = rvs.norm_rms(clean, -14.0)
        pk = np.max(np.abs(dry))
        if pk > 0.92:
            dry *= 0.92 / pk
        sf.write(os.path.join(out_dir, f"{key}_dry.mp3"), dry, SR, format="MP3", compression_level=0.75)

        lead = rvs.norm_rms(clean, -12.0)
        rl = fftconvolve(lead, ir_l, mode="full")[:clip_len]
        rr = fftconvolve(lead, ir_r, mode="full")[:clip_len]
        mix = rvs.norm_rms(backing + np.stack([lead + 0.18 * rl, lead + 0.18 * rr], axis=1), -11.5)
        mix = np.tanh(mix * 0.92) / np.tanh(0.92) * 0.94
        sf.write(os.path.join(out_dir, f"{key}_mix.mp3"), mix.astype(np.float32), SR, format="MP3", compression_level=0.75)

        fft = np.abs(np.fft.rfft(dry)) ** 2
        freqs = np.fft.rfftfreq(len(dry), 1 / SR)
        tot = fft.sum() + 1e-12
        b = [100 * fft[(freqs >= lo) & (freqs < hi)].sum() / tot for lo, hi in [(150, 450), (450, 2000), (2000, 6000), (6000, 22050)]]
        print(f"  {key:15s} ({time.time()-tv:4.1f}s) | mud={b[0]:4.1f}% mid={b[1]:4.1f}% pres={b[2]:4.1f}% air={b[3]:4.1f}%")

    print(f"All 5 v2 voices rendered in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
