import json
import os
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf

BASE = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/diffsinger-test/indigo"
OUT_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/diffsinger-test"

SR = 44100
HOP = 512
FRAME_SEC = HOP / SR  # 0.011609977... s


def load_emb(rel_path: str) -> np.ndarray:
    return np.fromfile(os.path.join(BASE, rel_path), dtype=np.float32)


def midi_to_hz(midi: np.ndarray) -> np.ndarray:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def synthesize_phrase(
    notes,
    voice="V5_Extra_English",
    pitch_steps=20,
    acoustic_steps=40,
    depth=0.4,
    expr_val=1.0,
    gender_shift=0.0,
):
    """
    notes: list of dicts:
      {"phonemes": ["d", "uw"], "midi": 63, "dur_sec": 0.4, "rest": False}
    """
    with open(os.path.join(BASE, "dsmain/phonemes.json")) as f:
        ph_map = json.load(f)

    # Check if dur/pitch phoneme maps match
    with open(os.path.join(BASE, "dsdur/dsmain/phonemes.json")) as f:
        dur_ph_map = json.load(f)
    with open(os.path.join(BASE, "dspitch/dsmain/phonemes.json")) as f:
        pitch_ph_map = json.load(f)

    tokens = []
    dur_tokens = []
    pitch_tokens = []
    word_div = []
    word_dur = []
    ph_midi = []
    note_midi = []
    note_rest = []
    note_dur = []

    for n in notes:
        phs = n["phonemes"]
        frames = max(len(phs), int(round(n["dur_sec"] / FRAME_SEC)))
        is_rest = bool(n.get("rest", False))
        midi = int(n["midi"]) if not is_rest else 0

        for p in phs:
            if p not in ph_map:
                raise ValueError(f"Unknown phoneme: {p}")
            tokens.append(ph_map[p])
            dur_tokens.append(dur_ph_map[p])
            pitch_tokens.append(pitch_ph_map[p])
            ph_midi.append(midi)

        word_div.append(len(phs))
        word_dur.append(frames)
        note_midi.append(float(midi))
        note_rest.append(is_rest)
        note_dur.append(frames)

    n_tokens = len(tokens)
    n_frames = sum(word_dur)

    # 1. Duration prediction
    t0 = time.time()
    dur_ling_sess = ort.InferenceSession(
        os.path.join(BASE, "dsdur/dsmain/linguistic.onnx"),
        providers=["CPUExecutionProvider"],
    )
    dur_sess = ort.InferenceSession(
        os.path.join(BASE, "dsdur/dur.onnx"),
        providers=["CPUExecutionProvider"],
    )
    dur_emb = load_emb(f"dsdur/dsmain/embeds/variance/{voice}.emb")
    enc_out, x_masks = dur_ling_sess.run(
        None,
        {
            "tokens": np.array([dur_tokens], dtype=np.int64),
            "word_div": np.array([word_div], dtype=np.int64),
            "word_dur": np.array([word_dur], dtype=np.int64),
        },
    )
    ph_dur_pred = dur_sess.run(
        None,
        {
            "encoder_out": enc_out,
            "x_masks": x_masks,
            "ph_midi": np.array([ph_midi], dtype=np.int64),
            "spk_embed": np.tile(dur_emb, (1, n_tokens, 1)).astype(np.float32),
        },
    )[0][0]
    t1 = time.time()

    # Align predicted phoneme durations to exact word_dur frames
    ph_dur = []
    idx = 0
    for w_div, w_dur in zip(word_div, word_dur):
        seg = np.maximum(ph_dur_pred[idx : idx + w_div], 1e-3)
        if w_div == 1:
            ph_dur.append(w_dur)
        else:
            scaled = seg / seg.sum() * w_dur
            rounded = np.maximum(1, np.round(scaled).astype(int))
            diff = w_dur - int(rounded.sum())
            # Adjust the longest phoneme in the word so sum matches w_dur exactly
            longest = int(np.argmax(rounded))
            rounded[longest] = max(1, rounded[longest] + diff)
            # If still off due to clamping, distribute
            while int(rounded.sum()) != w_dur:
                d = w_dur - int(rounded.sum())
                step = 1 if d > 0 else -1
                for k in np.argsort(-rounded if step < 0 else rounded):
                    if rounded[k] + step >= 1:
                        rounded[k] += step
                        break
            ph_dur.extend(rounded.tolist())
        idx += w_div

    assert sum(ph_dur) == n_frames, f"{sum(ph_dur)} != {n_frames}"

    # Build base frame-level MIDI pitch curve (interpolate across rests)
    base_midi = np.zeros(n_frames, dtype=np.float32)
    pos = 0
    last_midi = next((m for m, r in zip(note_midi, note_rest) if not r), 60.0)
    for m, r, d in zip(note_midi, note_rest, note_dur):
        if not r:
            base_midi[pos : pos + d] = m
            last_midi = m
        else:
            base_midi[pos : pos + d] = last_midi
        pos += d

    # 2. Pitch prediction
    pitch_ling_sess = ort.InferenceSession(
        os.path.join(BASE, "dspitch/dsmain/linguistic.onnx"),
        providers=["CPUExecutionProvider"],
    )
    pitch_sess = ort.InferenceSession(
        os.path.join(BASE, "dspitch/pitch.onnx"),
        providers=["CPUExecutionProvider"],
    )
    pitch_emb = load_emb(f"dspitch/dsmain/embeds/pitch/{voice}.emb")
    p_enc_out, _ = pitch_ling_sess.run(
        None,
        {
            "tokens": np.array([pitch_tokens], dtype=np.int64),
            "ph_dur": np.array([ph_dur], dtype=np.int64),
        },
    )
    pitch_pred = pitch_sess.run(
        None,
        {
            "encoder_out": p_enc_out,
            "ph_dur": np.array([ph_dur], dtype=np.int64),
            "note_midi": np.array([note_midi], dtype=np.float32),
            "note_rest": np.array([note_rest], dtype=bool),
            "note_dur": np.array([note_dur], dtype=np.int64),
            "pitch": base_midi[None, :],
            "expr": np.full((1, n_frames), expr_val, dtype=np.float32),
            "retake": np.ones((1, n_frames), dtype=bool),
            "spk_embed": np.tile(pitch_emb, (1, n_frames, 1)).astype(np.float32),
            "steps": np.array(pitch_steps, dtype=np.int64),
        },
    )[0][0]
    t2 = time.time()

    print(
        f"pitch_pred stats: min={pitch_pred.min():.2f}, max={pitch_pred.max():.2f}, "
        f"mean={pitch_pred.mean():.2f}, base_midi mean={base_midi.mean():.2f}"
    )

    # OpenVPI pitch.onnx outputs pitch in MIDI semitones (or delta if near 0)
    if abs(pitch_pred.mean()) < 15.0:
        midi_curve = base_midi + pitch_pred
        print("Interpreted pitch_pred as delta semitones.")
    else:
        midi_curve = pitch_pred
        print("Interpreted pitch_pred as absolute MIDI.")

    f0_hz = midi_to_hz(midi_curve).astype(np.float32)

    # 3. Acoustic model
    ac_sess = ort.InferenceSession(
        os.path.join(BASE, "dsmain/acoustic.onnx"),
        providers=["CPUExecutionProvider"],
    )
    ac_emb = load_emb(f"dsmain/embeds/acoustic/{voice}.emb")
    mel = ac_sess.run(
        None,
        {
            "tokens": np.array([tokens], dtype=np.int64),
            "durations": np.array([ph_dur], dtype=np.int64),
            "f0": f0_hz[None, :],
            "gender": np.full((1, n_frames), gender_shift, dtype=np.float32),
            "velocity": np.ones((1, n_frames), dtype=np.float32),
            "spk_embed": np.tile(ac_emb, (1, n_frames, 1)).astype(np.float32),
            "depth": np.array(depth, dtype=np.float32),
            "steps": np.array(acoustic_steps, dtype=np.int64),
        },
    )[0]
    t3 = time.time()
    print(f"mel shape={mel.shape}, min={mel.min():.3f}, max={mel.max():.3f}, nan={np.isnan(mel).any()}")

    # 4. HiFi-GAN Vocoder
    voc_sess = ort.InferenceSession(
        os.path.join(BASE, "dsvocoder/pc_tgm_hifigan_100.onnx"),
        providers=["CPUExecutionProvider"],
    )
    wav = voc_sess.run(
        None,
        {
            "mel": mel.astype(np.float32),
            "f0": f0_hz[None, :],
        },
    )[0][0]
    t4 = time.time()

    dur_audio = len(wav) / SR
    rms_db = 20 * np.log10(np.sqrt(np.mean(wav**2)) + 1e-12)
    peak = np.max(np.abs(wav))
    print(
        f"Synthesized {dur_audio:.2f}s audio | "
        f"dur={t1-t0:.2f}s, pitch={t2-t1:.2f}s, acoustic={t3-t2:.2f}s, vocoder={t4-t3:.2f}s | "
        f"total={t4-t0:.2f}s (RTF={(t4-t0)/dur_audio:.2f}) | rms={rms_db:.1f} dBFS, peak={peak:.3f}"
    )
    return wav


if __name__ == "__main__":
    # Quick test: "Do you know how it feels / To not have a voice?" in C minor @ 92 BPM
    beat = 60.0 / 92.0  # 0.65217 s
    notes = [
        {"phonemes": ["SP"], "midi": 0, "dur_sec": 0.35, "rest": True},
        {"phonemes": ["d", "uw"], "midi": 67, "dur_sec": beat * 0.5},       # Do (G4)
        {"phonemes": ["y", "uw"], "midi": 67, "dur_sec": beat * 0.5},       # you (G4)
        {"phonemes": ["n", "ow"], "midi": 72, "dur_sec": beat * 1.0},       # know (C5)
        {"phonemes": ["hh", "aw"], "midi": 70, "dur_sec": beat * 0.5},      # how (Bb4)
        {"phonemes": ["ih", "t"], "midi": 68, "dur_sec": beat * 0.5},       # it (Ab4)
        {"phonemes": ["f", "iy", "l", "z"], "midi": 67, "dur_sec": beat * 1.5},  # feels (G4)
        {"phonemes": ["AP"], "midi": 0, "dur_sec": beat * 0.5, "rest": True},
        {"phonemes": ["t", "uw"], "midi": 63, "dur_sec": beat * 0.5},       # To (Eb4)
        {"phonemes": ["n", "aa", "t"], "midi": 65, "dur_sec": beat * 0.75}, # not (F4)
        {"phonemes": ["hh", "ae", "v"], "midi": 67, "dur_sec": beat * 0.75},# have (G4)
        {"phonemes": ["ah"], "midi": 68, "dur_sec": beat * 0.5},            # a (Ab4)
        {"phonemes": ["v", "oy", "s"], "midi": 67, "dur_sec": beat * 2.0},  # voice (G4)
        {"phonemes": ["SP"], "midi": 0, "dur_sec": 0.4, "rest": True},
    ]
    wav = synthesize_phrase(notes, voice="V5_Extra_English", pitch_steps=20, acoustic_steps=40)
    out_wav = os.path.join(OUT_DIR, "test_phrase.wav")
    sf.write(out_wav, wav, SR)
    print("Saved:", out_wav)
