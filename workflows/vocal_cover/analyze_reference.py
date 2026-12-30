import json
import os
import time
import numpy as np
import onnxruntime as ort
import pyworld
import soundfile as sf
from scipy.signal import stft, istft, resample_poly
from faster_whisper import WhisperModel

REF_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/ref_upload"
SR = 44100


def separate_mdx_kim_vocal_2(audio_stereo: np.ndarray, model_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard UVR MDX-Net Kim_Vocal_2 separation:
    n_fft=7680, hop=1024, dim_f=3072, dim_t=256, compensation=1.035
    """
    n_fft = 7680
    hop = 1024
    dim_f = 3072
    dim_t = 256
    chunk_samples = hop * (dim_t - 1)  # 261120 samples (~5.92s)
    overlap = chunk_samples // 4       # 25% overlap with triangular fade
    step = chunk_samples - overlap

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    n_samples = audio_stereo.shape[0]
    # Pad edges
    pad = n_fft
    padded = np.pad(audio_stereo, ((pad, pad + chunk_samples), (0, 0)), mode="constant")
    out = np.zeros_like(padded, dtype=np.float64)
    weight = np.zeros(len(padded), dtype=np.float64)

    # Smooth window for overlap-add
    win_ola = np.ones(chunk_samples, dtype=np.float64)
    fade = np.linspace(0, 1, overlap)
    win_ola[:overlap] = fade
    win_ola[-overlap:] = fade[::-1]

    window = np.hanning(n_fft).astype(np.float32)

    positions = list(range(0, n_samples + pad, step))
    for i, pos in enumerate(positions):
        chunk = padded[pos : pos + chunk_samples]
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, ((0, chunk_samples - len(chunk)), (0, 0)))

        # Compute STFT for L and R -> [n_fft//2+1, dim_t]
        _, _, ZL = stft(chunk[:, 0], fs=SR, window=window, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
        _, _, ZR = stft(chunk[:, 1], fs=SR, window=window, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
        # Ensure exact dim_t=256 frames
        ZL = ZL[:dim_f, :dim_t]
        ZR = ZR[:dim_f, :dim_t]
        if ZL.shape[1] < dim_t:
            ZL = np.pad(ZL, ((0, 0), (0, dim_t - ZL.shape[1])))
            ZR = np.pad(ZR, ((0, 0), (0, dim_t - ZR.shape[1])))

        # Scale STFT to match torch.stft(normalized=False) -> scipy divides by sum(window)
        scale = float(window.sum())
        ZL *= scale
        ZR *= scale

        spec_in = np.stack([ZL.real, ZL.imag, ZR.real, ZR.imag], axis=0)[None, ...].astype(np.float32)
        spec_out = sess.run(None, {in_name: spec_in})[0][0]  # [4, dim_f, dim_t]

        # Reconstruct full [n_fft//2+1, dim_t] complex STFT
        full_L = np.zeros((n_fft // 2 + 1, dim_t), dtype=np.complex64)
        full_R = np.zeros((n_fft // 2 + 1, dim_t), dtype=np.complex64)
        full_L[:dim_f, :] = (spec_out[0] + 1j * spec_out[1]) / scale
        full_R[:dim_f, :] = (spec_out[2] + 1j * spec_out[3]) / scale

        _, rec_L = istft(full_L, fs=SR, window=window, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
        _, rec_R = istft(full_R, fs=SR, window=window, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
        rec = np.stack([rec_L[:chunk_samples], rec_R[:chunk_samples]], axis=1) * 1.035

        out[pos : pos + chunk_samples] += rec * win_ola[:, None]
        weight[pos : pos + chunk_samples] += win_ola

    out /= np.maximum(weight[:, None], 1e-8)
    vocals = out[pad : pad + n_samples].astype(np.float32)
    instrumental = (audio_stereo - vocals).astype(np.float32)
    return vocals, instrumental


def main():
    t0 = time.time()
    full_wav, sr = sf.read(os.path.join(REF_DIR, "ref_full.wav"))
    assert sr == SR
    print(f"Loaded ref_full.wav: {len(full_wav)/SR:.2f}s @ {SR} Hz")

    print("1. Separating vocals & instrumental with Kim_Vocal_2.onnx...")
    vocals, inst = separate_mdx_kim_vocal_2(full_wav.astype(np.float32), os.path.join(REF_DIR, "Kim_Vocal_2.onnx"))
    sf.write(os.path.join(REF_DIR, "ref_vocals.wav"), vocals, SR)
    sf.write(os.path.join(REF_DIR, "ref_instrumental.wav"), inst, SR)
    print(f"   Separation done in {time.time()-t0:.1f}s")

    # Extract F0 at 10ms (100 Hz) from mono vocals
    t1 = time.time()
    print("2. Extracting continuous F0 pitch contour (Harvest + Stonemask)...")
    vox_mono = vocals.mean(axis=1)
    vox_16k = resample_poly(vox_mono.astype(np.float64), 16000, SR)
    f0, t_axis = pyworld.harvest(vox_16k, fs=16000, f0_floor=65.0, f0_ceil=1050.0, frame_period=10.0)
    f0 = pyworld.stonemask(vox_16k, f0, t_axis, 16000)
    np.save(os.path.join(REF_DIR, "ref_f0_100hz.npy"), f0.astype(np.float32))
    print(f"   F0 done in {time.time()-t1:.1f}s | voiced frames: {(f0>0).sum()}/{len(f0)}")

    # Run faster-whisper word timestamps with lyrics prompt
    t2 = time.time()
    print("3. Running faster-whisper (base.en) for word-level timestamps...")
    prompt = (
        "My starfire. There's so much you don't know that you can do. "
        "The stars were made to share with you. Reach inside, name the hesitation trapped within. "
        "Unlock it and you'll begin. To find the words, conquer the thoughts that blocked you all along. "
        "A fire lives inside you. Light the spark and you'll be strong. "
        "I'll help you look within yourself. So tell me, child, what went wrong? "
        "What went wrong? Ugh, you should know that. I don't understand. I almost lost you. Via. "
        "Do you know how it feels to not have a voice? No one around to listen when I scream into the void. "
        "Do you know what it does to your little owlet when you said you'd stay then took yourself away? Did you forget? "
        "You say you wanna clean the slate and make it better now. But how the hell am I supposed to know you give a shit about me "
        "when all you've ever done is leave? It's like you never think about me, it's all about you, "
        "and you can't see me here without you when you're gone, thought you were gone, forever gone, so don't ask me what went wrong. "
        "Do you know how it feels to live without choice? Do anything to numb the pain whatever it destroys? "
        "Do you know what it does to disguise who you are? To thicken up your skin 'til every single inch is scarred? "
        "Yet all of these excuses don't excuse the way I act. Can't rewrite the way I left, but now I always will come back. "
        "I regret the life I led, the things I said, the owl I am. Via, you're the only thing I ever did that's worth a damn. "
        "Help me to turn a new page. Maybe I can if you are hearing me in a new way. "
        "You open my eyes, you're seeing me now. We're singing the same bittersweet song. I'm still here no matter what went wrong."
    )
    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        os.path.join(REF_DIR, "ref_vocals.wav"),
        language="en",
        word_timestamps=True,
        initial_prompt=prompt,
        vad_filter=False,
    )

    words_out = []
    for seg in segments:
        if not seg.words:
            continue
        seg_words = []
        for w in seg.words:
            i0 = max(0, int(round(w.start * 100)))
            i1 = min(len(f0), int(round(w.end * 100)))
            f_seg = f0[i0:i1]
            voiced = f_seg[f_seg > 65.0]
            if len(voiced) > 0:
                midi_vals = 69.0 + 12.0 * np.log2(voiced / 440.0)
                med_midi = float(np.median(midi_vals))
            else:
                med_midi = 0.0
            entry = {
                "word": w.word.strip(),
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
                "midi": round(med_midi, 1),
            }
            words_out.append(entry)
            seg_words.append(f"{entry['word']}({entry['midi']:.0f})")
        print(f"  [{seg.start:6.2f} - {seg.end:6.2f}] {' '.join(seg_words)}")

    with open(os.path.join(REF_DIR, "word_alignment.json"), "w") as f:
        json.dump(words_out, f, indent=2)
    print(f"\nAligned {len(words_out)} words in {time.time()-t2:.1f}s (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
