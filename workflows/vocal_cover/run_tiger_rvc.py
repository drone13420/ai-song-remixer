import os
import sys
import time
import numpy as np
import onnxruntime as ort
import pyworld
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, fftconvolve, resample_poly

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/diffsinger-test")
import render_voice_showcase as rvs

RVC_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/rvc-test"
SR_OUT = 44100
BAR = rvs.BAR


def f0_to_coarse(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    coarse = np.rint(f0_mel).astype(np.int64)
    coarse[f0 <= 0.0] = 0
    return coarse


def convert_rvc(wav_in: np.ndarray, sr_in: int, vec_sess, rvc_sess, f0_up_key: int = 12, seed: int = 42):
    # 1. Resample to 16 kHz mono for ContentVec & Harvest
    wav_16k = resample_poly(wav_in.astype(np.float64), 16000, sr_in).astype(np.float32)

    # 2. ContentVec features: [1, 1, N] -> [1, T_50Hz, 768]
    t0 = time.time()
    feats = vec_sess.run(None, {"source": wav_16k[None, None, :]})[0]
    # Upsample 2x to 100 Hz (10 ms/frame)
    phone = np.repeat(feats, 2, axis=1).astype(np.float32)
    T = phone.shape[1]
    t1 = time.time()

    # 3. Extract F0 at 100 Hz (frame_period=10.0 ms) via pyworld harvest + stonemask
    f0, t_axis = pyworld.harvest(wav_16k.astype(np.float64), fs=16000, f0_floor=50.0, f0_ceil=1100.0, frame_period=10.0)
    f0 = pyworld.stonemask(wav_16k.astype(np.float64), f0, t_axis, 16000)
    # Match exact length T
    if len(f0) < T:
        f0 = np.pad(f0, (0, T - len(f0)), mode="edge")
    else:
        f0 = f0[:T]

    # Pitch shift (e.g. +12 semitones for male -> female octave up)
    f0_shifted = f0 * (2.0 ** (f0_up_key / 12.0))
    pitch = f0_to_coarse(f0_shifted)[None, :]
    pitchf = f0_shifted.astype(np.float32)[None, :]
    t2 = time.time()

    # 4. Run RVC v2 ONNX synthesizer
    rng = np.random.default_rng(seed)
    rnd = rng.standard_normal((1, 192, T)).astype(np.float32)
    out = rvc_sess.run(
        None,
        {
            "phone": phone,
            "phone_lengths": np.array([T], dtype=np.int64),
            "pitch": pitch,
            "pitchf": pitchf,
            "ds": np.array([0], dtype=np.int64),
            "rnd": rnd,
        },
    )[0]
    wav_rvc = out.squeeze().astype(np.float32)
    t3 = time.time()

    # Infer native RVC sample rate from hop size (samples per 10ms frame)
    hop_out = int(round(len(wav_rvc) / T))
    sr_rvc = hop_out * 100  # e.g. 400*100 = 40000 Hz or 480*100 = 48000 Hz
    print(
        f"  RVC done: T={T}, hop_out={hop_out} -> sr_rvc={sr_rvc} Hz | "
        f"vec={t1-t0:.1f}s, f0={t2-t1:.1f}s, synth={t3-t2:.1f}s"
    )
    # Resample to 44.1 kHz
    wav_44k = resample_poly(wav_rvc.astype(np.float64), SR_OUT, sr_rvc).astype(np.float32)
    return wav_44k


def soft_comp(x, thresh=0.22, ratio=2.6):
    env = np.sqrt(np.convolve(x**2, np.ones(1024) / 1024, mode="same") + 1e-10)
    gain = np.where(env > thresh, (thresh + (env - thresh) / ratio) / (env + 1e-10), 1.0)
    return (x * gain).astype(np.float32)


def main():
    t_start = time.time()
    # Load our clean 60-step PC-HiFiGAN TIGER Electric dry vocal!
    tiger_wav, sr_in = sf.read(os.path.join(rvs.ROOT, "tiger_fix/pc_tgm_hifigan_100.wav"))
    print(f"Loaded TIGER Electric guide vocal: {len(tiger_wav)/sr_in:.2f}s @ {sr_in} Hz")

    vec_sess = ort.InferenceSession(os.path.join(RVC_DIR, "vec-768-layer-12.onnx"), providers=["CPUExecutionProvider"])

    # Prepare orchestral-rock backing track (bars 15.5 - 20.7)
    lead_in_sec = BAR * 0.5
    clip_start_sec = 16 * BAR - lead_in_sec
    clip_len = int(round(BAR * 5.2 * SR_OUT))
    off = int(round(lead_in_sec * SR_OUT))
    s0 = int(round(clip_start_sec * SR_OUT))
    s1 = s0 + clip_len

    def load_stem(name, db):
        d, _ = sf.read(os.path.join(rvs.SCRATCH, f"www_{name}.wav"))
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
    g_mid = butter(2, [1600, 4200], btype="bandpass", fs=SR_OUT, output="sos")
    guitar[:, 0] -= 0.25 * sosfiltfilt(g_mid, guitar[:, 0])
    guitar[:, 1] -= 0.25 * sosfiltfilt(g_mid, guitar[:, 1])
    backing = drums + bass + guitar + piano + strings
    fi, fo = int(0.5 * SR_OUT), int(1.2 * SR_OUT)
    backing[:fi] *= np.linspace(0, 1, fi)[:, None]
    backing[-fo:] *= np.linspace(1, 0, fo)[:, None]
    ir_l, ir_r = rvs.make_plate_ir(SR_OUT)

    hp_sos = butter(2, 95, btype="highpass", fs=SR_OUT, output="sos")
    mud_sos = butter(2, [180, 420], btype="bandpass", fs=SR_OUT, output="sos")
    pres_sos = butter(2, [2600, 5500], btype="bandpass", fs=SR_OUT, output="sos")
    air_sos = butter(2, 7500, btype="highpass", fs=SR_OUT, output="sos")

    def studio_chain(x):
        y = sosfiltfilt(hp_sos, x).astype(np.float32)
        y = y - 0.25 * sosfiltfilt(mud_sos, y).astype(np.float32)
        y = y + 0.30 * sosfiltfilt(pres_sos, y).astype(np.float32)
        y = y + 0.20 * sosfiltfilt(air_sos, y).astype(np.float32)
        y = rvs.norm_rms(y, -14.0)
        return soft_comp(y, thresh=0.22, ratio=2.6)

    out_dir = os.path.join(RVC_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    models = [
        ("rvc_woman1", "woman_1.onnx", 12),
        ("rvc_woman2", "woman_2.onnx", 12),
    ]

    for key, fname, up_key in models:
        print(f"\nConverting TIGER Electric -> {fname} (f0_up_key=+{up_key})...")
        rvc_sess = ort.InferenceSession(os.path.join(RVC_DIR, fname), providers=["CPUExecutionProvider"])
        raw_rvc = convert_rvc(tiger_wav, sr_in, vec_sess, rvc_sess, f0_up_key=up_key)

        buf = np.zeros(clip_len, np.float32)
        buf[off : min(clip_len, off + len(raw_rvc))] = raw_rvc[: min(len(raw_rvc), clip_len - off)]
        clean = studio_chain(buf)

        dry = rvs.norm_rms(clean, -14.0)
        pk = np.max(np.abs(dry))
        if pk > 0.92:
            dry *= 0.92 / pk
        sf.write(os.path.join(out_dir, f"{key}_dry.mp3"), dry, SR_OUT, format="MP3", compression_level=0.75)

        lead = rvs.norm_rms(clean, -12.0)
        rl = fftconvolve(lead, ir_l, mode="full")[:clip_len]
        rr = fftconvolve(lead, ir_r, mode="full")[:clip_len]
        mix = rvs.norm_rms(backing + np.stack([lead + 0.18 * rl, lead + 0.18 * rr], axis=1), -11.5)
        mix = np.tanh(mix * 0.92) / np.tanh(0.92) * 0.94
        sf.write(os.path.join(out_dir, f"{key}_mix.mp3"), mix.astype(np.float32), SR_OUT, format="MP3", compression_level=0.75)

        fft = np.abs(np.fft.rfft(dry)) ** 2
        freqs = np.fft.rfftfreq(len(dry), 1 / SR_OUT)
        tot = fft.sum() + 1e-12
        b = [100 * fft[(freqs >= lo) & (freqs < hi)].sum() / tot for lo, hi in [(150, 450), (450, 2000), (2000, 6000), (6000, 22050)]]
        print(f"  {key:12s} (dry): mud={b[0]:4.1f}% mid={b[1]:4.1f}% pres={b[2]:4.1f}% air={b[3]:4.1f}%")

    print(f"\nDiffSinger -> RVC v2 pipeline completed in {time.time()-t_start:.1f}s!")


if __name__ == "__main__":
    main()
