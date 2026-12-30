import os
import time
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly, stft, medfilt

REF_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/ref_upload"
RVC_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/rvc-test"


def hz_to_mel_htk(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz_htk(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def make_rmvpe_mel_basis(sr=16000, n_fft=1024, n_mels=128, fmin=30.0, fmax=8000.0):
    """Librosa-compatible Slaney mel filterbank (RMVPE uses htk=True, norm='slaney' or standard librosa mel)."""
    # RMVPE standard: librosa.filters.mel(sr=16000, n_fft=1024, n_mels=128, fmin=30, fmax=8000, htk=True)
    n_freqs = n_fft // 2 + 1
    fftfreqs = np.linspace(0, sr / 2.0, n_freqs)
    min_mel = hz_to_mel_htk(fmin)
    max_mel = hz_to_mel_htk(fmax)
    mels = np.linspace(min_mel, max_mel, n_mels + 2)
    mel_f = mel_to_hz_htk(mels)

    fdiff = np.diff(mel_f)
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    # Slaney area normalization
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights


def extract_rmvpe_f0(wav_16k: np.ndarray, onnx_path: str, thred: float = 0.03) -> np.ndarray:
    """
    Standard RMVPE ONNX inference at 16 kHz, hop=160 (100 Hz = 10ms/frame).
    """
    n_fft = 1024
    hop = 160
    mel_basis = make_rmvpe_mel_basis(16000, n_fft, 128, 30.0, 8000.0)
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)  # periodic Hann window like torch.hann_window

    # STFT magnitude
    _, _, Z = stft(wav_16k, fs=16000, window=window, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros", padded=True)
    mag = np.abs(Z) * float(window.sum())  # undo scipy window-sum scaling -> matches torch.stft
    mel = np.log(np.clip(mel_basis @ mag, 1e-5, None)).astype(np.float32)  # [128, T]

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    # Process in 32-frame-aligned chunks (RMVPE UNet requires time dim divisible by 32!)
    T_total = mel.shape[1]
    chunk_t = 1024  # ~10.24s per chunk, divisible by 32
    probs_list = []
    for pos in range(0, T_total, chunk_t):
        seg = mel[:, pos : pos + chunk_t]
        orig_len = seg.shape[1]
        pad_t = (32 - (orig_len % 32)) % 32
        if pad_t > 0:
            seg = np.pad(seg, ((0, 0), (0, pad_t)), mode="reflect")
        out = sess.run(None, {in_name: seg[None, :, :]})[0][0]  # [T_pad, 360]
        probs_list.append(out[:orig_len])

    hidden = np.concatenate(probs_list, axis=0)  # [T_total, 360]

    # Decode 360-bin cents (20 cents per bin, starting at 1997.3794084376191 cents -> ~31.7 Hz)
    cents_mapping = 20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
    # Local weighted average around argmax (±4 bins)
    centers = np.argmax(hidden, axis=1)
    f0 = np.zeros(T_total, dtype=np.float32)
    for t in range(T_total):
        c = int(centers[t])
        if hidden[t, c] <= thred:
            continue
        lo = max(0, c - 4)
        hi = min(360, c + 5)
        w = hidden[t, lo:hi]
        cents = float(np.sum(w * cents_mapping[lo:hi]) / (np.sum(w) + 1e-9))
        f0[t] = 10.0 * (2.0 ** (cents / 1200.0))
    return f0


def main():
    t0 = time.time()
    vocals, sr = sf.read(os.path.join(REF_DIR, "ref_vocals.wav"))
    vox_16k = resample_poly(vocals.mean(axis=1).astype(np.float64), 16000, sr).astype(np.float32)
    f0 = extract_rmvpe_f0(vox_16k, os.path.join(RVC_DIR, "rmvpe.onnx"), thred=0.05)
    np.save(os.path.join(REF_DIR, "ref_f0_rmvpe_100hz.npy"), f0)

    # Compare stability vs old Harvest F0!
    old_f0 = np.load(os.path.join(REF_DIR, "ref_f0_100hz.npy"))
    for label, arr in [("Old Harvest", old_f0), ("New RMVPE  ", f0)]:
        voiced = arr > 65.0
        midi = 69.0 + 12.0 * np.log2(arr[voiced] / 440.0)
        diffs = np.abs(np.diff(midi))
        big_jumps = int((diffs > 5.0).sum())
        print(f"{label}: voiced={voiced.sum():5d}/{len(arr)} | midi p5={np.percentile(midi,5):4.1f} med={np.median(midi):4.1f} p95={np.percentile(midi,95):4.1f} | >5st frame-jumps={big_jumps}")
    print(f"RMVPE extraction done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
