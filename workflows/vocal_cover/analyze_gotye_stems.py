import json
import os
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from faster_whisper import WhisperModel

sys.path.insert(0, "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/ref_upload")
import extract_rmvpe_f0 as rmv

STEM_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/gotye_stems"
RVC_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/fdca354b-aedb-426f-96c2-75f942efa32b/scratch/rvc-test"
SR = 44100

INST_FILES = [
    "Autoharp_01.flac", "Bass_01.flac", "BlackShaker_01.flac", "Bongos_01.flac",
    "BoofyDrums_09.flac", "Chucks_08.flac", "DubGuitar_01.flac", "Flutes_01.flac",
    "FunkGuitar_01.flac", "Kick_01.flac", "LatinGroove_01.flac", "LightShaker_01.flac",
    "LowGuitar_01.flac", "NylonGuitar_07.flac", "Pizz_01.flac", "Synth_01.flac",
    "TangoDrums_01.flac", "WobblyGuitar_01.flac", "Xylo_01.flac",
]


def load_stereo_44k(path: str) -> np.ndarray:
    d, sr = sf.read(path, dtype="float32")
    if d.ndim == 1:
        d = np.stack([d, d], axis=1)
    if sr != SR:
        d = np.stack([
            resample_poly(d[:, 0].astype(np.float64), SR, sr),
            resample_poly(d[:, 1].astype(np.float64), SR, sr),
        ], axis=1).astype(np.float32)
    return d


def main():
    t0 = time.time()
    # 1. Inspect lengths and sum the 19 instrumental stems (they are pre-balanced studio multitracks!)
    print("1. Summing 19 studio instrumental FLAC stems...")
    loaded = []
    max_len = 0
    for fn in INST_FILES:
        d = load_stereo_44k(os.path.join(STEM_DIR, fn))
        loaded.append((fn, d))
        max_len = max(max_len, len(d))

    inst = np.zeros((max_len, 2), dtype=np.float32)
    for fn, d in loaded:
        inst[: len(d)] += d
    peak = float(np.max(np.abs(inst)))
    if peak > 0.95:
        inst *= 0.92 / peak
    sf.write(os.path.join(STEM_DIR, "gotye_instrumental.wav"), inst, SR)
    print(f"   Summed 19 stems -> {max_len/SR:.2f}s @ {SR} Hz (raw peak={peak:.2f}) in {time.time()-t0:.1f}s")

    # 2. Extract RMVPE F0 + faster-whisper word timestamps on Wally (Gotye) and Kimbra dry stems
    model = WhisperModel("base.en", device="cpu", compute_type="int8")

    wally_prompt = (
        "Now and then I think of when we were together. Like when you said you felt so happy you could die. "
        "Told myself that you were right for me, but felt so lonely in your company. "
        "But that was love and it's an ache I still remember. "
        "You can get addicted to a certain kind of sadness. Like resignation to the end, always the end. "
        "So when we found that we could not make sense, well you said that we would still be friends. "
        "But I'll admit that I was glad it was over. "
        "But you didn't have to cut me off. Make out like it never happened and that we were nothing. "
        "And I don't even need your love. But you treat me like a stranger and that feels so rough. "
        "No you didn't have to stoop so low. Have your friends collect your records and then change your number. "
        "I guess that I don't need that though. Now you're just somebody that I used to know. "
        "Somebody I used to know. Somebody, now you're just somebody that I used to know."
    )
    kimbra_prompt = (
        "Now and then I think of all the times you screwed me over. "
        "But had me believing it was always something that I'd done. "
        "And I don't wanna live that way. Reading into every word you say. "
        "You said that you could let it go. And I wouldn't catch you hung up on somebody that you used to know. "
        "But you didn't have to cut me off. Make out like it never happened and that we were nothing. "
        "And I don't even need your love. But you treat me like a stranger and that feels so rough. "
        "No you didn't have to stoop so low. Have your friends collect your records and then change your number. "
        "I guess that I don't need that though. Now you're just somebody that I used to know. "
        "Somebody I used to know. Somebody, now you're just somebody that I used to know."
    )

    for who, fname, prompt in [
        ("wally", "Wally-VocalStem-Dry_01.flac", wally_prompt),
        ("kimbra", "Kimbra-VocalStem-Dry_01.flac", kimbra_prompt),
    ]:
        ts = time.time()
        print(f"\n2. Analyzing {who} ({fname})...")
        d = load_stereo_44k(os.path.join(STEM_DIR, fname))
        mono = d.mean(axis=1)
        wav_16k = resample_poly(mono.astype(np.float64), 16000, SR).astype(np.float32)

        f0 = rmv.extract_rmvpe_f0(wav_16k, os.path.join(RVC_DIR, "rmvpe.onnx"), thred=0.05)
        np.save(os.path.join(STEM_DIR, f"{who}_f0_rmvpe.npy"), f0)
        voiced = f0 > 65.0
        midi_v = 69.0 + 12.0 * np.log2(f0[voiced] / 440.0)
        print(f"   RMVPE: voiced={voiced.sum()}/{len(f0)} | midi p5={np.percentile(midi_v,5):.1f} med={np.median(midi_v):.1f} p95={np.percentile(midi_v,95):.1f}")

        segments, _ = model.transcribe(wav_16k, language="en", word_timestamps=True, initial_prompt=prompt, vad_filter=True)
        words = []
        for seg in segments:
            if not seg.words:
                continue
            line = []
            for w in seg.words:
                i0 = max(0, int(round(w.start * 100)))
                i1 = min(len(f0), max(i0 + 1, int(round(w.end * 100))))
                v = f0[i0:i1][f0[i0:i1] > 65.0]
                m = float(np.median(69.0 + 12.0 * np.log2(v / 440.0))) if len(v) > 0 else 0.0
                entry = {"word": w.word.strip(), "start": round(float(w.start), 3), "end": round(float(w.end), 3), "midi": round(m, 1)}
                words.append(entry)
                line.append(f"{entry['word']}({entry['midi']:.0f})")
            print(f"   [{seg.start:6.2f}-{seg.end:6.2f}] " + " ".join(line))
        with open(os.path.join(STEM_DIR, f"{who}_words.json"), "w") as f:
            json.dump(words, f, indent=2)
        print(f"   Saved {len(words)} words for {who} in {time.time()-ts:.1f}s")


if __name__ == "__main__":
    main()
