import argparse
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
from gtts import gTTS

DIGIT_TO_WORD = {
    0: "zero",
    1: "one",
    2: "two",
    3: "three",
    4: "four",
    5: "five",
    6: "six",
    7: "seven",
    8: "eight",
    9: "nine",
}


def synthesize_with_gtts(text: str, tmp_mp3: Path, sample_rate: int) -> np.ndarray:
    """
    Use gTTS to synthesize `text` to an MP3, then load it as a mono waveform
    with librosa at the desired sample rate.
    """
    tts = gTTS(text=text, lang="en")
    tts.save(str(tmp_mp3))

    # librosa loads and resamples to sample_rate
    audio, _ = librosa.load(str(tmp_mp3), sr=sample_rate, mono=True)
    return audio.astype(np.float32)


def safe_time_stretch(audio: np.ndarray, rate: float) -> np.ndarray:
    """
    Wrap librosa time stretch safely since API changed.
    """
    try:
        # New API requires keywords
        return librosa.effects.time_stretch(y=audio, rate=rate)
    except TypeError:
        # Old API fallback
        return librosa.effects.time_stretch(audio, rate)


def augment_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Apply stochastic augmentations:
    - random gain
    - random pitch shift
    - random time stretch
    - random noise
    """
    aug = audio.astype(np.float32)

    # Random gain
    gain = np.random.uniform(0.8, 1.2)
    aug *= gain

    # Random pitch shift
    if np.random.rand() < 0.5:
        steps = np.random.uniform(-2.0, 2.0)
        try:
            aug = librosa.effects.pitch_shift(y=aug, sr=sample_rate, n_steps=steps)
        except TypeError:
            aug = librosa.effects.pitch_shift(aug, sample_rate, steps)

    # Random time stretch
    if np.random.rand() < 0.5:
        rate = np.random.uniform(0.9, 1.1)
        aug = safe_time_stretch(aug, rate)

    # Random noise
    if np.random.rand() < 0.5:
        noise_amp = 0.005 * np.random.uniform()
        noise = noise_amp * np.random.randn(len(aug)).astype(np.float32)
        aug = aug + noise

    return aug.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Generate MNIST digit audio dataset with augmentations using gTTS."
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="../data/audio_mnist",
        help="Output directory for audio files.",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Target sampling rate for output WAV files.",
    )
    parser.add_argument(
        "--num_samples_per_digit",
        type=int,
        default=50,
        help="Number of augmented audio samples to generate per digit.",
    )
    parser.add_argument(
        "--save_mel",
        action="store_true",
        help="If set, also save log-mel spectrograms as .npy files.",
    )
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    tmp_dir = out_root / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    metadata_path = out_root / "metadata.tsv"
    metadata_lines = ["digit\ttext\tfilename\tsample_idx\n"]

    print(f"Saving audio files to: {out_root.resolve()}")
    print(f"Generating {args.num_samples_per_digit} samples per digit")

    for digit, word in DIGIT_TO_WORD.items():
        text = word
        print(f"\n[Digit {digit}] Base synthesis for '{text}'")

        tmp_mp3 = tmp_dir / f"digit_{digit}.mp3"
        base_audio = synthesize_with_gtts(text, tmp_mp3, args.sample_rate)

        for sample_idx in range(args.num_samples_per_digit):
            audio = augment_audio(base_audio.copy(), args.sample_rate)

            # Normalize audio to avoid clipping
            max_amp = np.max(np.abs(audio))
            if max_amp > 0:
                audio = audio / max_amp * 0.95

            wav_name = f"digit_{digit}_{word}_{sample_idx:03d}.wav"
            wav_path = out_root / wav_name

            sf.write(str(wav_path), audio, args.sample_rate)

            metadata_lines.append(
                f"{digit}\t{text}\t{wav_name}\t{sample_idx}\n"
            )

            # Optional: mel spectrogram
            if args.save_mel:
                mel = librosa.feature.melspectrogram(
                    y=audio,
                    sr=args.sample_rate,
                    n_mels=64,
                    fmax=args.sample_rate // 2,
                )
                mel_db = librosa.power_to_db(mel, ref=np.max)
                mel_path = out_root / f"digit_{digit}_{word}_{sample_idx:03d}_mel.npy"
                np.save(mel_path, mel_db)

    # Write metadata
    metadata_path.write_text("".join(metadata_lines), encoding="utf-8")

    # Cleanup
    for p in tmp_dir.glob("*.mp3"):
        p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    print("\nDone. Audio dataset with augmentations is ready.")


if __name__ == "__main__":
    main()
