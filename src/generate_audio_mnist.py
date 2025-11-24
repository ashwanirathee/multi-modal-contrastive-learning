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
    # gTTS writes to MP3
    tts = gTTS(text=text, lang="en")
    tts.save(str(tmp_mp3))

    # librosa loads and resamples to `sample_rate`, mono=True by default
    audio, _ = librosa.load(str(tmp_mp3), sr=sample_rate, mono=True)
    return audio


def main():
    parser = argparse.ArgumentParser(
        description="Generate simple MNIST digit audio dataset using gTTS."
    )
    parser.add_argument(
        "--out_root",
        type=str,
        default="../data/audio_mnist",
        help="Output directory for audio files (relative to src/).",
    )
    parser.add_argument(
        "--sample_rate",
        type=int,
        default=16000,
        help="Target sampling rate for output WAV files.",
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
    metadata_lines = ["digit\ttext\tfilename\n"]

    print(f"Saving audio files to: {out_root.resolve()}")

    for digit, word in DIGIT_TO_WORD.items():
        text = word  # you can change this to e.g. f"digit {word}" if you prefer
        print(f"Generating audio for digit {digit} ('{text}')")

        tmp_mp3 = tmp_dir / f"digit_{digit}.mp3"
        audio = synthesize_with_gtts(text, tmp_mp3, sample_rate=args.sample_rate)

        # Normalize amplitude to avoid clipping but keep full dynamic range
        max_amp = np.max(np.abs(audio))
        if max_amp > 0:
            audio = audio / max_amp * 0.95

        wav_name = f"digit_{digit}_{word}.wav"
        wav_path = out_root / wav_name

        # Save waveform with soundfile
        sf.write(str(wav_path), audio, args.sample_rate)
        metadata_lines.append(f"{digit}\t{text}\t{wav_name}\n")

        # Optional: save log-mel spectrogram for convenience
        if args.save_mel:
            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=args.sample_rate,
                n_mels=64,
                fmax=args.sample_rate // 2,
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            mel_path = out_root / f"digit_{digit}_{word}_mel.npy"
            np.save(mel_path, mel_db)

    # Write metadata file
    metadata_path.write_text("".join(metadata_lines), encoding="utf-8")

    # Clean up temp mp3 files
    for mp3_file in tmp_dir.glob("*.mp3"):
        mp3_file.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        # Directory not empty (e.g., someone wrote other files) – ignore
        pass

    print("Done. Audio dataset ready.")


if __name__ == "__main__":
    main()
