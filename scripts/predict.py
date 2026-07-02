import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speech_recognition.dataset import Tokenizer
from speech_recognition.inference import SpeechRecognizer


def main():
    parser = argparse.ArgumentParser(description="Predict one audio file")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()

    if not Path(args.audio).exists():
        sys.exit(f"[ERROR] Audio file not found: {args.audio}")

    tokenizer = Tokenizer.load(args.tokenizer)
    recognizer = SpeechRecognizer(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        vocab_sizes={"zh": tokenizer.vocab_size("zh"), "en": tokenizer.vocab_size("en")},
    )
    result = recognizer.transcribe(args.audio)
    print(f"text: {result['text']}")
    print(f"language: {result['language_name']} ({result['language']})")
    print(f"confidence: {result['confidence']}")
    print(f"duration: {result['duration']}s")


if __name__ == "__main__":
    main()
