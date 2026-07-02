import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speech_recognition.dataset import Tokenizer
from speech_recognition.inference import SpeechRecognizer
from speech_recognition.metrics import evaluate_results


def main():
    parser = argparse.ArgumentParser(description="Evaluate ASR manifests")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokenizer = Tokenizer.load(args.tokenizer)
    recognizer = SpeechRecognizer(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        vocab_sizes={"zh": tokenizer.vocab_size("zh"), "en": tokenizer.vocab_size("en")},
    )

    samples = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) == 3:
                samples.append(parts)

    results = []
    for audio_path, reference, language in tqdm(samples, desc="Evaluate"):
        prediction = recognizer.transcribe(audio_path)
        results.append(
            {
                "audio_path": audio_path,
                "reference": reference,
                "hypothesis": prediction["text"],
                "language": language,
                "predicted_language": prediction["language"],
                "confidence": prediction["confidence"],
                "duration": prediction["duration"],
            }
        )

    report = evaluate_results(results)
    print(f"{'Language':<8} {'Count':>8} {'Metric':>12}")
    print("-" * 30)
    if "zh" in report:
        print(f"{'zh':<8} {report['zh']['count']:>8} {report['zh']['CER']:>11.2f}%")
    if "en" in report:
        print(f"{'en':<8} {report['en']['count']:>8} {report['en']['WER']:>11.2f}%")
    print("-" * 30)
    print(f"{'avg':<8} {len(results):>8} {report['overall_avg']:>11.2f}%")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"report": report, "results": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
