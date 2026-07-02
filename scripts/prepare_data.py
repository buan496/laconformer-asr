import argparse
from pathlib import Path

import torchaudio
from tqdm import tqdm


def get_duration(path: Path) -> float:
    info = torchaudio.info(str(path))
    return 0.0 if info.sample_rate == 0 else info.num_frames / info.sample_rate


def resolve_existing(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Expected one of: " + ", ".join(str(candidate) for candidate in candidates))


def prepare_aishell(data_dir: Path, split: str, max_duration: float):
    """将AISHELL-1转写文本和wav音频整理为统一manifest记录。"""

    transcript_file = resolve_existing(
        data_dir / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt",
        data_dir / "data" / "transcript" / "aishell_transcript_v0.8.txt",
        data_dir / "transcript" / "aishell_transcript_v0.8.txt",
    )
    wav_root = resolve_existing(
        data_dir / "data_aishell" / "wav",
        data_dir / "data" / "wav",
        data_dir / "wav",
    )

    # AISHELL转写文件中的话语编号与wav文件名主干一致。
    transcripts = {}
    with transcript_file.open(encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                transcripts[parts[0]] = parts[1].replace(" ", "")

    splits = ["train", "dev", "test"] if split == "all" else [split]
    wav_files = []
    for split_name in splits:
        split_dir = wav_root / split_name
        if split_dir.exists():
            wav_files.extend(sorted(split_dir.rglob("*.wav")))

    entries = []
    skipped = 0
    total_duration = 0.0
    for wav_path in tqdm(wav_files, desc="AISHELL"):
        transcript = transcripts.get(wav_path.stem)
        if not transcript:
            skipped += 1
            continue
        duration = get_duration(wav_path)

        # 过滤过长语音，避免训练batch长度差异过大导致显存不稳定。
        if duration <= 0 or duration > max_duration:
            skipped += 1
            continue
        total_duration += duration
        entries.append((wav_path, transcript, "zh"))
    return entries, skipped, total_duration


def prepare_librispeech(data_dir: Path, split: str, max_duration: float):
    """将LibriSpeech的.trans.txt文本和FLAC音频整理为manifest记录。"""

    split_map = {
        "train": ["train-clean-100"],
        "dev": ["dev-clean"],
        "test": ["test-clean"],
        "all": ["train-clean-100", "dev-clean", "test-clean"],
    }
    entries = []
    skipped = 0
    total_duration = 0.0
    for split_name in split_map[split]:
        split_dir = data_dir / split_name
        if not split_dir.exists():
            continue
        trans_files = sorted(split_dir.rglob("*.trans.txt"))
        for trans_file in tqdm(trans_files, desc=f"LibriSpeech {split_name}"):
            with trans_file.open(encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) != 2:
                        skipped += 1
                        continue
                    utterance_id, transcript = parts

                    # LibriSpeech音频文件名与utterance id一致。
                    audio_path = trans_file.parent / f"{utterance_id}.flac"
                    if not audio_path.exists():
                        skipped += 1
                        continue
                    duration = get_duration(audio_path)
                    if duration <= 0 or duration > max_duration:
                        skipped += 1
                        continue
                    total_duration += duration
                    entries.append((audio_path, transcript.lower(), "en"))
    return entries, skipped, total_duration


def main():
    parser = argparse.ArgumentParser(description="Prepare manifest files for AISHELL-1 and LibriSpeech")
    parser.add_argument("--source", required=True, choices=["aishell", "librispeech"])
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_duration", type=float, default=20.0)
    parser.add_argument("--split", choices=["train", "dev", "test", "all"], default="all")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output = Path(args.output)
    if args.source == "aishell":
        entries, skipped, total_duration = prepare_aishell(data_dir, args.split, args.max_duration)
    else:
        entries, skipped, total_duration = prepare_librispeech(data_dir, args.split, args.max_duration)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for audio_path, transcript, lang in entries:
            # ASRDataset读取的统一格式：audio_path|transcript|lang。
            f.write(f"{audio_path.resolve()}|{transcript}|{lang}\n")

    avg_duration = total_duration / len(entries) if entries else 0.0
    print(f"total samples: {len(entries)}")
    print(f"skipped: {skipped}")
    print(f"avg duration: {avg_duration:.2f}s")


if __name__ == "__main__":
    main()
