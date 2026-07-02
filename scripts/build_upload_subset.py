import argparse
import shutil
from pathlib import Path


def load_rows(manifest_paths: list[Path]) -> list[tuple[str, str, str]]:
    rows = []
    seen = set()
    for manifest_path in manifest_paths:
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if len(parts) != 3:
                    continue
                audio_path, text, lang = parts
                key = (audio_path, text, lang)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(key)
    return rows


def relative_audio_path(audio_path: str) -> Path:
    normalized = audio_path.replace("\\", "/")
    markers = {
        "/aishell/data_aishell/": Path("dataset/aishell/data_aishell"),
        "/librispeech/LibriSpeech/": Path("dataset/librispeech/LibriSpeech"),
    }
    lower = normalized.lower()
    for marker, target_root in markers.items():
        index = lower.find(marker.lower())
        if index >= 0:
            suffix = normalized[index + len(marker) :]
            return target_root / Path(suffix)
    raise ValueError(f"Unsupported audio path: {audio_path}")


def server_audio_path(relative_path: Path, remote_root: str) -> str:
    return f"{remote_root.rstrip('/')}/{relative_path.as_posix()}"


def write_manifest(rows: list[tuple[str, str, str]], source_manifest: Path, output_manifest: Path, remote_root: str):
    selected = []
    wanted = {row[0]: row for row in rows}
    with source_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3:
                continue
            audio_path, text, lang = parts
            if audio_path not in wanted:
                continue
            rel = relative_audio_path(audio_path)
            selected.append(f"{server_audio_path(rel, remote_root)}|{text}|{lang}\n")

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8", newline="") as f:
        f.writelines(selected)


def main():
    parser = argparse.ArgumentParser(description="Build a compact upload package from subset manifests")
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--remote_root", default="/data/asr_12k")
    args = parser.parse_args()

    train_manifest = Path(args.train_manifest)
    val_manifest = Path(args.val_manifest)
    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    manifests_dir = output_dir / "manifests"

    rows = load_rows([train_manifest, val_manifest])
    copied = 0
    skipped = 0
    for audio_path, _text, _lang in rows:
        src = Path(audio_path)
        if not src.exists():
            raise FileNotFoundError(audio_path)
        rel = relative_audio_path(audio_path)
        dst = data_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            skipped += 1
            continue
        shutil.copy2(src, dst)
        copied += 1

    write_manifest(rows, train_manifest, manifests_dir / "train_manifest_12k.txt", args.remote_root)
    write_manifest(rows, val_manifest, manifests_dir / "val_manifest_2k.txt", args.remote_root)

    print(f"rows: {len(rows)}")
    print(f"copied: {copied}")
    print(f"skipped_existing: {skipped}")
    print(f"output_dir: {output_dir}")


if __name__ == "__main__":
    main()
