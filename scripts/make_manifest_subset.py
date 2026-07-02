import argparse
import random
from collections import defaultdict
from pathlib import Path


def read_manifest(path: Path) -> dict[str, list[str]]:
    grouped = defaultdict(list)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3:
                continue
            grouped[parts[2]].append(line if line.endswith("\n") else line + "\n")
    return grouped


def main():
    parser = argparse.ArgumentParser(description="Create a balanced subset manifest")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--zh", type=int, default=10000)
    parser.add_argument("--en", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    grouped = read_manifest(Path(args.input))
    targets = {"zh": args.zh, "en": args.en}
    rng = random.Random(args.seed)

    selected = []
    for lang, target in targets.items():
        rows = grouped.get(lang, [])
        if len(rows) < target:
            raise ValueError(f"Not enough {lang} rows: required {target}, found {len(rows)}")
        rows = rows[:]
        rng.shuffle(rows)
        selected.extend(rows[:target])

    if args.shuffle:
        rng.shuffle(selected)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        f.writelines(selected)

    print(f"written: {output}")
    print(f"zh: {args.zh}")
    print(f"en: {args.en}")
    print(f"total: {len(selected)}")


if __name__ == "__main__":
    main()
