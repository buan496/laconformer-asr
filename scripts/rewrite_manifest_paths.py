import argparse
from pathlib import Path


def parse_mapping(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("mapping must be OLD_PREFIX=NEW_PREFIX")
    old, new = raw.split("=", 1)
    if not old or not new:
        raise argparse.ArgumentTypeError("mapping prefixes cannot be empty")
    return old.replace("\\", "/"), new.rstrip("/")


def rewrite_path(path: str, mappings: list[tuple[str, str]]) -> str:
    normalized = path.replace("\\", "/")
    for old_prefix, new_prefix in mappings:
        if normalized.lower().startswith(old_prefix.lower()):
            suffix = normalized[len(old_prefix) :].lstrip("/")
            return f"{new_prefix}/{suffix}" if suffix else new_prefix
    return normalized


def main():
    parser = argparse.ArgumentParser(description="Rewrite manifest audio paths for another machine")
    parser.add_argument("--input", required=True, help="Input manifest path")
    parser.add_argument("--output", required=True, help="Output manifest path")
    parser.add_argument(
        "--map",
        dest="mappings",
        type=parse_mapping,
        action="append",
        required=True,
        help="Path prefix mapping, e.g. 'H:\\speech\\dataset=/data/asr/dataset'",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    rewritten = 0
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8", newline="") as dst:
        for line in src:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3:
                continue
            old_path, transcript, lang = parts
            new_path = rewrite_path(old_path, args.mappings)
            rewritten += int(new_path != old_path.replace("\\", "/"))
            dst.write(f"{new_path}|{transcript}|{lang}\n")
            total += 1

    print(f"written: {output_path}")
    print(f"total: {total}")
    print(f"rewritten: {rewritten}")


if __name__ == "__main__":
    main()
