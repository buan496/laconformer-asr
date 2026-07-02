import argparse
import io
import tarfile
from pathlib import Path


def load_manifest_rows(path: Path) -> list[tuple[str, str, str]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) == 3:
                rows.append((parts[0], parts[1], parts[2]))
    return rows


def relative_audio_path(audio_path: str) -> Path:
    normalized = audio_path.replace("\\", "/")
    lower = normalized.lower()
    mappings = [
        ("/aishell/data_aishell/", Path("data/dataset/aishell/data_aishell")),
        ("/librispeech/librispeech/", Path("data/dataset/librispeech/LibriSpeech")),
    ]
    for marker, target in mappings:
        index = lower.find(marker)
        if index >= 0:
            suffix = normalized[index + len(marker) :]
            return target / Path(suffix)
    raise ValueError(f"Unsupported audio path: {audio_path}")


def server_manifest_text(source_manifest: Path, remote_root: str) -> str:
    lines = []
    for audio_path, text, lang in load_manifest_rows(source_manifest):
        rel = relative_audio_path(audio_path)
        server_path = f"{remote_root.rstrip('/')}/{rel.as_posix()}"
        lines.append(f"{server_path}|{text}|{lang}\n")
    return "".join(lines)


def add_text(tar: tarfile.TarFile, arcname: str, text: str, mode: int = 0o644) -> None:
    data = text.encode("utf-8")
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = mode
    tar.addfile(info, io.BytesIO(data))


def start_train_script(remote_root: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

ROOT="${{ASR_20K_ROOT:-{remote_root}}}"
PROJECT="$ROOT/project/speech_recognition_system"
PYTHON_BIN="${{PYTHON_BIN:-python3}}"

cd "$PROJECT"
mkdir -p "$ROOT/logs" "$ROOT/checkpoints/server_20k_tuned"

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${{CUDA_VISIBLE_DEVICES:-0}}"

EPOCHS="${{EPOCHS:-100}}"
BATCH_SIZE="${{BATCH_SIZE:-24}}"
NUM_WORKERS="${{NUM_WORKERS:-8}}"
LR="${{LR:-0.0005}}"
WARMUP_STEPS="${{WARMUP_STEPS:-2000}}"
LANG_LOSS_WEIGHT="${{LANG_LOSS_WEIGHT:-0.1}}"

nohup "$PYTHON_BIN" scripts/train.py \\
  --train_manifest "$ROOT/manifests/train_manifest_20k.txt" \\
  --val_manifest "$ROOT/manifests/val_manifest_2k.txt" \\
  --tokenizer "$ROOT/checkpoints/server_20k_tuned/tokenizer.json" \\
  --checkpoint_dir "$ROOT/checkpoints/server_20k_tuned" \\
  --epochs "$EPOCHS" \\
  --batch_size "$BATCH_SIZE" \\
  --n_conformer 12 \\
  --d_model 256 \\
  --inject_layer 6 \\
  --device cuda \\
  --lr "$LR" \\
  --warmup_steps "$WARMUP_STEPS" \\
  --lang_loss_weight "$LANG_LOSS_WEIGHT" \\
  --num_workers "$NUM_WORKERS" \\
  --save_every 1 \\
  --no_augment \\
  --auto_resume \\
  > "$ROOT/logs/train_20k_tuned.log" 2>&1 &

echo $! > "$ROOT/logs/train_20k_tuned.pid"
echo "20k tuned training started, pid=$(cat "$ROOT/logs/train_20k_tuned.pid")"
echo "log: $ROOT/logs/train_20k_tuned.log"
"""


def monitor_script(remote_root: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

ROOT="${{ASR_20K_ROOT:-{remote_root}}}"
PYTHON_BIN="${{PYTHON_BIN:-python3}}"

echo "== Process =="
if [ -f "$ROOT/logs/train_20k_tuned.pid" ]; then
  PID="$(cat "$ROOT/logs/train_20k_tuned.pid")"
  ps -p "$PID" -o pid,etime,stat,cmd || true
else
  echo "$ROOT/logs/train_20k_tuned.pid not found"
fi

echo
echo "== GPU =="
nvidia-smi || true

echo
echo "== Latest Log =="
tail -n 80 "$ROOT/logs/train_20k_tuned.log" || true

echo
echo "== Checkpoints =="
ls -lh "$ROOT/checkpoints/server_20k_tuned" 2>/dev/null || true

echo
echo "== Summary =="
if [ -f "$ROOT/checkpoints/server_20k_tuned/train_summary.json" ]; then
  "$PYTHON_BIN" - <<PY
import json
with open("$ROOT/checkpoints/server_20k_tuned/train_summary.json", encoding="utf-8") as f:
    data = json.load(f)
print(json.dumps(data.get("metrics", data), ensure_ascii=False, indent=2))
PY
else
  echo "train_summary.json not generated yet"
fi
"""


def start_app_script(remote_root: str) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

ROOT="${{ASR_20K_ROOT:-{remote_root}}}"
PROJECT="$ROOT/project/speech_recognition_system"
PYTHON_BIN="${{PYTHON_BIN:-python3}}"

cd "$PROJECT"
mkdir -p "$ROOT/logs"

export ASR_CHECKPOINT="${{ASR_CHECKPOINT:-$ROOT/checkpoints/server_20k_tuned/best_model.pt}}"
export ASR_TOKENIZER="${{ASR_TOKENIZER:-$ROOT/checkpoints/server_20k_tuned/tokenizer.json}}"
export PORT="${{PORT:-5000}}"
export PYTHONUNBUFFERED=1

nohup "$PYTHON_BIN" app.py > "$ROOT/logs/app_20k.log" 2>&1 &
echo $! > "$ROOT/logs/app_20k.pid"
echo "app started, pid=$(cat "$ROOT/logs/app_20k.pid"), port=$PORT"
echo "log: $ROOT/logs/app_20k.log"
"""


def readme_text(remote_root: str) -> str:
    return f"""ASR 20k incremental package

This package is intended to be extracted over a copy of /data/asr_12k.
It contains only:
- newly added 8,000 training audio files;
- 20k train manifest and 2k validation manifest with paths under {remote_root};
- 20k tuned training / monitor / app scripts.

Server steps:

cd /data
cp -a /data/asr_12k /data/asr_20k
tar -xzf /data/asr_20k_increment_package.tar.gz -C /data/asr_20k
cd /data/asr_20k
chmod +x *.sh project/speech_recognition_system/server/*.sh 2>/dev/null || chmod +x *.sh

Check Python and GPU:

python3 - <<'PY'
import torch, torchaudio
print("torch:", torch.__version__)
print("torchaudio:", torchaudio.__version__)
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

Start training:

EPOCHS=100 BATCH_SIZE=24 NUM_WORKERS=8 bash start_train_20k_tuned.sh

If GPU memory is not enough:

EPOCHS=100 BATCH_SIZE=16 NUM_WORKERS=8 bash start_train_20k_tuned.sh

Monitor:

bash monitor_20k_tuned.sh
tail -f {remote_root}/logs/train_20k_tuned.log
nvidia-smi -l 5
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 12k-to-20k incremental upload package")
    parser.add_argument("--manifest_12k", required=True)
    parser.add_argument("--manifest_20k", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--remote_root", default="/data/asr_20k")
    args = parser.parse_args()

    manifest_12k = Path(args.manifest_12k)
    manifest_20k = Path(args.manifest_20k)
    val_manifest = Path(args.val_manifest)
    output = Path(args.output)

    rows_12k = load_manifest_rows(manifest_12k)
    rows_20k = load_manifest_rows(manifest_20k)
    paths_12k = {row[0] for row in rows_12k}
    incremental_rows = [row for row in rows_20k if row[0] not in paths_12k]

    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as tar:
        add_text(tar, "manifests/train_manifest_20k.txt", server_manifest_text(manifest_20k, args.remote_root))
        add_text(tar, "manifests/val_manifest_2k.txt", server_manifest_text(val_manifest, args.remote_root))
        add_text(tar, "start_train_20k_tuned.sh", start_train_script(args.remote_root), 0o755)
        add_text(tar, "monitor_20k_tuned.sh", monitor_script(args.remote_root), 0o755)
        add_text(tar, "start_app_20k.sh", start_app_script(args.remote_root), 0o755)
        add_text(tar, "README_20K_INCREMENT.txt", readme_text(args.remote_root))

        for index, (audio_path, _text, _lang) in enumerate(incremental_rows, 1):
            src = Path(audio_path)
            if not src.exists():
                raise FileNotFoundError(audio_path)
            rel = relative_audio_path(audio_path)
            tar.add(src, arcname=rel.as_posix(), recursive=False)
            if index % 1000 == 0:
                print(f"added incremental audio: {index}/{len(incremental_rows)}", flush=True)

    zh = sum(1 for _p, _t, lang in incremental_rows if lang == "zh")
    en = sum(1 for _p, _t, lang in incremental_rows if lang == "en")
    print(f"written: {output}")
    print(f"12k train rows: {len(rows_12k)}")
    print(f"20k train rows: {len(rows_20k)}")
    print(f"incremental audio files: {len(incremental_rows)} (zh={zh}, en={en})")


if __name__ == "__main__":
    main()
