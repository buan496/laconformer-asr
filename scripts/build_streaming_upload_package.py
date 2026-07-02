import argparse
import io
import tarfile
from pathlib import Path


EXCLUDE_DIRS = {"__pycache__", "tmp_bilingual_exp", "tmp_fixed_smoke", "tmp_smoke", "tmp_local_exp", "checkpoints"}
EXCLUDE_SUFFIXES = {".pyc", ".docx"}


def load_manifest_rows(paths: list[Path]) -> list[tuple[str, str, str]]:
    rows = []
    seen_paths = set()
    for manifest in paths:
        with manifest.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("|")
                if len(parts) != 3:
                    continue
                audio_path, text, lang = parts
                if audio_path in seen_paths:
                    continue
                seen_paths.add(audio_path)
                rows.append((audio_path, text, lang))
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


def server_manifest_text(source_manifest: Path, package_root: str, remote_root: str) -> str:
    lines = []
    with source_manifest.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) != 3:
                continue
            audio_path, text, lang = parts
            rel = relative_audio_path(audio_path)
            server_path = f"{remote_root.rstrip('/')}/{rel.as_posix()}"
            lines.append(f"{server_path}|{text}|{lang}\n")
    return "".join(lines)


def add_text(tar: tarfile.TarFile, arcname: str, text: str):
    data = text.encode("utf-8")
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(data))


def add_executable_text(tar: tarfile.TarFile, arcname: str, text: str):
    data = text.encode("utf-8")
    info = tarfile.TarInfo(arcname)
    info.size = len(data)
    info.mode = 0o755
    tar.addfile(info, io.BytesIO(data))


def should_skip_project_path(path: Path, project_root: Path) -> bool:
    rel = path.relative_to(project_root)
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return True
    if path.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    return False


def add_project(tar: tarfile.TarFile, project_root: Path, package_name: str):
    project_prefix = f"{package_name}/project/speech_recognition_system"
    for path in sorted(project_root.rglob("*")):
        if not path.is_file():
            continue
        if should_skip_project_path(path, project_root):
            continue
        rel = path.relative_to(project_root).as_posix()
        tar.add(path, arcname=f"{project_prefix}/{rel}", recursive=False)


def start_train_script(package_name: str, remote_root: str) -> str:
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
    return f"""20k 训练包使用说明

默认解压路径：{remote_root}

1. 上传：

scp H:\\speech\\server_upload\\asr_20k_package.tar.gz ubuntu@服务器IP:/data/

2. 服务器解压：

cd /data
tar -xzf asr_20k_package.tar.gz
mv asr_20k_package asr_20k
cd {remote_root}
chmod +x *.sh project/speech_recognition_system/server/*.sh

3. 检查环境：

python3 - <<'PY'
import torch, torchaudio
print("torch:", torch.__version__)
print("torchaudio:", torchaudio.__version__)
print("cuda:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
PY

4. 如缺普通依赖：

python3 -m pip install --user flask jiwer tqdm librosa soundfile matplotlib sentencepiece

5. 启动训练：

EPOCHS=100 BATCH_SIZE=24 NUM_WORKERS=8 bash start_train_20k_tuned.sh

显存不足时：

EPOCHS=100 BATCH_SIZE=16 NUM_WORKERS=8 bash start_train_20k_tuned.sh

6. 查看训练：

bash monitor_20k_tuned.sh
tail -f {remote_root}/logs/train_20k_tuned.log
nvidia-smi -l 5

7. 训练产物：

{remote_root}/checkpoints/server_20k_tuned/best_model.pt
{remote_root}/checkpoints/server_20k_tuned/latest_model.pt
{remote_root}/checkpoints/server_20k_tuned/tokenizer.json
{remote_root}/checkpoints/server_20k_tuned/train_summary.json

8. 启动 Web：

bash start_app_20k.sh
"""


def main():
    parser = argparse.ArgumentParser(description="Build a streaming tar.gz upload package")
    parser.add_argument("--project_root", required=True)
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--package_name", default="asr_20k_package")
    parser.add_argument("--remote_root", default="/data/asr_20k")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    train_manifest = Path(args.train_manifest)
    val_manifest = Path(args.val_manifest)
    output = Path(args.output)
    rows = load_manifest_rows([train_manifest, val_manifest])

    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as tar:
        add_project(tar, project_root, args.package_name)
        add_text(
            tar,
            f"{args.package_name}/manifests/train_manifest_20k.txt",
            server_manifest_text(train_manifest, args.package_name, args.remote_root),
        )
        add_text(
            tar,
            f"{args.package_name}/manifests/val_manifest_2k.txt",
            server_manifest_text(val_manifest, args.package_name, args.remote_root),
        )
        add_executable_text(tar, f"{args.package_name}/start_train_20k_tuned.sh", start_train_script(args.package_name, args.remote_root))
        add_executable_text(tar, f"{args.package_name}/monitor_20k_tuned.sh", monitor_script(args.remote_root))
        add_executable_text(tar, f"{args.package_name}/start_app_20k.sh", start_app_script(args.remote_root))
        add_text(tar, f"{args.package_name}/README_20K_PACKAGE.txt", readme_text(args.remote_root))

        for index, (audio_path, _text, _lang) in enumerate(rows, 1):
            src = Path(audio_path)
            if not src.exists():
                raise FileNotFoundError(audio_path)
            rel = relative_audio_path(audio_path)
            tar.add(src, arcname=f"{args.package_name}/{rel.as_posix()}", recursive=False)
            if index % 1000 == 0:
                print(f"added audio: {index}/{len(rows)}", flush=True)

    print(f"written: {output}")
    print(f"audio files: {len(rows)}")


if __name__ == "__main__":
    main()
