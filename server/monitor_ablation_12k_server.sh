#!/usr/bin/env bash
set -euo pipefail

ROOT="${ASR_12K_ROOT:-/data/asr_12k}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "== GPU =="
nvidia-smi || true

echo
echo "== Ablation Logs =="
ls -lh "$ROOT/logs"/ablation_12k_*.log 2>/dev/null || true

echo
echo "== Latest Metrics By Case =="
"$PYTHON_BIN" - <<PY
import json
from pathlib import Path

root = Path("$ROOT") / "checkpoints" / "ablation_12k"
if not root.exists():
    print(f"{root} not found")
    raise SystemExit

for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
    summary = case_dir / "train_summary.json"
    if not summary.exists():
        print(f"{case_dir.name}: no summary yet")
        continue
    data = json.loads(summary.read_text(encoding="utf-8"))
    metrics = data.get("metrics", {})
    val = metrics.get("validation", {})
    print(
        f"{case_dir.name:14s} "
        f"epoch={data.get('epoch', metrics.get('epoch', 'NA'))} "
        f"loss={metrics.get('train_loss', 'NA')} "
        f"avg={metrics.get('avg_error', 'NA')} "
        f"zh={val.get('zh', {}).get('CER', 'NA')} "
        f"en={val.get('en', {}).get('WER', 'NA')} "
        f"lang={val.get('language_accuracy', 'NA')}"
    )
PY

echo
echo "== Tail Current Logs =="
for log in "$ROOT"/logs/ablation_12k_*.log; do
  [ -f "$log" ] || continue
  echo
  echo "---- $log ----"
  tail -n 20 "$log"
done
