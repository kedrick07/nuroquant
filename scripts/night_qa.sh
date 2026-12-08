#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p "$HOME/nuroquant_logs" "$HOME/nuroquant_backups"
LOG="$HOME/nuroquant_logs/night_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

while pgrep -f "models.run_rf" >/dev/null; do sleep 30; done
echo "=== RF run finished: $(date)"

echo "=== QA: RF F1"
python -m models.phase3_qa --trial random_forest_F1_main

echo "=== backup"
TS=$(date +%Y%m%d_%H%M)
cp mlflow.db "$HOME/nuroquant_backups/mlflow_$TS.db"
tar -czf "$HOME/nuroquant_backups/mlruns_$TS.tar.gz" mlruns
sha256sum "$HOME/nuroquant_backups/"*"$TS"*

echo "=== QA: all core trials"
python -m models.phase3_qa

echo "=== tests"
python -m pytest -q

echo "=== export"
python -m models.export_results --out-dir results

echo "=== done $(date)"