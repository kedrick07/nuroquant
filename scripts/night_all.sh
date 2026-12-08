#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p "$HOME/nuroquant_logs" "$HOME/nuroquant_backups"
LOG="$HOME/nuroquant_logs/night_all_$(date +%Y%m%d_%H%M).log"
exec > >(tee -a "$LOG") 2>&1

FAILS=()
step () {
  local name="$1"; shift
  echo "=== $name: $(date)"
  "$@"
  local rc=$?
  if [ $rc -ne 0 ]; then echo "!!! FAILED: $name (exit $rc)"; FAILS+=("$name"); fi
  return 0
}

diag () {
  echo "--- diagnostics"
  free -h
  journalctl -k --since "-3 hours" 2>/dev/null | grep -iE "out of memory|oom|killed process" | tail -5 || true
  python - <<'EOF'
import sqlite3, datetime as d
c = sqlite3.connect("file:mlflow.db?mode=ro", uri=True)
f = lambda ms: d.datetime.fromtimestamp(ms/1000).strftime("%H:%M:%S") if ms else None
q = """select r.run_uuid, r.status, r.start_time, r.end_time from runs r join tags t
       on t.run_uuid=r.run_uuid and t.key='trial_id' where t.value='random_forest_F1_main'
       order by r.start_time desc limit 2"""
for u, s, a, b in c.execute(q):
    print("parent", u, s, f(a), f(b))
    for cu, cs, ca, cb in c.execute("""select r.run_uuid, r.status, r.start_time, r.end_time from runs r join tags t
        on t.run_uuid=r.run_uuid and t.key='mlflow.parentRunId' where t.value=? and r.status!='FINISHED'""", (u,)):
        print("  child", cu, cs, f(ca), f(cb))
        for k, v in c.execute("select key, value from tags where run_uuid=? and key not like 'mlflow.%'", (cu,)):
            print("    ", k, "=", v[:200])
EOF
}

if [ -n "$(git status --porcelain)" ]; then
  echo "Dirty tree. Commit or stash first:"; git status --short; exit 1
fi
echo "HEAD: $(git rev-parse HEAD)"

echo "=== RF F1 attempt 1: $(date)"
if ! time python -m models.run_rf F1 core main; then
  echo "!!! attempt 1 failed"
  diag
  sleep 60
  echo "=== RF F1 attempt 2: $(date)"
  if ! time python -m models.run_rf F1 core main; then
    echo "!!! attempt 2 failed"
    FAILS+=("rf_f1_run")
    diag
  fi
fi

if [[ ! " ${FAILS[*]:-} " =~ " rf_f1_run " ]]; then
  step "QA RF F1" python -m models.phase3_qa --trial random_forest_F1_main
fi

TS=$(date +%Y%m%d_%H%M)
step "backup db" cp mlflow.db "$HOME/nuroquant_backups/mlflow_$TS.db"
step "backup mlruns" tar -czf "$HOME/nuroquant_backups/mlruns_$TS.tar.gz" mlruns
sha256sum "$HOME/nuroquant_backups/"*"$TS"* || true

step "QA all core trials" python -m models.phase3_qa
step "pytest" python -m pytest -q
step "export" python -m models.export_results --out-dir results

echo "=== SUMMARY $(date)"
if [ ${#FAILS[@]} -eq 0 ]; then echo "ALL STEPS PASSED"; else echo "FAILED: ${FAILS[*]}"; fi