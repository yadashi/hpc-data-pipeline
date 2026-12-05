#!/bin/bash
# Run the final benchmark matrix into ONE file: results/benchmark_final.csv
#
# Usage (from the repository root):
#   ./run_benchmark_final.sh             # run everything that is missing
#   ./run_benchmark_final.sh --dry-run   # only list what would run / be skipped
#   REPEATS=3 ./run_benchmark_final.sh   # 3 runs per configuration
#
# The script is resumable: a configuration is skipped once the CSV already
# holds REPEATS full-epoch rows for it, so it can be stopped (Ctrl+C) and
# restarted at any time. Each run also writes a log to results/logs/.
#
# Every run uses the same seed, batch size and epoch count so all rows are
# comparable. Speedups are relative to the uncached workers=0 baseline.

set -u -o pipefail

OUTPUT="results/benchmark_final.csv"
LOG_DIR="results/logs"
EPOCHS=2
REPEATS="${REPEATS:-1}"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

cd "$(dirname "$0")"
mkdir -p "$LOG_DIR"

# Always use the project's own virtual environment, whatever is activated in
# the calling shell. Override with PYTHON=/path/to/python if needed.
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
if ! "$PYTHON" -c "import numpy, pandas, psutil, torch, torchvision, PIL" 2>/dev/null; then
  echo "ERROR: $PYTHON cannot import the required packages."
  echo "Install them with: $PYTHON -m pip install -r ../requirements.txt"
  exit 1
fi
echo "Using Python: $PYTHON"

# Keep macOS awake during runs; on Linux/Colab caffeinate does not exist.
KEEP_AWAKE=()
command -v caffeinate >/dev/null && KEEP_AWAKE=(caffeinate -i)

# batch workers prefetch persistent(on/off) cache(none/mmap/memory)
MATRIX=(
  # 1. Parallel loading: worker sweep (prefetch 2, persistent off, no cache)
  "32 0 - off none"
  "32 1 2 off none"
  "32 2 2 off none"
  "32 4 2 off none"
  "32 8 2 off none"
  # 2. Caching alone: decoded-image cache, main process only
  "32 0 - off mmap"
  # 3. Persistent workers alone (compare with "32 4 2 off none")
  "32 4 2 on none"
  # 4. All techniques combined: workers + prefetch + persistent + cache
  "32 4 2 on mmap"
  # 5. Prefetching: deeper prefetch queue (compare with prefetch 2)
  "32 4 4 off none"
  # 6. Cache + parallel loading without persistent workers (optional)
  "32 4 2 off mmap"
)

# Count completed full-epoch rows in the CSV for one configuration.
completed_runs() {
  "$PYTHON" - "$OUTPUT" "$EPOCHS" "$@" <<'EOF'
import csv, sys
from pathlib import Path
path, epochs, batch, workers, prefetch, persistent, cache = sys.argv[1:]
if not Path(path).exists():
    print(0); sys.exit()
want_prefetch = "" if workers == "0" else prefetch
want_persistent = "True" if persistent == "on" else "False"
count = 0
for row in csv.DictReader(open(path, newline="")):
    row_cache = row.get("cache_mode") or "none"
    if (row["full_epoch"] == "True" and row["epochs"] == epochs
            and row["batch_size"] == batch and row["workers"] == workers
            and row["prefetch_factor"] == want_prefetch
            and row["persistent_workers"] == want_persistent
            and row_cache == cache):
        count += 1
print(count)
EOF
}

total=${#MATRIX[@]}
index=0
failed=()

for entry in "${MATRIX[@]}"; do
  read -r batch workers prefetch persistent cache <<<"$entry"
  index=$((index + 1))

  args=(--output "$OUTPUT" --epochs "$EPOCHS" --batch-size "$batch" --workers "$workers")
  name="b${batch}_w${workers}"
  if [[ "$workers" != "0" ]]; then
    args+=(--prefetch-factor "$prefetch")
    name+="_pf${prefetch}_p${persistent}"
    [[ "$persistent" == "on" ]] && args+=(--persistent-workers)
  fi
  if [[ "$cache" != "none" ]]; then
    args+=(--cache "$cache")
    name+="_cache-${cache}"
  fi

  done_count=$(completed_runs "$batch" "$workers" "$prefetch" "$persistent" "$cache")

  while (( done_count < REPEATS )); do
    run_number=$((done_count + 1))
    log="$LOG_DIR/${name}_run${run_number}.log"
    echo "[$index/$total] $name run $run_number/$REPEATS -> $log"
    if (( DRY_RUN )); then
      echo "    $PYTHON src/benchmark_experiment.py ${args[*]}"
      break
    fi
    if ! ${KEEP_AWAKE[@]+"${KEEP_AWAKE[@]}"} "$PYTHON" src/benchmark_experiment.py "${args[@]}" 2>&1 | tee "$log"; then
      echo "!! $name run $run_number failed; see $log"
      failed+=("$name run $run_number")
      break
    fi
    done_count=$(completed_runs "$batch" "$workers" "$prefetch" "$persistent" "$cache")
  done

  if (( done_count >= REPEATS )); then
    echo "[$index/$total] $name: $done_count/$REPEATS done, skipping"
  fi
done

echo
if (( ${#failed[@]} )); then
  echo "Failed runs (rerun the script to retry):"
  printf '  %s\n' "${failed[@]}"
fi

if [[ -f "$OUTPUT" ]]; then
  echo "===== $OUTPUT ====="
  "$PYTHON" - "$OUTPUT" <<'EOF'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
if "cache_mode" not in d:
    d["cache_mode"] = "none"
d["cache_mode"] = d["cache_mode"].fillna("none")
cols = ["batch_size", "workers", "prefetch_factor", "persistent_workers", "cache_mode",
        "total_time_sec", "throughput_images_sec", "iterator_startup_sec",
        "data_waiting_percent", "compute_percent", "speedup_vs_workers0"]
print(d[cols].sort_values(cols[:5]).to_string(index=False))
EOF
fi
