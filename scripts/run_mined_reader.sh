#!/usr/bin/env bash
# The one-path reader on the mined library: size-matched (8 paths per group) for seeds 0-2, and
# complete for seeds 1-2 (seed 0 is not run here). Resumable: finished seeds are skipped and
# reader answers are cached.
#
#   scripts/run_mined_reader.sh            # PARALLEL=3 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-40}"
PARALLEL="${PARALLEL:-3}"
py=.venv/bin/python
jobs=$(mktemp)
for s in 0 1 2; do
  [[ -f paper/analysis/out/mined_reader-m8-s$s.json ]] || echo "$py paper/analysis/mined_reader.py --seed $s --per-group 8 > runs/logs/mined-reader-m8-s$s.log 2>&1" >>"$jobs"
done
for s in 1 2; do
  [[ -f paper/analysis/out/mined_reader-s$s.json ]] || echo "$py paper/analysis/mined_reader.py --seed $s > runs/logs/mined-reader-s$s.log 2>&1" >>"$jobs"
done
tr '\n' '\0' <"$jobs" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
rm -f "$jobs"
echo "mined-library readers: done"
