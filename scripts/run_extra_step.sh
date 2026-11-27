#!/usr/bin/env bash
# Extra-step repair: on each repaired full-guidelines library, make conditional the
# steps a skill forces but agents skip (`--mode extra`), then score every result (main and exact).
# Resumable: finished runs are skipped, teacher answers cached. Each run uses its own teacher.
#
#   caffeinate -i scripts/run_extra_step.sh            # PARALLEL=4 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-25}"
PARALLEL="${PARALLEL:-4}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}

jobs=$(mktemp)
for t in "" "haiku-"; do for s in 0 1 2; do for base in place-real guided guidelines; do
  run="abcd-${t}${base}-repair-n200-s$s"
  echo "$py -m sslcs.trace_repair --run $run --mode extra > runs/logs/extra-step-$run-xrepair.log 2>&1" >>"$jobs"
done; done; done
pool "$jobs"
rm -f "$jobs"

$py -m sslcs.procedures --runs 'abcd-*xrepair-n200-s[012]' >runs/logs/extra-step-procedures-xrepair.log 2>&1
echo "extra-step repair: done"
