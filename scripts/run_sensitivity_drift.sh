#!/usr/bin/env bash
# Robustness of the repair (Sonnet, placed libraries, seeds 0-2): the support thresholds and the
# number of conversations shown per deviation, and practice drift, where in half of the request
# types every agent skips the checks before consequential actions (verified repair, then the
# extra-step pass, on the drifted log). Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_sensitivity_drift.sh            # PARALLEL=4 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-25}"
PARALLEL="${PARALLEL:-4}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

jobs=$(mktemp)
for s in 0 1 2; do
  run="abcd-place-real-n200-s$s"
  for setting in "m2:--min-traces 2" "m5:--min-traces 5" "s10:--min-share 0.1" \
    "s30:--min-share 0.3" "c1:--per-group 1" "c5:--per-group 5"; do
    tag="${setting%%:*}"
    name="abcd-place-real-sens$tag-n200-s$s"
    done_run "$name" ||
      echo "$py -m sslcs.trace_repair --run $run ${setting#*:} --name $name > runs/logs/sens-$name.log 2>&1" >>"$jobs"
  done
  done_run "abcd-place-real-d50-repair-n200-s$s" ||
    echo "$py -m sslcs.trace_repair --run $run --drift 0.5 > runs/logs/drift-$run.log 2>&1" >>"$jobs"
done
pool "$jobs"

: >"$jobs"
for s in 0 1 2; do
  run="abcd-place-real-d50-repair-n200-s$s"
  done_run "abcd-place-real-d50-repair-xrepair-n200-s$s" ||
    echo "$py -m sslcs.trace_repair --run $run --mode extra --drift 0.5 > runs/logs/drift-$run-x.log 2>&1" >>"$jobs"
done
pool "$jobs"

$py -m sslcs.procedures --runs 'abcd-place-real-sens*-n200-s[012]' >runs/logs/sens-procedures.log 2>&1
$py -m sslcs.procedures --runs 'abcd-place-real-d50-*-n200-s[012]' >runs/logs/drift-procedures.log 2>&1
rm -f "$jobs"
grep -h "FAILED" runs/logs/sens-*.log runs/logs/drift-*.log || true
echo "sensitivity and drift: done"
