#!/usr/bin/env bash
# The check guard (--guard-checks): repair with the clean and with the drifted log, then the
# extra-step pass, rejecting revisions that open an unguarded path to a consequential tool (Sonnet,
# placed libraries, seeds 0-2). Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_guard.sh            # PARALLEL=3 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-15}"
PARALLEL="${PARALLEL:-3}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

jobs=$(mktemp)
for s in 0 1 2; do
  for tag in g:"" d50g:"--drift 0.5"; do
    name="abcd-place-real-${tag%%:*}-repair-n200-s$s"
    done_run "$name" ||
      echo "$py -m sslcs.trace_repair --run abcd-place-real-n200-s$s ${tag#*:} --guard-checks --name $name > runs/logs/guard-$name.log 2>&1" >>"$jobs"
  done
done
pool "$jobs"

: >"$jobs"
for s in 0 1 2; do
  for tag in g:"" d50g:"--drift 0.5"; do
    run="abcd-place-real-${tag%%:*}-repair-n200-s$s"
    name="abcd-place-real-${tag%%:*}-repair-xrepair-n200-s$s"
    done_run "$name" ||
      echo "$py -m sslcs.trace_repair --run $run --mode extra ${tag#*:} --guard-checks --name $name > runs/logs/guard-$name.log 2>&1" >>"$jobs"
  done
done
pool "$jobs"

$py -m sslcs.procedures --runs 'abcd-place-real-*g-repair*-n200-s[012]' >runs/logs/guard-procedures.log 2>&1
rm -f "$jobs"
grep -h "FAILED" runs/logs/guard-*.log || true
echo "guard: done"
