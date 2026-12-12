#!/usr/bin/env bash
# Independent validation of the check guard (Sonnet, placed libraries, seeds 3-5, which the guard
# was not developed on): a drifted log with another share of request types (--drift 0.3), and the
# clean log, each repaired and given the extra-step pass with and without --guard-checks.
# Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_guard_validation.sh            # PARALLEL=3 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-20}"
PARALLEL="${PARALLEL:-3}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

# verified passes: drifted with and without the guard, clean with the guard (clean without it exists)
jobs=$(mktemp)
for s in 3 4 5; do
  for spec in "d30:--drift 0.3" "d30g:--drift 0.3 --guard-checks" "g:--guard-checks"; do
    name="abcd-place-real-${spec%%:*}-repair-n200-s$s"
    done_run "$name" ||
      echo "$py -m sslcs.trace_repair --run abcd-place-real-n200-s$s ${spec#*:} --name $name > runs/logs/guardval-$name.log 2>&1" >>"$jobs"
  done
done
pool "$jobs"

# extra-step passes on each
: >"$jobs"
for s in 3 4 5; do
  for spec in "d30:--drift 0.3" "d30g:--drift 0.3 --guard-checks" "g:--guard-checks" ":"; do
    tag="${spec%%:*}"
    run="abcd-place-real-${tag:+$tag-}repair-n200-s$s"
    name="abcd-place-real-${tag:+$tag-}repair-xrepair-n200-s$s"
    done_run "$name" ||
      echo "$py -m sslcs.trace_repair --run $run --mode extra ${spec#*:} --name $name > runs/logs/guardval-$name.log 2>&1" >>"$jobs"
  done
done
pool "$jobs"

$py -m sslcs.procedures --runs 'abcd-place-real-*repair*-n200-s[345]' >runs/logs/guardval-procedures.log 2>&1
rm -f "$jobs"
grep -h "FAILED" runs/logs/guardval-*.log || true
echo "guard validation: done"
