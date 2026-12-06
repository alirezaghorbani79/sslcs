#!/usr/bin/env bash
# Seeds 3-5 for the repair grid (Sonnet): placement, verified repair of the placed, messages +
# guidelines and guidelines-only libraries, the repair without the routing fix and the unverified
# baseline; then the routing fix alone (no revision, no teacher call) for every placed library.
# Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_more_seeds.sh            # PARALLEL=4 by default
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
for s in 3 4 5; do
  done_run "abcd-place-real-n200-s$s" ||
    echo "$py -m sslcs.place --base abcd-guidelines-n200-s$s > runs/logs/seeds-place-s$s.log 2>&1" >>"$jobs"
done
pool "$jobs"

: >"$jobs"
for s in 3 4 5; do
  for base in place-real guided guidelines; do
    run="abcd-$base-n200-s$s"
    done_run "abcd-$base-repair-n200-s$s" ||
      echo "$py -m sslcs.trace_repair --run $run > runs/logs/seeds-$run-repair.log 2>&1" >>"$jobs"
  done
  run="abcd-place-real-n200-s$s"
  done_run "abcd-place-real-prepair-n200-s$s" ||
    echo "$py -m sslcs.trace_repair --run $run --no-route-fix > runs/logs/seeds-$run-prepair.log 2>&1" >>"$jobs"
done
pool "$jobs"

: >"$jobs"
for s in 3 4 5; do
  run="abcd-place-real-n200-s$s"
  done_run "abcd-place-real-urepair-n200-s$s" ||
    echo "$py -m sslcs.trace_repair --run $run --mode unverified > runs/logs/seeds-$run-urepair.log 2>&1" >>"$jobs"
done
pool "$jobs"

# the routing fix alone: a support threshold no group reaches, so nothing is revised
for t in "" "haiku-"; do for s in 0 1 2 3 4 5; do
  run="abcd-${t}place-real-n200-s$s"
  [[ -d "runs/induction/$run" ]] || continue
  done_run "abcd-${t}place-real-rfix-n200-s$s" ||
    SSLCS_TEACHER_SCRIPT=/usr/bin/false $py -m sslcs.trace_repair --run "$run" --min-traces 1000000 \
      --name "abcd-${t}place-real-rfix-n200-s$s" >"runs/logs/seeds-$run-rfix.log" 2>&1
done; done

$py -m sslcs.procedures --runs 'abcd-*-n200-s[345]' >runs/logs/seeds-procedures.log 2>&1
$py -m sslcs.procedures --runs 'abcd-*rfix-n200-s[012345]' >runs/logs/seeds-procedures-rfix.log 2>&1
rm -f "$jobs"
grep -h "FAILED" runs/logs/seeds-*.log || true
echo "more seeds: done"
