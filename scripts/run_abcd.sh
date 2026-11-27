#!/usr/bin/env bash
# ABCD repair grid: trace-verified repair and its controls, then incomplete guidelines.
# Resumable: finished runs are skipped and teacher answers are cached.
#
#   caffeinate -i scripts/run_abcd.sh            # PARALLEL=4 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-25}"
PARALLEL="${PARALLEL:-4}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}

# 1. full guidelines: repair the placed, the messages + guidelines and the guidelines-only libraries
jobs=$(mktemp)
for t in "" "haiku-"; do for s in 0 1 2; do
  for base in place-real guided guidelines; do
    run="abcd-${t}${base}-n200-s$s"
    echo "$py -m sslcs.trace_repair --run $run > runs/logs/grid-$run-repair.log 2>&1" >>"$jobs"
  done
  run="abcd-${t}place-real-n200-s$s"
  echo "$py -m sslcs.trace_repair --run $run --no-route-fix > runs/logs/grid-$run-prepair.log 2>&1" >>"$jobs"
done; done
pool "$jobs"

# 2. the unverified baseline, matched to each verified repair of the placed libraries
: >"$jobs"
for t in "" "haiku-"; do for s in 0 1 2; do
  run="abcd-${t}place-real-n200-s$s"
  echo "$py -m sslcs.trace_repair --run $run --mode unverified > runs/logs/grid-$run-urepair.log 2>&1" >>"$jobs"
done; done
pool "$jobs"
$py -m sslcs.procedures --runs 'abcd-*-n200-s[012]' >runs/logs/grid-procedures.log 2>&1

# 3. incomplete guidelines (half the documented procedures removed), Sonnet
common="--dataset abcd --n 200 --gap-rounds 0 --discovery --catalog --policy --guidelines-holdout 0.5"
: >"$jobs"
for s in 0 1 2; do
  echo "$py -m sslcs.induce $common --seed $s --imagine 200 --name abcd-guidelines-h50-n200-s$s > runs/logs/grid-guidelines-h50-s$s.log 2>&1" >>"$jobs"
  echo "$py -m sslcs.induce $common --seed $s --name abcd-guided-h50-n200-s$s > runs/logs/grid-guided-h50-s$s.log 2>&1" >>"$jobs"
  echo "$py -m sslcs.induce $common --seed $s --skill-input dialogues --name abcd-dialogues-h50-n200-s$s > runs/logs/grid-dialogues-h50-s$s.log 2>&1" >>"$jobs"
done
# skip finished inductions
grep -v -F -f <(for d in runs/induction/abcd-*-h50-n200-s*/summary.md; do [[ -f $d ]] && basename "$(dirname "$d")"; done) "$jobs" >"$jobs.todo" || true
pool "$jobs.todo"

: >"$jobs"
for s in 0 1 2; do
  echo "$py -m sslcs.place --base abcd-guidelines-h50-n200-s$s > runs/logs/grid-place-h50-s$s.log 2>&1" >>"$jobs"
done
pool "$jobs"
: >"$jobs"
for s in 0 1 2; do for base in place-real-h50 guided-h50 guidelines-h50; do
  run="abcd-$base-n200-s$s"
  echo "$py -m sslcs.trace_repair --run $run > runs/logs/grid-$run-repair.log 2>&1" >>"$jobs"
done; done
pool "$jobs"
$py -m sslcs.procedures --runs 'abcd-*-h50-*' >runs/logs/grid-procedures-h50.log 2>&1
# the full-guidelines libraries, scored on the same removed procedures (paired comparison)
$py -m sslcs.procedures --runs 'abcd-*-n200-s[012]' --holdout 0.5 --force \
  >runs/logs/grid-procedures-full-on-h50.log 2>&1

rm -f "$jobs" "$jobs.todo"
grep -h "FAILED" runs/logs/grid-*.log || true
echo "repair grid: done"
