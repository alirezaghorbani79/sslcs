#!/usr/bin/env bash
# ABCD's official split (train / dev / test), for comparison with published results: the best
# pipeline (messages + guidelines, Sonnet), repaired from every official train conversation, then
# the extra-step pass. Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_official.sh            # PARALLEL=3 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-40}"
PARALLEL="${PARALLEL:-3}"
TRACES="${TRACES:-8034}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

common="--dataset abcd-official --n 200 --gap-rounds 0 --discovery --catalog --policy"
jobs=$(mktemp)
for s in 0 1 2; do
  r=abcdo-guided-n200-s$s
  done_run $r || echo "$py -m sslcs.induce $common --seed $s --name $r > runs/logs/off-$r.log 2>&1 && $py -m sslcs.trace_repair --run $r --traces $TRACES > runs/logs/off-$r-repair.log 2>&1 && $py -m sslcs.trace_repair --run abcdo-guided-repair-n200-s$s --mode extra --traces $TRACES > runs/logs/off-$r-xrepair.log 2>&1" >>"$jobs"
  done_run $r && echo "$py -m sslcs.trace_repair --run $r --traces $TRACES > runs/logs/off-$r-repair.log 2>&1; $py -m sslcs.trace_repair --run abcdo-guided-repair-n200-s$s --mode extra --traces $TRACES > runs/logs/off-$r-xrepair.log 2>&1" >>"$jobs"
done
pool "$jobs"
rm -f "$jobs"
$py -m sslcs.procedures --runs 'abcdo-*' >runs/logs/off-procedures.log 2>&1
echo "official split: done"
