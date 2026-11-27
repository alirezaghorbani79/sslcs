#!/usr/bin/env bash
# ABCD seeds 3-5 (source comparison), and repair from fewer recorded conversations (100 and
# 300). Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_seeds_and_sizes.sh            # PARALLEL=4 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-40}"
PARALLEL="${PARALLEL:-4}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time (no xargs -I: macOS caps it)
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

common="--dataset abcd --n 200 --gap-rounds 0 --discovery --catalog --policy"
jobs=$(mktemp)
for s in 3 4 5; do
  r=abcd-guided-n200-s$s
  done_run $r || echo "$py -m sslcs.induce $common --seed $s --name $r > runs/logs/seeds-sizes-$r.log 2>&1" >>"$jobs"
  r=abcd-guidelines-n200-s$s
  done_run $r || echo "$py -m sslcs.induce $common --seed $s --imagine 200 --name $r > runs/logs/seeds-sizes-$r.log 2>&1" >>"$jobs"
done
for k in 100 300; do for s in 0 1 2; do
  r=abcd-guided-repair$k-n200-s$s
  echo "$py -m sslcs.trace_repair --run abcd-guided-n200-s$s --traces $k --name $r > runs/logs/seeds-sizes-$r.log 2>&1" >>"$jobs"
done; done
pool "$jobs"
rm -f "$jobs"
$py -m sslcs.procedures --runs 'abcd-guide*-n200-s[345]' >runs/logs/seeds-sizes-procedures-seeds.log 2>&1
$py -m sslcs.procedures --runs 'abcd-guided-repair[13]00-n200-s[012]' >runs/logs/seeds-sizes-procedures-traces.log 2>&1
echo "extra seeds and fewer conversations: done"
