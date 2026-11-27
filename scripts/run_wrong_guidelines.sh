#!/usr/bin/env bash
# Wrong guidelines: half of the documented procedures (the holdout's seeded draw) get a wrong
# button and an obsolete step; messages + guidelines libraries (Sonnet) are induced from them,
# repaired from recorded conversations, then given the extra-step pass. Resumable.
#
#   caffeinate -i scripts/run_wrong_guidelines.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-40}"
PARALLEL="${PARALLEL:-3}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

common="--dataset abcd --n 200 --gap-rounds 0 --discovery --catalog --policy --guidelines-corrupt 0.5"
jobs=$(mktemp)
for s in 0 1 2; do
  r=abcd-guided-c50-n200-s$s
  cmd="$py -m sslcs.trace_repair --run $r > runs/logs/wrong-$r-repair.log 2>&1"
  if done_run $r; then echo "$cmd" >>"$jobs"
  else echo "$py -m sslcs.induce $common --seed $s --name $r > runs/logs/wrong-$r.log 2>&1 && $cmd" >>"$jobs"; fi
done
pool "$jobs"
rm -f "$jobs"
$py -m sslcs.procedures --runs 'abcd-guided-c50*-n200-s[012]' >runs/logs/wrong-procedures-c50.log 2>&1
# the full-guidelines libraries on the same corrupted procedures (paired comparison)
$py -m sslcs.procedures --runs 'abcd-guided*-n200-s[012]' --holdout 0.5 >runs/logs/wrong-procedures-full-on-c50.log 2>&1
echo "corrupted guidelines: done"

# extra-step pass: removes the obsolete steps the repaired libraries still force
for s in 0 1 2; do
  $py -m sslcs.trace_repair --run abcd-guided-c50-repair-n200-s$s --mode extra \
    > runs/logs/wrong-abcd-guided-c50-n200-s$s-xrepair.log 2>&1 || echo "FAILED xrepair s$s"
done
$py -m sslcs.procedures --runs 'abcd-guided-c50-repair-xrepair-n200-s[012]' >runs/logs/wrong-procedures-c50x.log 2>&1
echo "corrupted guidelines, extra-step pass: done"
