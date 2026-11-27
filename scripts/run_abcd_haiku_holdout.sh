#!/usr/bin/env bash
# Incomplete guidelines with the second teacher (Claude Haiku 4.5): the same protocol as
# step 3 of scripts/run_abcd.sh. Resumable: finished runs are skipped, teacher answers cached.
#
#   caffeinate -i scripts/run_abcd_haiku_holdout.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-25}"
export SSLCS_TEACHER_MODEL=claude-haiku-4-5-20251001
PARALLEL="${PARALLEL:-4}"
py=.venv/bin/python
mkdir -p runs/logs

pool() {  # run each line of a file as a command, PARALLEL at a time
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
done_run() { [[ -f "runs/induction/$1/summary.md" ]]; }

common="--dataset abcd --n 200 --gap-rounds 0 --discovery --catalog --policy --guidelines-holdout 0.5"
jobs=$(mktemp)
for s in 0 1 2; do
  r=abcd-haiku-guidelines-h50-n200-s$s
  done_run $r || echo "$py -m sslcs.induce $common --seed $s --imagine 200 --name $r > runs/logs/haiku-holdout-$r.log 2>&1" >>"$jobs"
  r=abcd-haiku-guided-h50-n200-s$s
  done_run $r || echo "$py -m sslcs.induce $common --seed $s --name $r > runs/logs/haiku-holdout-$r.log 2>&1" >>"$jobs"
  r=abcd-haiku-dialogues-h50-n200-s$s
  done_run $r || echo "$py -m sslcs.induce $common --seed $s --skill-input dialogues --name $r > runs/logs/haiku-holdout-$r.log 2>&1" >>"$jobs"
done
pool "$jobs"

: >"$jobs"
for s in 0 1 2; do
  echo "$py -m sslcs.place --base abcd-haiku-guidelines-h50-n200-s$s > runs/logs/haiku-holdout-place-haiku-h50-s$s.log 2>&1" >>"$jobs"
done
pool "$jobs"

: >"$jobs"
for s in 0 1 2; do for base in place-real-h50 guided-h50 guidelines-h50; do
  run="abcd-haiku-$base-n200-s$s"
  echo "$py -m sslcs.trace_repair --run $run > runs/logs/haiku-holdout-$run-repair.log 2>&1" >>"$jobs"
done; done
pool "$jobs"

$py -m sslcs.procedures --runs 'abcd-haiku-*-h50-*' >runs/logs/haiku-holdout-procedures-h50.log 2>&1
# the Haiku full-guidelines libraries on the same removed procedures (paired comparison)
$py -m sslcs.procedures --runs 'abcd-haiku-*-n200-s[012]' --holdout 0.5 \
  >runs/logs/haiku-holdout-procedures-full-on-h50.log 2>&1
rm -f "$jobs"
echo "haiku incomplete guidelines: done"
