#!/usr/bin/env bash
# Induction and the three Orchestration-Free comparisons for several seeds. Inductions
# (teacher-bound) and comparisons (mostly local-model-bound) run as two parallel chains; a seed's
# comparisons start once its induction has finished. Everything is cached, so an interrupted run
# resumes cheaply.
#
#   scripts/run_seeds.sh 1 2            # logs: runs/logs/seed<S>-*.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/logs
seeds=("$@")
[[ ${#seeds[@]} -gt 0 ]] || { echo "usage: scripts/run_seeds.sh SEED..." >&2; exit 2; }

induce_chain() {
  for s in "${seeds[@]}"; do
    echo "[$(date +%H:%M)] induction seed $s: start"
    ./scripts/induce.sh --n 100 --seed "$s" --gap-rounds 1 --gap-sample 80 \
      --name "prelim-seed$s" > "runs/logs/seed$s-induce.log" 2>&1
    code=$?  # read first: $(date) would overwrite $?
    echo "[$(date +%H:%M)] induction seed $s: exit $code"
  done
}

compare_chain() {
  for s in "${seeds[@]}"; do
    until [[ -f "runs/induction/prelim-seed$s/summary.md" ]]; do sleep 20; done
    ours="runs/induction/prelim-seed$s"
    for variant in "local wdic local" "teacher wdic teacher-wdic" "teacher same-tickets teacher-same"; do
      read -r oracle selection tag <<< "$variant"
      echo "[$(date +%H:%M)] compare seed $s ($tag): start"
      ./scripts/compare_of.sh --ours "$ours" --oracle "$oracle" --selection "$selection" \
        --seed "$s" --umr-sample 300 --name "prelim-seed$s-of-$tag" \
        > "runs/logs/seed$s-of-$tag.log" 2>&1
      code=$?  # read first: $(date) would overwrite $?
      echo "[$(date +%H:%M)] compare seed $s ($tag): exit $code"
    done
  done
}

induce_chain &
compare_chain &
wait
echo "[$(date +%H:%M)] all seeds done"
