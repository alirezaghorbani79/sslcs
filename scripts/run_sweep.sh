#!/usr/bin/env bash
# Coverage sweep: coverage as a function of the number of raw tickets read.
# Each run reads exactly N tickets (initial round only, no gap filling).
# Everything is cached: an interrupted sweep resumes cheaply when started again (Ctrl-C is safe).
#
#   scripts/run_sweep.sh                    # N in 25 50 100 200 400, seeds 0 1 2 -> sweep-n<N>-s<S>
#   DISCOVERY=1 scripts/run_sweep.sh        # the same with --discovery -> sweep4b-n<N>-s<S>
#   SIZES="25 50" SEEDS="0" scripts/run_sweep.sh
#   ATTEMPTS=3 (default): a failed run is retried; SSLCS_TEACHER_TIMEOUT_S raises the per-call limit
#   DATASET=banking77 DISCOVERY=1 scripts/run_sweep.sh   # BANKING77 -> b77d-n<N>-s<S>
#   REFINE=1 scripts/run_sweep.sh           # discovery + refinement -> sweep4e / b77r
#                                           (N in 100 200 400 by default; b77-* without discovery)
# Runs: runs/induction/<prefix>-n<N>-s<S>/    Logs: runs/logs/<prefix>-n<N>-s<S>.log
set -uo pipefail
cd "$(dirname "$0")/.."
# keep macOS awake for the whole sweep (a sleeping machine drops the teacher's connection)
if [[ "$(uname)" == Darwin && -z "${SSLCS_CAFFEINATED:-}" ]] && command -v caffeinate >/dev/null; then
  export SSLCS_CAFFEINATED=1
  exec caffeinate -i "$0" "$@"
fi
attempts="${ATTEMPTS:-3}"
failed=0
mkdir -p runs/logs
dataset="${DATASET:-bitext}"
seeds=(${SEEDS:-0 1 2})
# the prefix is tied to the dataset and the method, so families can never mix
case "$dataset" in
  bitext)    sizes=(${SIZES:-25 50 100 200 400}); base=sweep ;;
  banking77) sizes=(${SIZES:-100 200 400}); base=b77 ;;
  *) echo "unknown DATASET '$dataset' (bitext or banking77)"; exit 2 ;;
esac
if [[ "${REFINE:-0}" == 1 ]]; then
  # refinement always runs together with discovery
  if [[ "$base" == sweep ]]; then prefix=sweep4e; else prefix="${base}r"; fi
  flags=(--discovery --refine)
elif [[ "${DISCOVERY:-0}" == 1 ]]; then
  if [[ "$base" == sweep ]]; then prefix=sweep4b; else prefix="${base}d"; fi
  flags=(--discovery)
else
  prefix="$base"
  flags=()
fi
flags+=(--dataset "$dataset")
for n in "${sizes[@]}"; do
  for s in "${seeds[@]}"; do
    name="$prefix-n$n-s$s"
    if [[ -f "runs/induction/$name/summary.md" ]]; then
      echo "[$(date +%H:%M)] $name: already done"
      continue
    fi
    # a failed attempt (network drop, sleep, timeout) is retried; teacher answers that already
    # arrived are cached, so a retry only repeats the calls that failed
    for attempt in $(seq 1 "$attempts"); do
      echo "[$(date +%H:%M)] $name: start, attempt $attempt of $attempts (log: runs/logs/$name.log)"
      ./scripts/induce.sh --n "$n" --seed "$s" --gap-rounds 0 ${flags[@]+"${flags[@]}"} \
        --name "$name" > "runs/logs/$name.log" 2>&1
      code=$?  # read first: $(date) below would overwrite $?
      if [[ $code -eq 0 && -f "runs/induction/$name/summary.md" ]]; then
        echo "[$(date +%H:%M)] $name: done"
        break
      fi
      echo "[$(date +%H:%M)] $name: FAILED (exit $code): $(grep -E '(Error|Exception)(: | )' "runs/logs/$name.log" | tail -1)"
      failed=$((failed + (attempt == attempts)))
    done
  done
done
if [[ $failed -gt 0 ]]; then
  echo "[$(date +%H:%M)] $failed run(s) still failed: run the same command again to retry them"
  exit 1
fi
echo "[$(date +%H:%M)] all $prefix-n*-s* runs done"
