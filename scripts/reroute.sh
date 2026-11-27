#!/usr/bin/env bash
# Re-evaluate finished induction runs with a routing setup. No teacher calls.
# Safe to stop at any time (Ctrl-C) and start again: finished runs are skipped, and every
# re-ranking decision is saved as it is made, so a stopped run continues where it left off.
#
#   scripts/reroute.sh status                    # which sweep runs are done / partial / not started
#   scripts/reroute.sh next                      # evaluate only the next unfinished sweep run
#   scripts/reroute.sh run sweep-n200-s0         # evaluate one run (or a glob, e.g. 'sweep-n200-*')
#   scripts/reroute.sh all                       # every unfinished sweep run, one after another
#   scripts/reroute.sh analyse                   # sweep criteria, once all runs are done
#
# The setup defaults to v2; choose another with SETUP=v2-embed scripts/reroute.sh ...
# The run family defaults to the plain sweep; PREFIX=sweep4b for the --discovery runs, e.g.
#   PREFIX=sweep4b scripts/reroute.sh next
# Needs the local model server (Ollama) running for setups with re-ranking.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1  # the embedder is already downloaded; never reach the network
setup="${SETUP:-v2}"
prefix="${PREFIX:-sweep}"
[[ "$prefix" =~ ^[a-z0-9]+$ ]] || { echo "invalid PREFIX '$prefix'"; exit 2; }
py=.venv/bin/python
reroute() { "$py" -m sslcs.reroute --setup "$setup" "$@" 2>&1 | grep -vE "Warning|warn\(|Loading weights|it/s\]" || true; }

if ! ls -d "runs/induction/$prefix-n"* >/dev/null 2>&1; then
  echo "no $prefix-n*-s* runs yet: induce them first (e.g. DISCOVERY=1 scripts/run_sweep.sh)"
  exit 1
fi

case "${1:-status}" in
  status)
    reroute --runs "$prefix-n*" --status ;;
  next)
    next=$("$py" -m sslcs.reroute --setup "$setup" --runs "$prefix-n*" --status 2>/dev/null \
      | grep -E "^$prefix-n.*: (partial|not started)" | head -1 | cut -d: -f1 || true)
    if [[ -z "$next" ]]; then echo "all $prefix runs are done for $setup"; exit 0; fi
    echo "[$(date +%H:%M)] next: $next"
    reroute --runs "$next" ;;
  run)
    [[ $# -ge 2 ]] || { echo "usage: $0 run <run name or glob>"; exit 2; }
    reroute --runs "$2" ;;
  all)
    reroute --runs "$prefix-n*" ;;
  analyse)
    "$py" -m sslcs.sweep_analysis --setup "$setup" --prefix "$prefix" 2>&1 \
      | grep -vE "Warning|warn\(|Loading weights|it/s\]" || true ;;
  *)
    sed -n '2,15p' "$0"; exit 2 ;;
esac
