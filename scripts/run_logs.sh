#!/usr/bin/env bash
# Path integration on full logs (seeds 1-2; seed 0 is not run here), and the whole repair
# pipeline with the logs of a seeded half of the request types withheld (seeds 0-2).
# Resumable: teacher answers are cached.
#
#   caffeinate -i scripts/run_logs.sh            # PARALLEL=3 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-40}"
PARALLEL="${PARALLEL:-3}"
py=.venv/bin/python
pool() {
  tr '\n' '\0' <"$1" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
}
jobs=$(mktemp)
for s in 0 1 2; do
  u="--unlogged 0.5"
  echo "$py -m sslcs.trace_repair --run abcd-guided-n200-s$s $u > runs/logs/logs-u50-s$s-repair.log 2>&1 && $py -m sslcs.trace_repair --run abcd-guided-u50-repair-n200-s$s --mode extra $u > runs/logs/logs-u50-s$s-xrepair.log 2>&1 && $py -m sslcs.trace_repair --run abcd-guided-u50-repair-xrepair-n200-s$s --mode paths $u > runs/logs/logs-u50-s$s-paths.log 2>&1" >>"$jobs"
done
for s in 1 2; do
  echo "$py -m sslcs.trace_repair --run abcd-guided-repair-xrepair-n200-s$s --mode paths > runs/logs/logs-paths-s$s.log 2>&1" >>"$jobs"
done
pool "$jobs"
rm -f "$jobs"
$py -m sslcs.procedures --runs 'abcd-guided-*mrepair-n200-s[012]' >runs/logs/logs-procedures-paths.log 2>&1
$py -m sslcs.procedures --runs 'abcd-guided-u50-*-n200-s[012]' --holdout 0.5 >runs/logs/logs-procedures-u50.log 2>&1
echo "path integration and unlogged types: done"
