#!/usr/bin/env bash
# The reader check with each path's branch conditions shown (sslcs.workflow --conditions): Claude
# Haiku 4.5 on the first 500 dev conversations of Sonnet's messages + guidelines libraries (seeds
# 0-5) before and after repair, the conversations gpt-oss-20b read without conditions.
# Resumable: finished runs are skipped and reader answers are cached.
#
#   scripts/run_reader_conditions.sh            # PARALLEL=4 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-30}"
PARALLEL="${PARALLEL:-4}"
py=.venv/bin/python
jobs=$(mktemp)
for s in 0 1 2 3 4 5; do for r in abcd-guided-n200-s$s abcd-guided-repair-n200-s$s; do
  [[ -f runs/workflow/$r-skills-cond-500/result.json ]] && continue
  echo "$py -m sslcs.workflow --run $r --mode skills --conditions --limit 500 --workers 5 --reader claude-haiku-4-5-20251001 > runs/logs/reader-cond-$r.log 2>&1" >>"$jobs"
done; done
tr '\n' '\0' <"$jobs" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
rm -f "$jobs"
echo "conditioned reader: done"
