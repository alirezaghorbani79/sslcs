#!/usr/bin/env bash
# Reader check of repair: a reader (Claude Haiku 4.5) reads each whole dev conversation and
# commits to one path of the library (sslcs.workflow --mode skills), scored by exact match before
# and after repair. Resumable: finished runs are skipped and reader answers are cached.
#
#   scripts/run_reader.sh            # PARALLEL=5 by default
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_TEACHER_MAX_COST_USD="${SSLCS_TEACHER_MAX_COST_USD:-25}"
PARALLEL="${PARALLEL:-5}"
py=.venv/bin/python
jobs=$(mktemp)
for s in 0 1 2 3 4 5; do for r in abcd-guided-n200-s$s abcd-guided-repair-n200-s$s; do
  [[ -f runs/workflow/$r-skills-1000/result.json ]] && continue
  echo "$py -m sslcs.workflow --run $r --mode skills --limit 1000 --workers 4 --reader claude-haiku-4-5-20251001 > runs/logs/reader-$r.log 2>&1" >>"$jobs"
done; done
tr '\n' '\0' <"$jobs" | xargs -0 -n 1 -P "$PARALLEL" bash -c 'bash -c "$0" || echo "FAILED: $0"'
rm -f "$jobs"
echo "reader: done"
