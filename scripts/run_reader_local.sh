#!/usr/bin/env bash
# Reader check of repair with a reader outside the Claude family: gpt-oss-20b (open weights, served by
# a local Ollama with a 16k context) reads each whole dev conversation and commits to one path of the
# library (sslcs.workflow --mode skills), before and after repair, on the first 500 dev conversations
# of seeds 0-5. Resumable: finished runs are skipped and reader answers are cached.
#
#   caffeinate -i scripts/run_reader_local.sh          # WORKERS=3 by default
set -uo pipefail
cd "$(dirname "$0")/.."
WORKERS="${WORKERS:-3}"
MODEL=gpt-oss-20b-16k
py=.venv/bin/python
mkdir -p runs/logs

# the same weights as gpt-oss-20b:latest, with a context long enough for the reader's prompt
if ! ollama list | grep -q "^$MODEL"; then
  modelfile=$(mktemp)
  printf 'FROM gpt-oss-20b:latest\nPARAMETER num_ctx 16384\n' >"$modelfile"
  ollama create "$MODEL" -f "$modelfile"
  rm -f "$modelfile"
fi

export SSLCS_EXECUTOR_REASONING_EFFORT=low
for s in 0 1 2 3 4 5; do for r in abcd-guided-n200-s$s abcd-guided-repair-n200-s$s; do
  [[ -f runs/workflow/$r-skills-500-$MODEL/result.json ]] && continue
  $py -m sslcs.workflow --run "$r" --mode skills --limit 500 --workers "$WORKERS" \
    --reader "local:$MODEL" >"runs/logs/reader-local-$r.log" 2>&1 || echo "FAILED: $r"
done; done
echo "local reader: done"
