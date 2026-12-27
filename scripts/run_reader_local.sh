#!/usr/bin/env bash
# Reader check of repair with a reader outside the Claude family: gpt-oss-20b (open weights, served by
# a local Ollama) reads each whole dev conversation and commits to one path of the library
# (sslcs.workflow --mode skills), before and after repair, on the first 500 dev conversations of
# seeds 0-5. With CONDITIONS=1 each path is shown with every set of its branch conditions; those
# prompts (66,000-358,000 characters per library) exceed the 32k context for most libraries, so this
# mode was not used in the paper. Resumable: finished runs are skipped and reader answers are cached.
#
#   caffeinate -i scripts/run_reader_local.sh                 # WORKERS=3 by default
#   CONDITIONS=1 caffeinate -i scripts/run_reader_local.sh
set -uo pipefail
cd "$(dirname "$0")/.."
WORKERS="${WORKERS:-3}"
CONDITIONS="${CONDITIONS:-0}"
if [[ "$CONDITIONS" == 1 ]]; then
  MODEL=gpt-oss-20b-32k CTX=32768 FLAG=--conditions KIND=skills-cond-500
else
  MODEL=gpt-oss-20b-16k CTX=16384 FLAG= KIND=skills-500
fi
py=.venv/bin/python
mkdir -p runs/logs

# the same weights as gpt-oss-20b:latest, with a context long enough for the reader's prompt
if ! ollama list | grep -q "^$MODEL"; then
  modelfile=$(mktemp)
  printf 'FROM gpt-oss-20b:latest\nPARAMETER num_ctx %s\n' "$CTX" >"$modelfile"
  ollama create "$MODEL" -f "$modelfile"
  rm -f "$modelfile"
fi

export SSLCS_EXECUTOR_REASONING_EFFORT=low
for s in 0 1 2 3 4 5; do for r in abcd-guided-n200-s$s abcd-guided-repair-n200-s$s; do
  [[ -f runs/workflow/$r-$KIND-$MODEL/result.json ]] && continue
  # shellcheck disable=SC2086  # FLAG is empty or one word
  $py -m sslcs.workflow --run "$r" --mode skills $FLAG --limit 500 --workers "$WORKERS" \
    --reader "local:$MODEL" >"runs/logs/reader-local-$KIND-$r.log" 2>&1 || echo "FAILED: $r"
done; done
echo "local reader ($KIND): done"
