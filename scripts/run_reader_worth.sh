#!/usr/bin/env bash
# The one-path reader on guidelines alone, small logs and ranked retrieval (local gpt-oss-20b, free).
# Resumable: every finished method is saved. Needs an Ollama server with OLLAMA_NUM_PARALLEL=4.
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_EXECUTOR_REASONING_EFFORT=low
py=.venv/bin/python
for part in guidelines small vote small-guidelines hundred; do
  $py paper/analysis/reader_worth.py --parts "$part" --workers "${WORKERS:-4}" \
    || echo "FAILED: $part"
done
