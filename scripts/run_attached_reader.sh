#!/usr/bin/env bash
# One-path reader (gpt-oss-20b, local) on skills with attached logged paths, mining and retrieval:
# first 500 test conversations, seeds 0-5; then the report. Resumable: finished seeds are skipped and
# reader answers are cached. Any Ollama server works; a second one with parallel slots is faster:
#
#   OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 ollama serve &
#   SSLCS_EXECUTOR_BASE_URL=http://localhost:11435/v1 caffeinate -i scripts/run_attached_reader.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_EXECUTOR_REASONING_EFFORT=low
py=.venv/bin/python
for cell in 200 half none 1000; do
  $py paper/analysis/attached_reader.py --split test --limit 500 --cells "$cell" \
    --workers "${WORKERS:-4}" || echo "FAILED: $cell"
done
$py paper/analysis/attached_reader.py --report
