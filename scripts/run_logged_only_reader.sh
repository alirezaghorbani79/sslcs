#!/usr/bin/env bash
# Control for run_attached_reader.sh: the same reader shown only the logged paths attached to the
# skills, without the written ones. Resumable, as there; read by paper/analysis/reader_checks.py.
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_EXECUTOR_REASONING_EFFORT=low
py=.venv/bin/python
for cell in half 200 1000; do
  $py paper/analysis/attached_reader.py --logged-only --split test --limit 500 --cells "$cell" \
    --workers "${WORKERS:-4}" || echo "FAILED: $cell"
done
