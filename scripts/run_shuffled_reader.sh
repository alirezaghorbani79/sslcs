#!/usr/bin/env bash
# Control for run_attached_reader.sh: the same reader with every method's paths in random order under
# one heading, for half-logged types and 200 conversations. Resumable, as there.
set -uo pipefail
cd "$(dirname "$0")/.."
export SSLCS_EXECUTOR_REASONING_EFFORT=low
py=.venv/bin/python
for cell in half 200; do
  $py paper/analysis/attached_reader.py --shuffled --split test --limit 500 --cells "$cell" \
    --workers "${WORKERS:-4}" || echo "FAILED: $cell"
done
$py paper/analysis/attached_reader.py --shuffled --report
