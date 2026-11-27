#!/usr/bin/env bash
# Compare an induction run with the Orchestration-Free baseline.
# Results: runs/baselines/orchestration_free/<name>/ (comparison.json, flowchart.mmd, summary.md).
#
#   scripts/compare_of.sh --ours runs/induction/prelim-seed0 --oracle local
#   scripts/compare_of.sh --ours runs/induction/prelim-seed0 --oracle teacher
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m sslcs.compare_of "$@"
