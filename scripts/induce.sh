#!/usr/bin/env bash
# Induce a skill library from raw Bitext tickets and measure its coverage.
# Results: runs/induction/<name>/ (skills, tool catalog, per-round report, coverage, summary.md).
#
#   scripts/induce.sh --n 100 --seed 0 --gap-rounds 1 --name prelim
#   scripts/induce.sh --help
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m sslcs.induce "$@"
