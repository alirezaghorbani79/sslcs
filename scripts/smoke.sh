#!/usr/bin/env bash
# Check every model backend (local executor models, embedder, Claude Code teacher) end to end.
# Prints a PASS/FAIL table and saves the full report to runs/smoke/latest.json.
#
#   scripts/smoke.sh                          # everything (run from your own terminal: teacher
#                                             # checks need a Claude Code login or token)
#   scripts/smoke.sh --only teacher
#   scripts/smoke.sh --only executor --executor-model qwen3:8b
set -euo pipefail
cd "$(dirname "$0")/.."
exec .venv/bin/python -m sslcs.smoke "$@"
