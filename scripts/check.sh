#!/usr/bin/env bash
# Run every quality gate: lint, formatting, strict type checking, tests with coverage.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/pyright
.venv/bin/pytest --cov=sslcs --cov-report=term-missing --cov-fail-under=95
