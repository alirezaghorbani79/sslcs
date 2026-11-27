#!/usr/bin/env bash
# One teacher-model call through Claude Code in headless mode.
#
# Uses a Claude Code login or token (no API key). Reads the prompt on stdin, constrains the answer
# to a JSON schema, and prints Claude Code's JSON result envelope on stdout (the answer is in its
# "structured_output" field).
#
# Usage:
#   scripts/teacher.sh --schema-file SCHEMA.json [--system-file SYSTEM.txt] [--model MODEL] \
#                      [--effort low|medium|high] < prompt.txt
#
# Authentication: CLAUDE_CODE_OAUTH_TOKEN from the environment or from the project's .env file
# (create a token with `claude setup-token`).
# Without a token, Claude Code falls back to its stored login, which sandboxed processes may not
# be able to read.
set -euo pipefail

env_file="${SSLCS_ENV_FILE:-$(cd "$(dirname "$0")/.." && pwd)/.env}"

model="${SSLCS_TEACHER_MODEL:-claude-sonnet-5}"
schema_file=""
system_file=""
effort=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --schema-file) schema_file="$2"; shift 2 ;;
    --system-file) system_file="$2"; shift 2 ;;
    --effort) effort="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "teacher.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$schema_file" ]]; then
  echo "teacher.sh: --schema-file is required" >&2
  exit 2
fi

args=(
  -p
  --safe-mode                 # no CLAUDE.md, skills, hooks, plugins, MCP: the prompt is the only context
  --tools ""                  # pure generation, no tool use
  --strict-mcp-config
  --no-session-persistence
  --output-format json
  --model "$model"
  --json-schema "$(cat "$schema_file")"
)
if [[ -n "$system_file" ]]; then
  args+=(--system-prompt "$(cat "$system_file")")
fi
if [[ -n "$effort" ]]; then
  args+=(--effort "$effort")
fi

# Do not inherit the state of an enclosing Claude Code session, if any (but keep the token).
while IFS= read -r name; do
  [[ "$name" == CLAUDE_CODE_OAUTH_TOKEN ]] || unset "$name"
done < <(env | grep -oE '^(CLAUDECODE|CLAUDE_CODE_[A-Z_]+)' || true)

# Read only the token from .env (the file is never sourced as a whole).
if [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" && -f "$env_file" ]]; then
  token="$( { grep -E '^[[:space:]]*(export[[:space:]]+)?CLAUDE_CODE_OAUTH_TOKEN=' "$env_file" || true; } \
    | tail -n 1 | sed -E 's/^[^=]*=//; s/^["'"'"']//; s/["'"'"'][[:space:]]*$//; s/[[:space:]]+$//')"
  if [[ -n "$token" ]]; then
    export CLAUDE_CODE_OAUTH_TOKEN="$token"
  fi
fi

# Run from an empty directory so no project files can leak into the teacher's context.
workdir="$(mktemp -d)"
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"
claude "${args[@]}"
