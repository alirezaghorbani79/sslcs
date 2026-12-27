#!/usr/bin/env bash
# Pack the saved runs and the teacher answer cache into sslcs-results.tar.gz. Unpacked in the
# repository root, the archive lets every reported number be recomputed without teacher calls.
# Logs, smoke-test records and lock files are left out, and absolute paths of this checkout are made
# relative. The datasets are not included (they are downloaded from their sources).
#
#   scripts/pack_results.sh [OUT.tar.gz]
set -euo pipefail
cd "$(dirname "$0")/.."
root="$(pwd)"
out="$(cd "$(dirname "${1:-sslcs-results.tar.gz}")" && pwd)/$(basename "${1:-sslcs-results.tar.gz}")"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/runs" "$stage/.cache"
# runs/wd (the Workflow Discovery attempt, with its fine-tuned adapters) is not part of the paper
rsync -a --exclude='logs/' --exclude='smoke/' --exclude='locks/' --exclude='/*.log' --exclude='/wd/' \
  runs/ "$stage/runs/"
rsync -a .cache/teacher "$stage/.cache/"
grep -rIl -- "$root/" "$stage" | while IFS= read -r f; do sed -i.bak "s#$root/##g" "$f" && rm "$f.bak"; done
COPYFILE_DISABLE=1 tar -czf "$out" -C "$stage" runs .cache
echo "wrote $out ($(du -h "$out" | cut -f1))"
