#!/bin/bash
# Starts an autoresearch session with one of the two runners. Both work on the same session document
# (autoresearch.md), bench (scripts/autoresearch-bench.sh) and log (.auto/log.jsonl), with the same
# quality floor, keep margin and experiment cap; they differ in the agent that proposes the changes.
#
#   AUTORESEARCH_RUNNER=claude  Claude Code, headless (scripts/autoresearch-claude.sh). The default.
#   AUTORESEARCH_RUNNER=pi      pi with pi-autoresearch on ultra's local qwen3-coder:30b
#                               (scripts/autoresearch-night.sh).
#
# Every other variable passes through to the runner; see each script's header.
set -euo pipefail
here=$(dirname "$0")
case "${AUTORESEARCH_RUNNER:-claude}" in
  claude) exec "$here/autoresearch-claude.sh" "$@" ;;
  pi) exec "$here/autoresearch-night.sh" "$@" ;;
  *) echo "AUTORESEARCH_RUNNER must be claude or pi, got ${AUTORESEARCH_RUNNER}" >&2; exit 2 ;;
esac
