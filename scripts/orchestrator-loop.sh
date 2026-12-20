#!/usr/bin/env bash
# orchestrator-loop.sh — Infinite loop that invokes the issue-orchestrator
# every --interval via `opencode run`.
#
# Usage:
#   ./scripts/orchestrator-loop.sh --interval=1m --base_branch=main --integration_branch=feature/issue-42
#
# Flags (all optional, any order):
#   --interval=SPEC           Poll interval. Bare number = seconds; single
#                             suffix allowed: s, m, h, d (45s, 5m, 2h, 1d).
#                             Default: 5m
#   --base_branch=NAME        Base branch to diff against. Default: main
#   --integration_branch=NAME Integration branch for the orchestrator.
#                             Default: feature/issue-<n>
#   --model=SELECTOR           Model selector passed to `opencode run
#                             --model`, in provider/model or provider/model#variant
#                             form (e.g. anthropic/claude-sonnet-5-5,
#                             local/qwen-coder#low).
#                             Default: local/qwen-coder#low
#   --max_subagents=N         Maximum subagents the orchestrator may run at once;
#                             passed through in the prompt. Default: 3
#
# Streaming note (verified against opencode v2.4.5): `opencode run` does NOT
# token-stream. In both the default and json formats, the full assistant
# message arrives in a single flush when the message completes — the
# buffering is application-level (Bun runtime), so shell line-buffering
# wrappers like stdbuf cannot change it. During long runs, progress shows
# as status lines on stderr, not incremental stdout.

set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: orchestrator-loop.sh [flags]

  --interval=SPEC              Poll interval (default: 5m).
                               Bare number = seconds; suffixes: s, m, h, d.
  --base_branch=NAME           Base branch (default: main).
  --integration_branch=NAME    Integration branch (default: feature/issue-<n>).
  --model=SELECTOR             Model selector for `opencode run --model`,
                               provider/model or provider/model#variant
                               (default: local/qwen-coder#low).
  --max_subagents=N            Max subagents the orchestrator may run (default: 3).
  -h, --help                   Show this help.

Examples:
  ./scripts/orchestrator-loop.sh --interval=1m --base_branch=main --integration_branch=feature/issue-42 --max_subagents=2
  ./scripts/orchestrator-loop.sh --model=anthropic/claude-sonnet-5-5
  ./scripts/orchestrator-loop.sh
USAGE
}

# Convert an interval spec (45, 45s, 5m, 2h, 1d) to whole seconds.
# A bare number is seconds. Anything else is an error.
interval_to_seconds() {
    local spec num unit
    spec=$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')
    unit="s"
    num="$spec"
    case "$spec" in
        *s) unit=s; num="${spec%s}" ;;
        *m) unit=m; num="${spec%m}" ;;
        *h) unit=h; num="${spec%h}" ;;
        *d) unit=d; num="${spec%d}" ;;
    esac
    case "$num" in
        ''|*[!0-9]*)
            echo "Invalid --interval: '$1' (use e.g. 45s, 5m, 2h, 1d, or bare seconds)" >&2
            exit 1
            ;;
    esac
    case "$unit" in
        s) printf '%s' "$num" ;;
        m) printf '%s' "$((num * 60))" ;;
        h) printf '%s' "$((num * 3600))" ;;
        d) printf '%s' "$((num * 86400))" ;;
    esac
}

INTERVAL="5m"
BASE_BRANCH="main"
INTEGRATION_BRANCH="feature/issue-<n>"
MODEL="local/qwen-coder#low"
MAX_SUBAGENTS="3"

BRANCH_ARGS="--base_branch=${BASE_BRANCH}"

for arg in "$@"; do
    case "$arg" in
        --interval=*)           INTERVAL="${arg#--interval=}" ;;
        --base_branch=*)        BASE_BRANCH="${arg#--base_branch=}" ;;
        --integration_branch=*) INTEGRATION_BRANCH="${arg#--integration_branch=}" ;;
        --model=*)              MODEL="${arg#--model=}" ;;
        --max_subagents=*)      MAX_SUBAGENTS="${arg#--max_subagents=}" ;;
        -h|--help)              usage; exit 0 ;;
        *)                      echo "Unknown argument: $arg" >&2; usage >&2; exit 1 ;;
    esac
done

if [ -z "$BASE_BRANCH" ]; then
    BRANCH_ARGS=""
fi
if [ -z "$INTEGRATION_BRANCH" ]; then
    echo "--integration_branch must not be empty" >&2
    exit 1
fi
if [ -z "$MODEL" ]; then
    echo "--model must not be empty" >&2
    exit 1
fi
case "$MAX_SUBAGENTS" in
    ''|*[!0-9]*|0)
        echo "Invalid --max_subagents: '$MAX_SUBAGENTS' (use a positive integer)" >&2
        exit 1
        ;;
esac

INTERVAL_SECONDS=$(interval_to_seconds "$INTERVAL")

cd "$(dirname "$0")/.."

echo "Orchestrator loop: interval=${INTERVAL} (${INTERVAL_SECONDS}s), ${BRANCH_ARGS}, integration_branch=${INTEGRATION_BRANCH}, max_subagents=${MAX_SUBAGENTS}, model=${MODEL}"

while true; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Running issue-orchestrator (base=$BASE_BRANCH, branch=$INTEGRATION_BRANCH, model=$MODEL) ==="
    opencode run --model "${MODEL}" "@full-orchestrator $BRANCH_ARGS --integration_branch=$INTEGRATION_BRANCH --max_subagents=$MAX_SUBAGENTS"
    echo ""
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Done. Sleeping ${INTERVAL_SECONDS}s ==="
    sleep "$INTERVAL_SECONDS"
done
