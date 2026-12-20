#!/usr/bin/env bash
# claude_orchestrate.sh — Infinite loop that invokes the issue-orchestrator
# every --interval via Claude Code, as a BACKGROUND session with Remote Control
# on. Each run shows up under claude.ai/code and in the Claude mobile app, and
# this script never blocks on a terminal UI.
#
# Each iteration: `claude --bg --remote-control`, wait until the run is done,
# stop the background process (the conversation stays visible in the app and
# via `claude --resume`), sleep for --interval, repeat.
#
# Usage:
#   ./scripts/claude_orchestrate.sh --interval=1m --base_branch=main --integration_branch=feature/issue-42
#
# Flags (all optional, any order):
#   --interval=SPEC           Sleep between runs. Bare number = seconds; single
#                             suffix allowed: s, m, h, d (45s, 5m, 2h, 1d).
#                             Default: 5m
#   --base_branch=NAME        Base branch to diff against. Default: main
#   --integration_branch=NAME Integration branch for the orchestrator.
#                             Default: feature/issue-<n>
#   --model=NAME              Model passed to `claude --model` (alias such as
#                             sonnet, or a full id such as claude-sonnet-5-5).
#                             Default: sonnet
#   --max_subagents=N         Maximum subagents the orchestrator may run at once;
#                             passed through in the prompt. Default: 3
#
# Environment overrides:
#   PERMISSION_MODE   claude --permission-mode value (default: auto)
#   POLL              seconds between status checks (default: 10)
#   MAX_RUN           give up on a single run after this many seconds (default: 5400)
#
# Stop the loop with Ctrl+C. The project must already be trusted: run `claude`
# in it once first.

set -u

usage() {
    cat <<'USAGE'
Usage: claude_orchestrate.sh [flags]

  --interval=SPEC              Sleep between runs (default: 5m).
                               Bare number = seconds; suffixes: s, m, h, d.
  --base_branch=NAME           Base branch (default: main).
  --integration_branch=NAME    Integration branch (default: feature/issue-<n>).
  --model=NAME                 Model for `claude --model` (default: sonnet).
  --max_subagents=N            Max subagents the orchestrator may run (default: 3).
  -h, --help                   Show this help.

Env: PERMISSION_MODE (auto), POLL (10), MAX_RUN (5400)

Examples:
  ./scripts/claude_orchestrate.sh --interval=1m --base_branch=main --integration_branch=feature/issue-42 --max_subagents=2
  ./scripts/claude_orchestrate.sh --model=claude-sonnet-5-5
  ./scripts/claude_orchestrate.sh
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
MODEL="sonnet"
MAX_SUBAGENTS="4"
PERMISSION_MODE="${PERMISSION_MODE:-auto}"
POLL="${POLL:-10}"
MAX_RUN="${MAX_RUN:-5400}"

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

BRANCH_ARGS="--base_branch=${BASE_BRANCH}"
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

command -v claude >/dev/null || { echo "claude CLI is required" >&2; exit 1; }
command -v jq >/dev/null || { echo "jq is required" >&2; exit 1; }

INTERVAL_SECONDS=$(interval_to_seconds "$INTERVAL") || exit 1

cd "$(dirname "$0")/.."

PROMPT="Use the full-orchestrator agent: @full-orchestrator $BRANCH_ARGS --integration_branch=$INTEGRATION_BRANCH --max_subagents=$MAX_SUBAGENTS, use local-llm mcp tool `opencode_run` to spin up sub_agents"

echo "Claude orchestrate loop: interval=${INTERVAL} (${INTERVAL_SECONDS}s), ${BRANCH_ARGS}, integration_branch=${INTEGRATION_BRANCH}, max_subagents=${MAX_SUBAGENTS}, model=${MODEL}, permission_mode=${PERMISSION_MODE}"

# caffeinate keeps the Mac awake while the loop runs (macOS only)
if command -v caffeinate >/dev/null; then
    caffeinate -i -w $$ &
fi

ID=""
trap '[ -n "$ID" ] && claude stop "$ID" >/dev/null 2>&1; exit 130' INT TERM

i=0
while true; do
    i=$((i + 1))
    NAME="orchestrator-run-$i-$(date +%H%M)"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Starting $NAME (base=$BASE_BRANCH, branch=$INTEGRATION_BRANCH, model=$MODEL) ==="

    OUT=$(claude --bg --remote-control "$NAME" \
          --model "$MODEL" \
          --permission-mode "$PERMISSION_MODE" "$PROMPT" 2>&1)
    ID=$(printf '%s\n' "$OUT" | sed -n 's/^backgrounded · \([0-9a-f]*\).*/\1/p' | head -1)

    if [ -z "$ID" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] failed to start: $OUT" >&2
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] $NAME running in background (id $ID); visible in the mobile app"
        waited=0
        STATE=""
        while [ "$waited" -lt "$MAX_RUN" ]; do
            sleep "$POLL"
            waited=$((waited + POLL))
            STATE=$(claude agents --json --all 2>/dev/null |
                    jq -r --arg id "$ID" '.[] | select(.id==$id) | .state // .status' | head -1)
            # done = finished its turn; blocked = idle awaiting input (nobody
            # answers in this loop, so it will never progress); stopped/empty =
            # session gone. All end the run so the next cycle can start.
            case "$STATE" in done|blocked|stopped|"") break ;; esac
        done
        claude stop "$ID" >/dev/null 2>&1
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] $NAME finished (state: ${STATE:-gone}); stopped"
        ID=""
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Done. Sleeping ${INTERVAL_SECONDS}s ==="
    sleep "$INTERVAL_SECONDS"
done
