#!/bin/bash
# The Claude Code runner of the autoresearch loop, the default (scripts/autoresearch.sh): one session
# of headless `claude -p` runs, the sibling of scripts/autoresearch-night.sh's pi runs. Both share
# autoresearch.md, scripts/autoresearch-bench.sh and .auto/log.jsonl in pi-autoresearch's format, and
# record into the same run store, so the runs page compares them.
#
# Run from anywhere; it works in person-blur/ on a new branch autoresearch/<stamp>, with a clean tree.
#
#   MAX_EXPERIMENTS   experiments logged in the session, at most (default 100)
#   MAX_BUDGET_USD    dollars the whole run may spend on Claude, across its claude processes (default
#                     20); each process gets what is left as its --max-budget-usd, and the run stops
#                     when it is spent
#   CLAUDE_MODEL      passed as --model when set; otherwise Claude Code's default for the account
#   CLAUDE_EFFORT     passed as --effort when set
#   STALLED_RUNS      claude processes in a row that log nothing before the run stops (default 5)
#   AUTORESEARCH_DEADLINE or ULTRA_NIGHT_DEADLINE  epoch seconds: no process or experiment starts after
#   CLAUDE_BIN        the claude command (default claude)
#
# Guardrails, each held outside the model:
# - claude runs with --settings tuning/claude-settings.json (its permission rules allow the file
#   tools and the experiment tool, nothing else), no user or local settings, --permission-mode
#   dontAsk, only the tools Read, Grep, Glob, Edit, Write and Bash, and no MCP servers. Its PreToolUse hook
#   (scripts/claude-guard.ts) refuses edits outside this process's target (tuning/targets.json,
#   PERSON_BLUR_TARGET, rotated per process as for pi) and any Bash but the experiment tool.
# - scripts/claude-experiment.ts refuses to measure a tree with a change outside the target, holds the
#   baseline, the 0.5% keep margin, the experiment cap and the deadline, and commits or reverts. The
#   quality floor is the bench's.
# - Nothing is pushed or merged: kept changes are commits on the run's branch, for a person to review.
set -euo pipefail
cd "$(dirname "$0")/.."

MAX_EXPERIMENTS=${MAX_EXPERIMENTS:-100}
MAX_BUDGET_USD=${MAX_BUDGET_USD:-20}
STALLED_RUNS=${STALLED_RUNS:-5}
CLAUDE_BIN=${CLAUDE_BIN:-claude}
DEADLINE=${AUTORESEARCH_DEADLINE:-${ULTRA_NIGHT_DEADLINE:-}}
export MAX_EXPERIMENTS

command -v "$CLAUDE_BIN" >/dev/null || { echo "$CLAUDE_BIN is not installed (npm install -g @anthropic-ai/claude-code)" >&2; exit 1; }
awk -v b="$MAX_BUDGET_USD" 'BEGIN { exit !(b > 0) }' || { echo "MAX_BUDGET_USD must be above 0, got $MAX_BUDGET_USD" >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no -- .)" ] \
  || { echo "tree is not clean: commit or discard first" >&2; exit 1; }

STAMP=$(date +%Y%m%d-%H%M)
git switch -c "autoresearch/$STAMP"

RUNS=${AUTORESEARCH_RUNS:-${XDG_DATA_HOME:-$HOME/.local/share}/person-blur/autoresearch-runs}
RUN_DIR="$RUNS/$STAMP"
mkdir -p "$RUN_DIR/claude"
record() {
  { node scripts/autoresearch-runs.mjs record "$RUN_DIR" "$@" && node scripts/autoresearch-runs.mjs page "$RUNS" >/dev/null; } \
    || echo "could not update the run store at $RUN_DIR" >&2
}
record --model "claude/${CLAUDE_MODEL:-default}" --started "$(date +%s)"

mkdir -p .auto
cp autoresearch.md .auto/prompt.md
# The same .auto/ the pi runner writes, so a pi run can resume this session and the other way round.
printf '#!/bin/bash\nexec "$(dirname "$0")/../scripts/autoresearch-bench.sh"\n' > .auto/measure.sh
chmod +x .auto/measure.sh
printf '{"maxIterations": %s, "experimentTimeGoalSeconds": 240}\n' "$MAX_EXPERIMENTS" > .auto/config.json

logged() {
  if [ -f .auto/log.jsonl ]; then jq -s 'map(select(.status != null)) | length' .auto/log.jsonl; else echo 0; fi
}
# Dollars spent so far: the result event of every claude process of this run.
spent() {
  cat "$RUN_DIR"/claude/*.jsonl 2>/dev/null | jq -Rn '[inputs | fromjson? | select(type == "object" and .type == "result") | .total_cost_usd // 0] | add // 0'
}
summary() {
  [ -f .auto/log.jsonl ] || { echo "no experiments logged"; return; }
  echo "experiments logged: $(logged); spent: \$$(spent)"
  jq -r 'select(.status != null) | .status' .auto/log.jsonl | sort | uniq -c
}
on_exit() {
  summary
  record --log .auto/log.jsonl --ended "$(date +%s)"
}
trap on_exit EXIT

model_args=()
[ -z "${CLAUDE_MODEL:-}" ] || model_args+=(--model "$CLAUDE_MODEL")
[ -z "${CLAUDE_EFFORT:-}" ] || model_args+=(--effort "$CLAUDE_EFFORT")

TARGETS=tuning/targets.json
runs_started=0
stalled=0
while :; do
  before=$(logged)
  [ "$before" -lt "$MAX_EXPERIMENTS" ] || break
  [ -z "$DEADLINE" ] || [ "$(date +%s)" -lt "$DEADLINE" ] || break
  left=$(awk -v b="$MAX_BUDGET_USD" -v s="$(spent)" 'BEGIN { printf "%.2f", b - s }')
  awk -v l="$left" 'BEGIN { exit !(l >= 0.5) }' || { echo "budget of \$$MAX_BUDGET_USD spent; stopping" >&2; break; }
  target=$(jq -r --argjson i "$runs_started" '.[$i % length].id' "$TARGETS")
  idea=$(jq -r --arg id "$target" '.[] | select(.id == $id) | .idea + " Files you may edit: " + (.files | join(", ")) + "."' "$TARGETS")
  runs_started=$((runs_started + 1))
  echo "claude run $runs_started on target $target (\$$left of the budget left)"
  PERSON_BLUR_TARGET=$target "$CLAUDE_BIN" -p \
    --output-format stream-json --verbose \
    --settings tuning/claude-settings.json --setting-sources project \
    --permission-mode dontAsk --strict-mcp-config \
    --tools Read,Grep,Glob,Edit,Write,Bash \
    --max-budget-usd "$left" \
    ${model_args[@]+"${model_args[@]}"} \
    "Run person-blur's autoresearch loop: read .claude/skills/person-blur-autoresearch/SKILL.md and .auto/prompt.md first, and follow them. Lower instructions_m_per_frame and keep the quality floor. This run's target: $target. $idea Run experiments with node scripts/claude-experiment.ts until the target has no idea left or the tool says the cap or deadline is reached, then end your turn." \
    </dev/null | node scripts/claude-progress.mjs "$RUN_DIR/claude/run-$(printf %03d "$runs_started").jsonl" \
    || echo "claude exited with status ${PIPESTATUS[0]} (progress filter: ${PIPESTATUS[1]})" >&2
  record --log .auto/log.jsonl
  if [ "$(logged)" -gt "$before" ]; then stalled=0; else stalled=$((stalled + 1)); fi
  [ "$stalled" -lt "$STALLED_RUNS" ] || { echo "$STALLED_RUNS claude runs in a row logged no experiment; stopping" >&2; exit 1; }
done
