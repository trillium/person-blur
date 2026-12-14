#!/bin/bash
# The command of the ultra-night job: one pi-autoresearch session on ultra's local model.
# ultra-night runs it in person-blur/ with ULTRA_NIGHT_DEADLINE (epoch seconds) set; see
# tuning/ultra-night-job.json. Only ollama-local/qwen3-coder:30b is used: if the local server or
# the model is missing the run fails, it never falls back to another model.
#
# Experiments are logged to .auto/log.jsonl (pi-autoresearch 2.x), each as keep or discard.
# .pi/extensions/autoresearch-session/ holds them to autoresearch.md: one baseline per night,
# then each experiment measures a change under src/, kept only when 0.5% better than the best.
#
# pi loads the project's .pi/ (the pinned pi-autoresearch and the extensions in .pi/extensions/)
# only for a trusted project, and print mode cannot ask, so every run passes --approve. Print mode
# exits once /autoresearch returns, before its loop runs; /wait-until-settled holds it until the
# loop's agent run settles.
#
# ultra-night stops a run whose output has not grown for 30 minutes, and pi's text mode prints
# nothing until it exits. So pi runs with --mode json through scripts/pi-progress.mjs, which prints
# a line per tool start and end, per model turn end and per error, and "model writing" at most once
# a minute while the model streams. A hung model server prints nothing and still reads as a stall.
# In JSON mode pi exits 0 after a failed model turn too; the log's error lines say so.
#
# The model gets only the tools the loop needs (TOOLS below: no bash), and the extension holds edit
# and write to the files of one target per pi run (tuning/targets.json, rotated by run), makes
# experiment wait for a passing cargo_check, and the bench guards CPU and memory and reads twice
# before a keep.
#
# Every run is also kept in the run store (scripts/autoresearch-runs.mjs, AUTORESEARCH_RUNS), whose
# page compares the runs: its model and start at once, its log after every pi run, its end on exit,
# and pi's session files, which pi writes there. A failure to record only prints: it never stops
# the loop.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=ollama-local/qwen3-coder:30b
MAX_EXPERIMENTS=${MAX_EXPERIMENTS:-100}
BASE_URL=${OLLAMA_BASE_URL:-http://127.0.0.1:11434}

curl -fsS -m 5 "$BASE_URL/api/tags" | jq -e '.models[] | select(.name == "qwen3-coder:30b")' >/dev/null \
  || { echo "qwen3-coder:30b is not served at $BASE_URL; refusing to use another model" >&2; exit 1; }
pi --list-models 2>/dev/null | grep -q 'ollama-local.*qwen3-coder:30b' \
  || { echo "pi has no ollama-local/qwen3-coder:30b model" >&2; exit 1; }
[ -z "$(git status --porcelain --untracked-files=no -- .)" ] \
  || { echo "tree is not clean: commit or discard first" >&2; exit 1; }

scripts/fetch-assets.sh >/dev/null
STAMP=$(date +%Y%m%d-%H%M)
git switch -c "autoresearch/$STAMP"

RUNS=${AUTORESEARCH_RUNS:-${XDG_DATA_HOME:-$HOME/.local/share}/person-blur/autoresearch-runs}
RUN_DIR="$RUNS/$STAMP"
record() {
  { node scripts/autoresearch-runs.mjs record "$RUN_DIR" "$@" && node scripts/autoresearch-runs.mjs page "$RUNS" >/dev/null; } \
    || echo "could not update the run store at $RUN_DIR" >&2
}
record --model "$MODEL" --started "$(date +%s)"

mkdir -p .auto
cp autoresearch.md .auto/prompt.md
printf '#!/bin/bash\nexec "$(dirname "$0")/../scripts/autoresearch-bench.sh"\n' > .auto/measure.sh
chmod +x .auto/measure.sh
printf '{"maxIterations": %s, "experimentTimeGoalSeconds": 240}\n' "$MAX_EXPERIMENTS" > .auto/config.json

summary() {
  [ -f .auto/log.jsonl ] || { echo "no experiments logged"; return; }
  echo "experiments logged: $(jq -s 'map(select(.status != null)) | length' .auto/log.jsonl)"
  jq -r 'select(.status != null) | .status' .auto/log.jsonl | sort | uniq -c
}
on_exit() {
  summary
  record --log .auto/log.jsonl --ended "$(date +%s)"
}
trap on_exit EXIT

# One pi run ends when an agent run logs no experiment or a model turn fails. Each new run is a
# fresh session that resumes from .auto/prompt.md and .auto/log.jsonl, with the same baseline.
# The loop stops at the experiment cap, at ULTRA_NIGHT_DEADLINE, or after STALLED_RUNS runs in a
# row logged nothing.
STALLED_RUNS=${STALLED_RUNS:-5}
# No bash: the model cannot run git, cargo or the bench itself, or edit what it cannot name.
TOOLS=read,grep,find,ls,edit,write,cargo_check,experiment*
TARGETS=tuning/targets.json
runs_started=0
logged() {
  if [ -f .auto/log.jsonl ]; then jq -s 'map(select(.status != null)) | length' .auto/log.jsonl; else echo 0; fi
}
stalled=0
while :; do
  before=$(logged)
  [ "$before" -lt "$MAX_EXPERIMENTS" ] || break
  [ -z "${ULTRA_NIGHT_DEADLINE:-}" ] || [ "$(date +%s)" -lt "$ULTRA_NIGHT_DEADLINE" ] || break
  # One target per pi run: this run edits only its files, and the next run takes the next target.
  target=$(jq -r --argjson i "$runs_started" '.[$i % length].id' "$TARGETS")
  idea=$(jq -r --arg id "$target" '.[] | select(.id == $id) | .idea + " Files you may edit: " + (.files | join(", ")) + "."' "$TARGETS")
  runs_started=$((runs_started + 1))
  echo "pi run $runs_started on target $target"
  PERSON_BLUR_TARGET=$target pi -p --approve --mode json --model "$MODEL" --tools "$TOOLS" --session-dir "$RUN_DIR/sessions" "/autoresearch Lower instructions_m_per_frame. Read .auto/prompt.md first; keep the quality floor in it. This run's target: $target. $idea After each edit call cargo_check, then experiment. Run up to $MAX_EXPERIMENTS experiments, then stop." \
    /wait-until-settled | node scripts/pi-progress.mjs \
    || echo "pi exited with status ${PIPESTATUS[0]} (progress filter: ${PIPESTATUS[1]})" >&2
  record --log .auto/log.jsonl
  if [ "$(logged)" -gt "$before" ]; then stalled=0; else stalled=$((stalled + 1)); fi
  [ "$stalled" -lt "$STALLED_RUNS" ] || { echo "$STALLED_RUNS pi runs in a row logged no experiment; stopping" >&2; exit 1; }
done
