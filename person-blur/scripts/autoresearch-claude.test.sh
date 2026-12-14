#!/bin/bash
# bash scripts/autoresearch-claude.test.sh
# PEB-21: the Claude runner end to end, in a scratch copy of the project with a stand-in `claude`
# (CLAUDE_BIN), a stand-in bench that replays readings and a cargo that succeeds. The stand-in does
# what the skill asks of the model, through the real experiment tool, and prints stream-json events
# as `claude -p --output-format stream-json --verbose` does, with a cost on each result. It checks the
# flags the runner passes, the run store and page, the experiment cap and the dollar budget.
set -uo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fail=0
expect() { # expect <name> <pattern> <text>
  if printf '%s' "$3" | grep -q -- "$2"; then echo "ok   $1"; else echo "FAIL $1: wanted /$2/ in:"; printf '%s\n' "$3"; fail=1; fi
}

setup() { # a fresh scratch project in $work/p, its own git repository
  rm -rf "$work/p" "$work/bin" "$work/store" "$work/readings.calls"
  mkdir -p "$work/p" "$work/bin"
  (cd "$src" && tar cf - --exclude=./target --exclude=./assets --exclude=./results --exclude=./.auto --exclude=./site .) | (cd "$work/p" && tar xf -)
  cat > "$work/p/scripts/autoresearch-bench.sh" <<'B'
#!/bin/bash
# Prints the next line of $READINGS as the metric.
n=$(cat "$READINGS.calls" 2>/dev/null || echo 0); echo $((n + 1)) > "$READINGS.calls"
metric=$(sed -n "$((n + 1))p" "$READINGS")
echo "METRIC instructions_m_per_frame=$metric"
echo "METRIC quality_loss=0.01"
B
  printf '#!/bin/bash\nexit 0\n' > "$work/bin/cargo"
  # The stand-in model: status, then a baseline when there is none, then one edit of its target's
  # first file, check and run. Each tool call goes through the guard hook first, as Claude Code's
  # PreToolUse hook would.
  cat > "$work/bin/claude" <<'C'
#!/bin/bash
printf '%s\n' "$*" >> "$FAKE_ARGS"
echo "PERSON_BLUR_TARGET=$PERSON_BLUR_TARGET" >> "$FAKE_ARGS"
id=0
ev() { jq -cn "$@"; }
ev '{type:"system",subtype:"init",model:"claude-test",tools:["Bash","Edit","Read"]}'
tool() { # tool <name> <input json>, then runs it
  id=$((id + 1))
  ev --arg n "$1" --argjson i "$2" --arg id "t$id" '{type:"assistant",message:{id:("m"+$id),role:"assistant",content:[{type:"tool_use",id:$id,name:$n,input:$i}],usage:{input_tokens:100,output_tokens:20}}}'
  deny=$(jq -cn --arg n "$1" --argjson i "$2" '{tool_name:$n,tool_input:$i}' | node scripts/claude-guard.ts)
  if [ -n "$deny" ]; then out=$(printf '%s' "$deny" | jq -r .hookSpecificOutput.permissionDecisionReason); err=true
  elif [ "$1" = Bash ]; then out=$(bash -c "$(printf '%s' "$2" | jq -r .command)" 2>&1); err=false
  else f=$(printf '%s' "$2" | jq -r .file_path); printf '// edited %s\n' "$RANDOM" >> "$f"; out="edited $f"; err=false; fi
  ev --arg id "t$id" --arg o "$out" --argjson e "$err" '{type:"user",message:{role:"user",content:[{type:"tool_result",tool_use_id:$id,content:$o,is_error:$e}]}}'
  LAST=$out
}
tool Bash '{"command":"node scripts/claude-experiment.ts status"}'
if printf '%s' "$LAST" | grep -q 'baseline: none'; then
  tool Bash '{"command":"node scripts/claude-experiment.ts check"}'
  tool Bash '{"command":"node scripts/claude-experiment.ts run --description \"Baseline\""}'
fi
tool Edit "$(jq -cn --arg f "$PWD/tuning/targets.json" '{file_path:$f}')"
file=$(jq -r --arg t "$PERSON_BLUR_TARGET" '.[] | select(.id == $t) | .files[0]' tuning/targets.json)
tool Edit "$(jq -cn --arg f "$PWD/$file" '{file_path:$f}')"
tool Bash '{"command":"cargo test"}'
tool Bash '{"command":"node scripts/claude-experiment.ts check"}'
tool Bash '{"command":"node scripts/claude-experiment.ts run --description \"Try one idea\""}'
ev '{type:"assistant",message:{id:"mz",role:"assistant",content:[{type:"text",text:"Tried one idea."}],usage:{input_tokens:300,output_tokens:10}}}'
ev --argjson c "${FAKE_COST:-0.3}" '{type:"result",subtype:"success",is_error:false,num_turns:6,total_cost_usd:$c,duration_ms:1200,result:"Tried one idea.",usage:{input_tokens:1000,cache_read_input_tokens:500,output_tokens:80}}'
C
  chmod +x "$work/bin/claude" "$work/bin/cargo" "$work/p/scripts/autoresearch-bench.sh"
  (cd "$work/p" && git init -q -b main && git add -A && git -c user.name=t -c user.email=t@example.com commit -q -m start)
  printf '.auto/\n' >> "$work/p/.git/info/exclude"
}

setup
out=$(printf '56.0\n55.0\n54.99\n' > "$work/readings"; cd "$work/p" && env PATH="$work/bin:$PATH" CLAUDE_BIN="$work/bin/claude" READINGS="$work/readings" FAKE_ARGS="$work/args" \
  AUTORESEARCH_RUNS="$work/store" MAX_EXPERIMENTS=3 GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.com GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.com \
  scripts/autoresearch-claude.sh 2>&1)
expect "the run starts on its own branch" "Switched to a new branch 'autoresearch/" "$out"
expect "two claude runs, one target each" "claude run 2 on target gpu-encode" "$out"
expect "progress lines carry the model and each tool" "session start (model claude-test)" "$out"
expect "the hook refuses an edit outside the target" "tool Edit end (error, .*): tuning/targets.json is not a file you may edit now" "$out"
expect "the hook refuses any other Bash" "tool Bash end (error, .*): In this loop Bash runs only the experiment tool" "$out"
expect "a baseline, then a keep past the margin" "BASELINE #1.*" "$out"
expect "a keep is committed" "KEEP #2: instructions_m_per_frame 55" "$out"
expect "a small gain is discarded" "DISCARD #3" "$out"
expect "the run stops at the cap" "experiments logged: 3; spent: \$0.6" "$out"
args=$(cat "$work/args")
expect "claude gets the loop's settings" "--settings tuning/claude-settings.json --setting-sources project --permission-mode dontAsk --strict-mcp-config --tools Read,Grep,Glob,Edit,Write,Bash" "$args"
expect "the first process gets the whole budget" "--max-budget-usd 20.00" "$args"
expect "the second what is left" "--max-budget-usd 19.70" "$args"
expect "each process has a target" "PERSON_BLUR_TARGET=segment-input" "$args"
log=$(cd "$work/p" && git log --format=%s)
expect "the kept change is a commit on the branch" "autoresearch #2: Try one idea" "$log"
store=$(ls "$work/store"/*/)
expect "the run store keeps the log and the events" "claude" "$store"
run=$(cat "$work/store"/2*/run.json)
expect "with a start and an end" '"ended"' "$run"
page=$(cat "$work/store/site/index.html")
expect "the page shows the model and the cost" "claude-test" "$page"
expect "and the cost" '\$0.60' "$page"

setup
out=$(printf '56.0\n55.0\n54.0\n53.0\n' > "$work/readings"; cd "$work/p" && env PATH="$work/bin:$PATH" CLAUDE_BIN="$work/bin/claude" READINGS="$work/readings" FAKE_ARGS="$work/args" \
  AUTORESEARCH_RUNS="$work/store" MAX_BUDGET_USD=1 FAKE_COST=0.6 GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@example.com GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@example.com \
  scripts/autoresearch-claude.sh 2>&1)
expect "the run stops when the budget is spent" 'budget of \$1 spent; stopping' "$out"
expect "after one process" "experiments logged: 2; spent: \$0.6" "$out"

setup
(cd "$work/p" && echo '// dirty' >> src/lib.rs)
out=$(cd "$work/p" && env PATH="$work/bin:$PATH" CLAUDE_BIN="$work/bin/claude" scripts/autoresearch-claude.sh 2>&1)
expect "a dirty tree is refused" "tree is not clean" "$out"

out=$(cd "$work/p" && env AUTORESEARCH_RUNNER=nope scripts/autoresearch.sh 2>&1)
expect "the dispatcher names its two runners" "must be claude or pi" "$out"

exit $fail
