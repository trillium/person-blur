#!/bin/bash
# bash autoresearch-box/test/run.test.sh
# The box's run end to end on its toy project, with the stand-in pi (stand-in-pi.mjs) in place of
# hosted models and a local brief file in place of the bead: the machine report comes first and
# names credentials without their values, the run measures a baseline and keeps a real
# improvement, the public output holds neither the brief's words nor a secret, pi never sees the
# box's own secrets and neither does the project's setup, and the budget ceiling and the fresh-log
# rule hold.
set -uo pipefail
box=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fail=0
expect() { # expect <name> <pattern> <text>
  if printf '%s' "$3" | grep -q -- "$2"; then echo "ok   $1"; else echo "FAIL $1: wanted /$2/ in:"; printf '%s\n' "$3" | tail -n 20; fail=1; fi
}
refuse() { # refuse <name> <pattern> <text>
  if printf '%s' "$3" | grep -q -- "$2"; then echo "FAIL $1: /$2/ found"; fail=1; else echo "ok   $1"; fi
}

toy() { # a fresh git repository of the toy project at $work/toy
  rm -rf "$work/toy" "$work/run" "$work/calls.jsonl"
  mkdir -p "$work/toy"
  (cd "$box/examples/toy" && tar cf - --exclude=__pycache__ .) | (cd "$work/toy" && tar xf -)
  # A setup step, as a project's build would run, that records the environment it was given.
  node -e 'const f=process.argv[1],p=JSON.parse(require("fs").readFileSync(f,"utf8"));p.setup=["env | cut -d= -f1 >\"$TEST_SETUP_ENV\""];require("fs").writeFileSync(f,JSON.stringify(p))' "$work/toy/autoresearch-box.json"
  git -C "$work/toy" init -q -b main
  git -C "$work/toy" add .
  git -C "$work/toy" -c user.name=t -c user.email=t@example.invalid commit -qm toy
}
printf 'Make count_primes faster.\nBRIEF-ONLY-WORDS-7f3a in the bead.\n' >"$work/brief.md"
secrets=(TS_AUTHKEY=tskey-auth-VALUE-1a2b BEADS_PASSWORD=VALUE-pw-3c4d AUTORESEARCH_GH_TOKEN=VALUE-gh-5e6f ANTHROPIC_API_KEY=VALUE-sk-7a8b BEADS_HOST=VALUE-host-9e0f)
run() { # run <phase> [VAR=value...]
  local phase=$1
  shift
  env "${secrets[@]}" AUTORESEARCH_RUN_DIR="$work/run" AUTORESEARCH_BRIEF_FILE="$work/brief.md" AUTORESEARCH_REPO="$work/toy" \
    AUTORESEARCH_PI="$box/test/stand-in-pi.mjs" AUTORESEARCH_NO_PUSH=1 AUTORESEARCH_MAX_EXPERIMENTS=3 AUTORESEARCH_BUDGET_USD=1 \
    STAND_IN_CALLS="$work/calls.jsonl" TEST_SETUP_ENV="$work/setup-env.txt" "$@" bash "$box/run.sh" "$phase" 2>&1
}

toy
out=$(run all)
expect "the run ends" "local brief: no bead to comment on" "$out"
expect "the machine report comes first" "^== machine" "$(printf "%s\n" "$out" | grep -m 1 .)"
expect "the report names credentials" "env_names .*ANTHROPIC_API_KEY.*BEADS_PASSWORD.*TS_AUTHKEY" "$out"
node -e 'JSON.parse(require("fs").readFileSync(process.argv[1],"utf8"))' "$work/run/public/hello.json" && echo "ok   the report's JSON parses" || fail=1
public=$(cat "$work/run/public/"* 2>/dev/null)
refuse "no secret value in the job's log or public files" "VALUE-" "$out$public"
refuse "no brief words in the job's log or public files" "BRIEF-ONLY-WORDS" "$out$public"
expect "the brief is identified by its hash" "sha256 \`$(node -e 'console.log(require("crypto").createHash("sha256").update(require("fs").readFileSync(process.argv[1])).digest("hex"))' "$work/brief.md")\`" "$public"
expect "the baseline is measured with the box meter's readings" "| Baseline | [0-9.]* | [0-9.]* | [0-9.]* | [0-9.]* |" "$public"
expect "the kept change is compared with the baseline" "| Test divisors only up to the square root of n | [0-9.]* (-[0-9.]*%)" "$public"
expect "the run stops at its cap" "stopped because experiment cap of 3 reached" "$public"
expect "deliver would push one kept commit" "dry run: 1 kept commits on autoresearch/" "$(cat "$work/run/public/pr.txt")"
expect "the kept commit is on the run's branch" "Test divisors only up to the square root of n" "$(git -C "$work/run/project" log --format=%s main..HEAD)"
envs=$(node -e 'for (const l of require("fs").readFileSync(process.argv[1],"utf8").trim().split("\n")) console.log(JSON.parse(l).envNames.join(" "))' "$work/calls.jsonl")
refuse "pi never sees the box's secrets" "TS_AUTHKEY\|BEADS_PASSWORD\|BEADS_HOST\|AUTORESEARCH_GH_TOKEN" "$envs"
expect "pi sees the model's key" "ANTHROPIC_API_KEY" "$envs"
expect "project setup ran" "^PATH$" "$(cat "$work/setup-env.txt" 2>/dev/null)"
refuse "project setup never sees the box's secrets" "TS_AUTHKEY\|BEADS_PASSWORD\|BEADS_HOST\|AUTORESEARCH_GH_TOKEN" "$(cat "$work/setup-env.txt" 2>/dev/null)"

toy
run hello >/dev/null
run prepare >/dev/null
out=$(run loop AUTORESEARCH_BUDGET_USD=71)
expect "a budget above the ceiling is refused" "at most 70 dollars, got 71" "$out"

toy
mkdir -p "$work/toy/.auto"
echo '{"run":1,"status":"keep","metric":1}' >"$work/toy/.auto/log.jsonl"
git -C "$work/toy" add -f .auto/log.jsonl
git -C "$work/toy" -c user.name=t -c user.email=t@example.invalid commit -qm "a log from another machine"
run hello >/dev/null
out=$(run prepare)
expect "a log carried from another machine is refused" "a run starts with a fresh log" "$out"

exit $fail
