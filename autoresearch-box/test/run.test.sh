#!/bin/bash
# bash autoresearch-box/test/run.test.sh
# The box's run end to end on its toy project. The test is the agent session: it follows
# .claude/skills/autoresearch-box/SKILL.md, runs each phase of run.sh and edits the project between
# experiments, with a local brief file in place of the bead. It checks what the box's README promises
# around the agent: the machine report comes first and names credentials without their values;
# the cap given at the start holds in every later command; every figure is compared with this run's
# own baseline; the public output holds neither the brief's words nor a secret; the project's setup,
# checks and own experiment tool never see the box's secrets, but for the studio commands' GitHub token; the best change waits on a branch for
# a pull request; and a log carried from another machine is refused.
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

profile_set() { # profile_set <javascript that changes p>: edits the toy's profile before its commit
  node -e 'const fs=require("fs"),f=process.argv[1],p=JSON.parse(fs.readFileSync(f,"utf8"));'"$1"';fs.writeFileSync(f,JSON.stringify(p))' "$work/toy/autoresearch-box.json"
}
commit_toy() {
  git -C "$work/toy" init -q -b main
  git -C "$work/toy" add .
  git -C "$work/toy" -c user.name=t -c user.email=t@example.invalid commit -qm toy
}
toy() { # a fresh copy of the toy project at $work/toy, not yet a repository
  rm -rf "$work/toy" "$work/run" "$work"/*.txt
  mkdir -p "$work/toy"
  (cd "$box/examples/toy" && tar cf - --exclude=__pycache__ .) | (cd "$work/toy" && tar xf -)
}
printf 'Make count_primes faster.\nBRIEF-ONLY-WORDS-7f3a in the bead.\n' >"$work/brief.md"
secrets=(TS_AUTHKEY=tskey-auth-VALUE-1a2b BEADS_PASSWORD=VALUE-pw-3c4d BEADS_HOST=VALUE-host-9e0f AUTORESEARCH_GH_TOKEN=VALUE-gh-5e6f GH_TOKEN=VALUE-gh-7a8b GITHUB_TOKEN=VALUE-gh-9c0d)
box_secrets="TS_AUTHKEY\|BEADS_PASSWORD\|BEADS_HOST\|GH_TOKEN\|GITHUB_TOKEN"
run() { # run <phase> [arguments...]: one command of the session, which carries the box's secrets
  env "${secrets[@]}" AUTORESEARCH_RUN_DIR="$work/run" AUTORESEARCH_NO_PUSH=1 TEST_SETUP_ENV="$work/setup-env.txt" \
    TEST_CHECK_ENV="$work/check-env.txt" TEST_TOOL_CALLS="$work/tool-calls.txt" bash "$box/run.sh" "$@" 2>&1
}
primes() { cp "$work/$1.py" "$work/run/project/primes.py"; }

# Two changes the session tries: one much faster, one slower.
sed 's/range(2, n)/range(2, int(n ** 0.5) + 1)/' "$box/examples/toy/primes.py" >"$work/sqrt.py"
sed 's/if all(n % d for d in range(2, n)):/if all(n % d for d in range(2, n)) and all(n % d for d in range(2, n)):/' "$box/examples/toy/primes.py" >"$work/twice.py"

# The session on the toy project, with the box's own experiment tool.
toy
# A setup step and a check, as a project's build and tests would run, that record the environment
# they were given.
profile_set 'p.setup=["env | cut -d= -f1 >\"$TEST_SETUP_ENV\""];p.checks=[...p.checks,"env | cut -d= -f1 >\"$TEST_CHECK_ENV\""]'
commit_toy
log=$(AUTORESEARCH_MAX_EXPERIMENTS=3 run hello)
log+=$(AUTORESEARCH_BRIEF_FILE="$work/brief.md" AUTORESEARCH_REPO="$work/toy" run prepare)
project=$(run project)
log+=$project
baseline=$(run experiment run --description "Baseline")
primes sqrt
kept=$(run experiment run --description "Test divisors only up to the square root of n" --hypothesis "a composite has a divisor at most its square root")
primes twice
discarded=$(run experiment run --description "Test every divisor twice")
primes twice
capped=$(run experiment run --description "Test every divisor twice, again")
status=$(run experiment status)
deliver=$(run deliver)
log+=$baseline$kept$discarded$capped$status$deliver

expect "the machine report comes first" "^== machine" "$(printf "%s\n" "$log" | grep -m 1 .)"
expect "the report names credentials" "env_names .*AUTORESEARCH_GH_TOKEN.*BEADS_PASSWORD.*GH_TOKEN.*TS_AUTHKEY" "$log"
node -e 'JSON.parse(require("fs").readFileSync(process.argv[1],"utf8"))' "$work/run/public/hello.json" && echo "ok   the report's JSON parses" || fail=1
expect "the project phase tells the session the goal and how to run an experiment" "Goal: Make count_primes in primes.py faster.*" "$project"
expect "the project phase names the files the session may change" "Files you may change: primes.py." "$project"
expect "the first experiment is the baseline" "^BASELINE #1: primes_ms" "$baseline"
expect "a faster change is kept" "^KEEP #2: primes_ms" "$kept"
expect "a slower change is reverted" "^DISCARD #3: primes_ms" "$discarded"
expect "the cap given to hello holds in a later command" "^REFUSED: This run has logged 3 experiments, its cap of 3" "$capped"
expect "status reads the run's log" "experiments logged: 3 (2 keep, 1 discard); left: 0" "$status"
public=$(cat "$work/run/public/"* 2>/dev/null)
refuse "no secret value in the session's output or public files" "VALUE-" "$log$public"
refuse "no brief words in the session's output or public files" "BRIEF-ONLY-WORDS" "$log$public"
expect "the brief is identified by its hash" "sha256 \`$(node -e 'console.log(require("crypto").createHash("sha256").update(require("fs").readFileSync(process.argv[1])).digest("hex"))' "$work/brief.md")\`" "$public"
expect "the baseline is measured with the box meter's readings" "| Baseline | [0-9.]* | [0-9.]* | [0-9.]* | [0-9.]* |" "$public"
expect "the kept change is compared with the baseline" "| Test divisors only up to the square root of n | [0-9.]* (-[0-9.]*%)" "$public"
expect "deliver would push one kept commit" "dry run: 1 kept commits on autoresearch/" "$(cat "$work/run/public/pr.txt")"
expect "the kept commit is on the run's branch" "autoresearch #2: Test divisors only up to the square root of n" "$(git -C "$work/run/project" log --format=%s main..HEAD)"
expect "with a brief from a file, the bead comment is handed back" "hand .*bead-comment.md back with the bead" "$deliver"
expect "the bead comment holds the summary" "| Baseline |" "$(cat "$work/run/public/bead-comment.md")"
expect "project setup ran" "^PATH$" "$(cat "$work/setup-env.txt" 2>/dev/null)"
refuse "project setup never sees the box's secrets" "$box_secrets" "$(cat "$work/setup-env.txt" 2>/dev/null)"
expect "the project's checks ran" "^PATH$" "$(cat "$work/check-env.txt" 2>/dev/null)"
refuse "the project's checks never see the box's secrets" "$box_secrets" "$(cat "$work/check-env.txt" 2>/dev/null)"

# A project with its own experiment tool, as person-blur has: run.sh runs it with the session's
# arguments, the run's cap and deadline, and none of the box's secrets (but for a studio command, below).
toy
cat >"$work/toy/tool.sh" <<'EOF'
#!/bin/bash
{
  echo "arguments: $*"
  echo "cap: ${AUTORESEARCH_MAX_EXPERIMENTS:-unset} ${MAX_EXPERIMENTS:-unset}"
  echo "deadline: ${AUTORESEARCH_DEADLINE:-unset}"
  env | cut -d= -f1
} >"$TEST_TOOL_CALLS"
EOF
profile_set 'p.experiment="bash tool.sh"'
commit_toy
AUTORESEARCH_MAX_EXPERIMENTS=4 AUTORESEARCH_DEADLINE=4102444800 run hello >/dev/null
AUTORESEARCH_BRIEF_FILE="$work/brief.md" AUTORESEARCH_REPO="$work/toy" run prepare >/dev/null
project=$(run project)
run experiment run --description "Baseline, with a quote's \"words\"" >/dev/null
calls=$(cat "$work/tool-calls.txt" 2>/dev/null)
expect "the project phase points the session at the project's own tool" "This project has its own experiment tool" "$project"
expect "the project's tool gets the session's arguments" "^arguments: run --description Baseline, with a quote's \"words\"$" "$calls"
expect "the project's tool gets the run's cap" "^cap: 4 4$" "$calls"
expect "the project's tool gets the run's deadline" "^deadline: 4102444800$" "$calls"
refuse "the project's tool never sees the box's secrets" "$box_secrets" "$calls"
# Its studio subcommands dispatch a GitHub Actions run with the session's GH_TOKEN and GITHUB_TOKEN,
# and no other secret of the box.
run experiment studio run >/dev/null
studio_calls=$(cat "$work/tool-calls.txt" 2>/dev/null)
expect "the studio subcommands get the session's GH_TOKEN" "^GH_TOKEN$" "$studio_calls"
expect "the studio subcommands get the session's GITHUB_TOKEN" "^GITHUB_TOKEN$" "$studio_calls"
refuse "the studio subcommands never get the box's other secrets" "TS_AUTHKEY\|BEADS_PASSWORD\|BEADS_HOST\|AUTORESEARCH_GH_TOKEN" "$studio_calls"

# A log carried from another machine.
toy
commit_toy
mkdir -p "$work/toy/.auto"
echo '{"run":1,"status":"keep","metric":1}' >"$work/toy/.auto/log.jsonl"
git -C "$work/toy" add -f .auto/log.jsonl
git -C "$work/toy" -c user.name=t -c user.email=t@example.invalid commit -qm "a log from another machine"
run hello >/dev/null
out=$(AUTORESEARCH_BRIEF_FILE="$work/brief.md" AUTORESEARCH_REPO="$work/toy" run prepare)
expect "a log carried from another machine is refused" "a run starts with a fresh log" "$out"

exit $fail
