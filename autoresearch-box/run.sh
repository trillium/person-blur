#!/bin/bash
# One autoresearch run on a fresh box, in four phases:
#
#   autoresearch-box/run.sh hello      report the machine (always first)
#   autoresearch-box/run.sh prepare    fetch the brief from its bead; clone the project; branch
#   autoresearch-box/run.sh project    set the project up: its packages, setup and session files
#                                      (no models: `.auto/measure.sh` then checks the bench by hand)
#   autoresearch-box/run.sh loop       run the experiments, the baseline first (runs project if needed)
#   autoresearch-box/run.sh deliver    open the best result as a pull request; comment on the bead
#   autoresearch-box/run.sh all        the four in order
#
# The phases share state through $AUTORESEARCH_RUN_DIR/run.env, so a workflow can run each as its
# own step and give each step only the secrets it needs (see README.md).
#
# Inputs (environment):
#   AUTORESEARCH_BEAD            the bead whose description is the run's whole brief, or
#   AUTORESEARCH_BRIEF_FILE      a local brief file instead (tests and local runs; no tailnet)
#   AUTORESEARCH_REPO            the project: owner/name on GitHub, or a git URL or local path
#   AUTORESEARCH_REF             the branch to start from (default: the repository's default)
#   AUTORESEARCH_PROFILE         the project's box profile, relative to its top (default autoresearch-box.json)
#   AUTORESEARCH_PLANNER_MODEL   default anthropic/claude-opus-5-5
#   AUTORESEARCH_WORKER_MODEL    default anthropic/claude-sonnet-5-5
#   AUTORESEARCH_BUDGET_USD      the run's model budget (default 20); refused above
#   AUTORESEARCH_BUDGET_CEILING_USD  (default 70)
#   AUTORESEARCH_MAX_EXPERIMENTS default 30
#   AUTORESEARCH_HOURS           how long the loop may run (default 5); or AUTORESEARCH_DEADLINE in epoch seconds
#   AUTORESEARCH_RUN_DIR         the run folder (default $RUNNER_TEMP or $TMPDIR, then autoresearch-run)
#   AUTORESEARCH_NO_PUSH=1       deliver prints what it would push and open instead
#   AUTORESEARCH_GH_TOKEN        pushes the branch and opens the pull request (deliver only)
#   the model provider's key     such as ANTHROPIC_API_KEY (loop only)
#   tailnet.sh and bead.sh read their own (prepare and deliver only)
#
# Nothing here prints the brief: the job's log is public on a public repository. The brief, the
# plans and pi's sessions stay in $AUTORESEARCH_RUN_DIR/private and sessions; only public/ is meant
# for upload.
set -euo pipefail

box=$(cd "$(dirname "$0")" && pwd)
run_dir=${AUTORESEARCH_RUN_DIR:-${RUNNER_TEMP:-${TMPDIR:-/tmp}}/autoresearch-run}
mkdir -p "$run_dir/public" "$run_dir/private"
chmod 700 "$run_dir/private"
state=$run_dir/run.env

say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "$*" >&2; exit 1; }
remember() { printf '%s=%q\n' "$1" "$2" >>"$state"; }
recall() { [ -f "$state" ] || die "no $state: run the earlier phases first"; source "$state"; }
json() { node -e 'const j=JSON.parse(require("fs").readFileSync(process.argv[1],"utf8"));const v=process.argv[2].split(".").reduce((o,k)=>o==null?o:o[k],j);if(v!=null)console.log(typeof v==="object"?JSON.stringify(v):v)' "$@"; }

# The box's own secrets, which neither project setup nor pi needs. Model keys (*_API_KEY) stay.
scrubbed() {
  local unset=() name
  for name in $(compgen -e); do
    [[ ,${AUTORESEARCH_KEEP_ENV:-}, == *",$name,"* ]] && continue
    if [[ $name =~ ^(TS_|BEADS_|MYSQL_|ACTIONS_) || $name =~ (TOKEN|PASSWORD|_PWD|AUTHKEY|AUTH_KEY|SECRET)$ ]]; then unset+=(-u "$name"); fi
  done
  env "${unset[@]}" "$@"
}

hello() {
  : >"$state"
  local deadline=${AUTORESEARCH_DEADLINE:-$(($(date +%s) + ${AUTORESEARCH_HOURS:-5} * 3600))}
  remember DEADLINE "$deadline"
  remember STARTED "$(date -u +%Y%m%d-%H%M)"
  AUTORESEARCH_DEADLINE=$deadline bash "$box/hello.sh" "$run_dir/public/hello.json" | tee "$run_dir/public/hello.txt"
}

# On the tailnet only for the command: down again after it, and on any exit before that.
with_tailnet() {
  trap 'bash "$box/tailnet.sh" down || true' EXIT
  bash "$box/tailnet.sh" up
  "$@"
  bash "$box/tailnet.sh" down
  trap - EXIT
}

prepare() {
  recall
  if [ -n "${AUTORESEARCH_BRIEF_FILE:-}" ]; then
    cp "$AUTORESEARCH_BRIEF_FILE" "$run_dir/private/brief.md"
    node -e 'const fs=require("fs"),c=require("crypto");const b=fs.readFileSync(process.argv[1]);fs.writeFileSync(process.argv[2],JSON.stringify({id:"local",title:"local brief file",brief_bytes:b.length,brief_sha256:c.createHash("sha256").update(b).digest("hex")},null,2)+"\n")' \
      "$run_dir/private/brief.md" "$run_dir/private/bead.json"
    say "brief from a local file, sha256 $(json "$run_dir/private/bead.json" brief_sha256)"
  else
    [ -n "${AUTORESEARCH_BEAD:-}" ] || die "set AUTORESEARCH_BEAD (or AUTORESEARCH_BRIEF_FILE)"
    with_tailnet bash "$box/bead.sh" get "$AUTORESEARCH_BEAD" "$run_dir/private"
  fi
  remember BEAD "$(json "$run_dir/private/bead.json" id)"

  local repo=${AUTORESEARCH_REPO:?set AUTORESEARCH_REPO} url project=$run_dir/project
  case "$repo" in
    */*/* | /* | .* | *:*) url=$repo ;;
    */*) url=https://github.com/$repo.git ;;
    *) die "AUTORESEARCH_REPO must be owner/name, a git URL or a path" ;;
  esac
  rm -rf "$project"
  local clone=(git clone --quiet)
  [ -z "${AUTORESEARCH_REF:-}" ] || clone+=(--branch "$AUTORESEARCH_REF")
  GIT_ASKPASS="$box/askpass.sh" GIT_TERMINAL_PROMPT=0 "${clone[@]}" "$url" "$project"
  local base
  base=$(git -C "$project" rev-parse --abbrev-ref HEAD)
  local profile=$project/${AUTORESEARCH_PROFILE:-autoresearch-box.json}
  [ -f "$profile" ] || die "the project has no box profile at ${AUTORESEARCH_PROFILE:-autoresearch-box.json}"
  node "$box/profile.mjs" check "$profile"
  local workdir=$project/$(json "$profile" workdir || true)
  [ -d "$workdir" ] || die "the profile's workdir does not exist"
  # pi-autoresearch's log must start empty on this box: readings from another machine are not
  # comparable, even from one of the same kind.
  [ ! -e "$workdir/.auto/log.jsonl" ] || die "$workdir/.auto/log.jsonl exists; a run starts with a fresh log"
  local branch=autoresearch/${STARTED}-box
  git -C "$project" switch --quiet -c "$branch"
  if [ -z "$(git -C "$project" config user.email || true)" ]; then
    git -C "$project" config user.name "${AUTORESEARCH_GIT_NAME:-github-actions[bot]}"
    git -C "$project" config user.email "${AUTORESEARCH_GIT_EMAIL:-41898282+github-actions[bot]@users.noreply.github.com}"
  fi
  remember REPO "$repo"
  remember PROJECT "$project"
  remember PROFILE "$profile"
  remember WORKDIR "$workdir"
  remember BASE "$base"
  remember BRANCH "$branch"
  say "project cloned at $(git -C "$project" rev-parse --short HEAD) on $base; working on $branch"
}

# The profile's PATH folders, for every phase after setup: pi's tools (cargo_check) need them too.
profile_path() {
  local dir
  while IFS= read -r dir; do PATH=$dir:$PATH; done < <(node "$box/profile.mjs" path "$PROFILE")
  export PATH
}

project() {
  recall
  cd "$WORKDIR"
  profile_path
  local apt step
  apt=$(node "$box/profile.mjs" apt "$PROFILE")
  if [ -n "$apt" ]; then
    say "installing the profile's packages: $apt"
    # shellcheck disable=SC2086
    if [ "$(id -u)" = 0 ]; then apt-get install -y -qq $apt >/dev/null; else sudo -n apt-get install -y -qq $apt >/dev/null; fi
  fi
  while IFS= read -r step; do
    [ -n "$step" ] || continue
    say "setup: $step"
    scrubbed bash -c "$step"
  done < <(node "$box/profile.mjs" setup "$PROFILE")

  node "$box/profile.mjs" session "$PROFILE" "$WORKDIR" "$box"
  # pi-autoresearch excludes .auto/ itself once the worker sets the session up; until then a
  # commit must not pick up the box's files either.
  local exclude
  exclude=$(git rev-parse --git-path info/exclude)
  mkdir -p "$(dirname "$exclude")"
  grep -qx '.auto/' "$exclude" 2>/dev/null || echo '.auto/' >>"$exclude"
  remember PROJECT_READY 1
  say "project ready: $WORKDIR/.auto/measure.sh runs the bench"
}

loop() {
  recall
  local budget=${AUTORESEARCH_BUDGET_USD:-20} ceiling=${AUTORESEARCH_BUDGET_CEILING_USD:-70}
  node -e 'const [b,c]=process.argv.slice(1).map(Number);if(!(b>0&&b<=c)){console.error(`budget must be above 0 and at most ${c} dollars, got ${process.argv[1]}`);process.exit(1)}' "$budget" "$ceiling"
  [ "${PROJECT_READY:-}" = 1 ] || project
  cd "$WORKDIR"
  profile_path
  AUTORESEARCH_DEADLINE=$DEADLINE AUTORESEARCH_BUDGET_USD=$budget node "$box/profile.mjs" config "$PROFILE" "$run_dir" "$box" >"$run_dir/private/loop-config.json"
  scrubbed node "$box/loop.mjs" "$run_dir/private/loop-config.json"
  summarize
}

summarize() {
  node "$box/summary.mjs" "$run_dir" "$WORKDIR" "$PROFILE" >/dev/null
  [ ! -f "$run_dir/loop.json" ] || cp "$run_dir/loop.json" "$run_dir/public/loop.json"
  cat "$run_dir/public/summary.md"
}

deliver() {
  recall
  [ -f "$run_dir/public/summary.md" ] || summarize >/dev/null
  local kept note=$run_dir/private/bead-comment.md url=""
  kept=$(git -C "$PROJECT" rev-list --count "$BASE..$BRANCH")
  if [ "$kept" -eq 0 ]; then
    say "no kept change; nothing to push"
  elif [ "${AUTORESEARCH_NO_PUSH:-}" = 1 ]; then
    say "dry run: would push $BRANCH ($kept kept commits) and open a pull request against $BASE"
    echo "dry run: $kept kept commits on $BRANCH, not pushed" >"$run_dir/public/pr.txt"
  else
    [ -n "${AUTORESEARCH_GH_TOKEN:-}" ] || die "AUTORESEARCH_GH_TOKEN is not set, so the branch cannot be pushed"
    GIT_ASKPASS="$box/askpass.sh" GIT_TERMINAL_PROMPT=0 git -C "$PROJECT" push --quiet origin "$BRANCH"
    local title
    title=$(node "$box/profile.mjs" title "$PROFILE" "$run_dir/public/summary.json")
    # A pull request only: the box never merges. A person reviews and merges it.
    url=$(GH_TOKEN=$AUTORESEARCH_GH_TOKEN gh pr create --repo "$(git -C "$PROJECT" remote get-url origin | sed -E 's#^https://github.com/##; s#\.git$##')" \
      --base "$BASE" --head "$BRANCH" --title "$title" --body-file "$run_dir/public/summary.md")
    echo "$url" | tee "$run_dir/public/pr.txt"
  fi
  {
    cat "$run_dir/public/summary.md"
    echo
    if [ -n "$url" ]; then echo "Pull request: $url"; elif [ "$kept" -eq 0 ]; then echo "No pull request: no change was kept."; else echo "No pull request: dry run."; fi
  } >"$note"
  if [ "$BEAD" = local ]; then
    say "local brief: no bead to comment on"
  else
    with_tailnet bash "$box/bead.sh" comment "$BEAD" "$note"
  fi
}

case "${1:-}" in
  hello) hello ;;
  prepare) prepare ;;
  project) project ;;
  loop) loop ;;
  deliver) deliver ;;
  # One after another, not joined with &&, which would turn off set -e inside each phase.
  all)
    hello
    prepare
    loop
    deliver
    ;;
  *) echo "usage: run.sh hello|prepare|project|loop|deliver|all" >&2; exit 2 ;;
esac
