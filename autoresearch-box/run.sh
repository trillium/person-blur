#!/bin/bash
# One autoresearch run on a fresh Linux box, driven by the agent session that runs these commands,
# such as a Claude cloud session (.claude/skills/autoresearch-box/SKILL.md says how):
#
#   autoresearch-box/run.sh hello      report the machine (always first)
#   autoresearch-box/run.sh prepare    fetch the brief from its bead; clone the project; branch
#   autoresearch-box/run.sh project    set the project up: its packages, setup and session files;
#                                      prints what the agent reads before its first experiment
#   autoresearch-box/run.sh experiment run --description "what changed" [--hypothesis "why"]
#   autoresearch-box/run.sh experiment status
#                                      one experiment, or where the run stands: the project's own
#                                      tool when its profile names one, the box's otherwise
#   autoresearch-box/run.sh deliver    summarize; push and open the pull request when it can
#   autoresearch-box/run.sh comment [<pull request url>]   post the summary on the bead
#
# The phases share state through $AUTORESEARCH_RUN_DIR/run.env, so each can be its own command.
#
# Inputs (environment):
#   AUTORESEARCH_MAX_EXPERIMENTS the run's experiment cap (default 30; hello)
#   AUTORESEARCH_HOURS           how long experiments may start (default 5); or AUTORESEARCH_DEADLINE
#                                in epoch seconds (hello)
#   AUTORESEARCH_BEAD            the bead whose description is the run's whole brief, read over the
#                                tailnet (prepare), or
#   AUTORESEARCH_BRIEF_FILE      the brief as a file instead, such as the bead the session was handed
#   AUTORESEARCH_REPO            the project: owner/name on GitHub, or a git URL or local path (prepare)
#   AUTORESEARCH_REF             the branch to start from (default: the repository's default)
#   AUTORESEARCH_PROFILE         the project's box profile, relative to its top (default autoresearch-box.json)
#   AUTORESEARCH_RUN_DIR         the run folder (default ~/.cache/autoresearch-run)
#   AUTORESEARCH_NO_PUSH=1       deliver prints what it would push and open instead
#   AUTORESEARCH_GH_TOKEN        lets deliver push the branch and open the pull request itself;
#                                without it the session does both with its own GitHub access
#   tailnet.sh and bead.sh read their own (prepare and comment, for a bead read over the tailnet)
#
# Nothing here prints the brief. The brief stays in $AUTORESEARCH_RUN_DIR/private; public/ holds what
# may be shown: the machine report, the summary and the pull request link.
set -euo pipefail

box=$(cd "$(dirname "$0")" && pwd)
# Where setup.sh installs; each of the agent's commands may start with a fresh environment.
export PATH=${AUTORESEARCH_PREFIX:-$HOME/.local}/bin:$PATH
# Under the home folder, not a temp folder that may differ from one of the agent's commands to the next.
run_dir=${AUTORESEARCH_RUN_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/autoresearch-run}
mkdir -p "$run_dir/public" "$run_dir/private"
chmod 700 "$run_dir/private"
state=$run_dir/run.env

say() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { say "$*" >&2; exit 1; }
remember() { printf '%s=%q\n' "$1" "$2" >>"$state"; }
recall() { [ -f "$state" ] || die "no $state: run the earlier phases first"; source "$state"; }
json() { node -e 'const j=JSON.parse(require("fs").readFileSync(process.argv[1],"utf8"));const v=process.argv[2].split(".").reduce((o,k)=>o==null?o:o[k],j);if(v!=null)console.log(typeof v==="object"?JSON.stringify(v):v)' "$@"; }

# The box's own secrets, which neither the project's setup nor its bench and checks need.
scrubbed() {
  local unset=() name
  for name in $(compgen -e); do
    [[ ,${AUTORESEARCH_KEEP_ENV:-}, == *",$name,"* ]] && continue
    if [[ $name =~ ^(TS_|BEADS_|MYSQL_|ACTIONS_) || $name =~ (TOKEN|PASSWORD|_PWD|AUTHKEY|AUTH_KEY|SECRET|_API_KEY)$ ]]; then unset+=(-u "$name"); fi
  done
  env "${unset[@]}" "$@"
}

hello() {
  : >"$state"
  local deadline=${AUTORESEARCH_DEADLINE:-$(($(date +%s) + ${AUTORESEARCH_HOURS:-5} * 3600))}
  local max=${AUTORESEARCH_MAX_EXPERIMENTS:-30}
  [[ $max =~ ^[1-9][0-9]*$ ]] || die "AUTORESEARCH_MAX_EXPERIMENTS must be a whole number above 0, got $max"
  remember DEADLINE "$deadline"
  remember MAX_EXPERIMENTS "$max"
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
  # The run's log must start empty on this box: readings from another machine are not comparable,
  # even from one of the same kind.
  [ ! -e "$workdir/.auto/log.jsonl" ] || die "$workdir/.auto/log.jsonl exists; a run starts with a fresh log"
  local branch=autoresearch/${STARTED}-box
  git -C "$project" switch --quiet -c "$branch"
  if [ -z "$(git -C "$project" config user.email || true)" ]; then
    git -C "$project" config user.name "${AUTORESEARCH_GIT_NAME:-autoresearch box}"
    git -C "$project" config user.email "${AUTORESEARCH_GIT_EMAIL:-autoresearch-box@users.noreply.github.com}"
  fi
  remember REPO "$repo"
  remember PROJECT "$project"
  remember PROFILE "$profile"
  remember WORKDIR "$workdir"
  remember BASE "$base"
  remember BRANCH "$branch"
  say "project cloned at $(git -C "$project" rev-parse --short HEAD) on $base; working on $branch"
}

# The profile's PATH folders, for setup and every experiment.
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
  # A kept change's commit must not pick up the box's files or the run's log.
  local exclude
  exclude=$(git rev-parse --git-path info/exclude)
  mkdir -p "$(dirname "$exclude")"
  grep -qx '.auto/' "$exclude" 2>/dev/null || echo '.auto/' >>"$exclude"
  remember PROJECT_READY 1
  say "project ready in $WORKDIR, where .auto/measure.sh runs the bench. Before the first experiment, read this:"
  node "$box/profile.mjs" brief "$PROFILE"
}

experiment() {
  recall
  [ "${PROJECT_READY:-}" = 1 ] || die "run project first"
  cd "$WORKDIR"
  profile_path
  local own
  own=$(node "$box/profile.mjs" experiment "$PROFILE")
  export AUTORESEARCH_DEADLINE=$DEADLINE AUTORESEARCH_MAX_EXPERIMENTS=$MAX_EXPERIMENTS MAX_EXPERIMENTS=$MAX_EXPERIMENTS
  if [ -n "$own" ]; then
    # The project's own tool, as its profile spells it; the arguments are the agent's.
    # Its studio subcommands dispatch and read a GitHub Actions run with the session's own GH_TOKEN
    # or GITHUB_TOKEN, and run no model-written code with it; every other command goes without.
    if [ "${1:-}" = studio ]; then
      AUTORESEARCH_KEEP_ENV=${AUTORESEARCH_KEEP_ENV:+$AUTORESEARCH_KEEP_ENV,}GH_TOKEN,GITHUB_TOKEN \
        scrubbed bash -c "$own \"\$@\"" experiment "$@"
    else
      scrubbed bash -c "$own \"\$@\"" experiment "$@"
    fi
  else
    scrubbed node "$box/experiment.mjs" "$PROFILE" "$WORKDIR" "$@"
  fi
}

summarize() {
  node "$box/summary.mjs" "$run_dir" "$WORKDIR" "$PROFILE" >/dev/null
  cat "$run_dir/public/summary.md"
}

deliver() {
  recall
  summarize >/dev/null
  local kept title repo
  kept=$(git -C "$PROJECT" rev-list --count "$BASE..$BRANCH")
  title=$(node "$box/profile.mjs" title "$PROFILE" "$run_dir/public/summary.json")
  printf '%s\n' "$title" >"$run_dir/public/pr-title.txt"
  repo=$(git -C "$PROJECT" remote get-url origin | sed -E 's#^https://github.com/##; s#^git@github.com:##; s#\.git$##')
  if [ "$kept" -eq 0 ]; then
    say "no kept change; nothing to push"
    echo "none: no change was kept" >"$run_dir/public/pr.txt"
    comment
  elif [ "${AUTORESEARCH_NO_PUSH:-}" = 1 ]; then
    say "dry run: would push $BRANCH ($kept kept commits) and open a pull request against $BASE"
    echo "dry run: $kept kept commits on $BRANCH, not pushed" >"$run_dir/public/pr.txt"
    comment
  elif [ -n "${AUTORESEARCH_GH_TOKEN:-}" ]; then
    GIT_ASKPASS="$box/askpass.sh" GIT_TERMINAL_PROMPT=0 git -C "$PROJECT" push --quiet origin "$BRANCH"
    # A pull request only: the box never merges. A person reviews and merges it.
    GH_TOKEN=$AUTORESEARCH_GH_TOKEN gh pr create --repo "$repo" --base "$BASE" --head "$BRANCH" \
      --title "$title" --body-file "$run_dir/public/summary.md" | tee "$run_dir/public/pr.txt"
    comment "$(cat "$run_dir/public/pr.txt")"
  else
    # The session pushes with its own GitHub access, such as a Claude cloud session's.
    cat <<EOF
$kept kept commits are on $BRANCH in $PROJECT. With your GitHub access:
  1. git -C "$PROJECT" push origin $BRANCH
  2. open a pull request on $repo from $BRANCH into $BASE, titled as in $run_dir/public/pr-title.txt,
     with $run_dir/public/summary.md as its description. Never merge it.
  3. autoresearch-box/run.sh comment <the pull request's address>
EOF
  fi
}

comment() {
  recall
  [ -f "$run_dir/public/summary.md" ] || summarize >/dev/null
  local url=${1:-} note=$run_dir/public/bead-comment.md
  {
    cat "$run_dir/public/summary.md"
    echo
    if [ -n "$url" ]; then echo "Pull request: $url"; else echo "No pull request: $(cat "$run_dir/public/pr.txt" 2>/dev/null || echo "none was opened")."; fi
  } >"$note"
  if [ "$BEAD" = local ]; then
    say "the brief came from a file, not over the tailnet: hand $note back with the bead, as your final report"
  else
    with_tailnet bash "$box/bead.sh" comment "$BEAD" "$note"
  fi
}

command=${1:-}
[ $# -eq 0 ] || shift
case "$command" in
  hello) hello ;;
  prepare) prepare ;;
  project) project ;;
  experiment) experiment "$@" ;;
  deliver) deliver ;;
  comment) comment "$@" ;;
  *) echo "usage: run.sh hello|prepare|project|experiment|deliver|comment" >&2; exit 2 ;;
esac
