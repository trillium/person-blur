#!/bin/bash
# The Studio bench's judge of one autoresearch try (.github/workflows/studio-bench.yml, "try" input).
# It runs from main's checkout, and the try's own code runs in .github/studio-try.sb, where that checkout
# and the runner's temporary folder are read-only: a try cannot change its own judge. The try is only
# built and measured, by main's harness (scripts/build-ref.sh with HARNESS), and what it measures is
# written in a scratch folder that this script copies from afterwards.
#
#   TRY=<commit> BASE=<commit> scripts/studio-try.sh        from the person-blur folder
#
# Leaves in results/ what scripts/studio-verdict.mjs turns into the verdict: failed.txt ("<check>: <detail>")
# when a check on the try failed, unchanged.txt when nothing the bench builds differs from BASE, and
# otherwise ab.json from scripts/bench-ab.mjs (the try and BASE counted in turn). A failed check is
# a result, so the script ends 0, an id that is not a commit included; it ends 2 only when an id is not
# 40 hex characters, which has no verdict.
# Needs from the workflow: CACHE, USER_HOME, RUNNER_TEMP, GITHUB_WORKSPACE.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
harness=$PWD
hex='^[0-9a-f]{40}$'
[[ ${TRY:-} =~ $hex && ${BASE:-} =~ $hex ]] || { echo "try and base must be full commit ids" >&2; exit 2; }

fail() { # fail <check> <detail>
  # Not echoed: the detail holds the try's own output, and the runner turns a "::notice::" line
  # anywhere in the log into an annotation, which the loop reads as a verdict. studio-verdict.mjs
  # prints it escaped.
  printf '%s: %s\n' "$1" "$2" > results/failed.txt
  echo "The try failed its $1 check, so it was not timed: $2" > results/change.md
  exit 0
}
# The folder the try's code writes, besides the cache and the two Core ML places named in studio-try.sb; its
# home and temporary folders are in it.
scratch=$(mktemp -d "$RUNNER_TEMP/try.XXXXXX")
mkdir "$scratch/home" "$scratch/tmp" "$scratch/floor" "$scratch/ab"
sandboxed() {
  HOME=$scratch/home TMPDIR=$scratch/tmp sandbox-exec -f "$GITHUB_WORKSPACE/.github/studio-try.sb" \
    -D USER_HOME="$USER_HOME" -D WORKSPACE="$GITHUB_WORKSPACE" -D TEMP="$RUNNER_TEMP" -D CACHE="$CACHE" \
    -D SCRATCH="$scratch" "$@"
}

git cat-file -e "$TRY^{commit}" 2>/dev/null || fail input "the try is not in the repository"
git cat-file -e "$BASE^{commit}" 2>/dev/null || fail input "the base is not in the repository"
[ -n "$(git branch -r --contains "$TRY" --list 'origin/autoresearch/*')" ] || fail input "the try is on no autoresearch/ branch"
git merge-base --is-ancestor "$BASE" "$TRY" || fail input "the base is not the try or one of its ancestors"

# Only the files a tuning target may change, as the loop's own tool holds it to; checked against
# where the try left main, so that an earlier kept commit cannot hide a file.
left=$(git merge-base origin/main "$TRY") || fail input "the try shares no history with main"
allowed=$(jq -r '.[].files[] | "person-blur/" + .' tuning/targets.json | sort -u)
outside=$(git diff --no-renames --name-only "$left" "$TRY" | sort -u | comm -23 - <(printf '%s\n' "$allowed") | paste -sd' ' -)
[ -z "$outside" ] || fail files "files outside tuning/targets.json differ: $outside"

if git diff --quiet "$BASE" "$TRY" -- src Cargo.toml Cargo.lock assets variants.toml; then
  echo "Nothing that the bench builds or plays differs from $BASE, so there is no change to time." > results/change.md
  : > results/unchanged.txt
  exit 0
fi

started=$SECONDS
# The try's own tree, built by main's harness; the tests and the floor run on it, and bench-ab.mjs
# then builds it again in the same folder, which compiles only person-blur.
tree=$CACHE/ab/head
HARNESS=$harness sandboxed scripts/build-ref.sh "$TRY" "$tree" 2> results/build.log \
  || fail build "the try does not build: $(tail -n 5 results/build.log | paste -sd' ' -)"
if ! (cd "$tree" && CARGO_TARGET_DIR="$tree/target" sandboxed cargo test --release --locked -q) > results/tests.log 2>&1; then
  fail tests "cargo test --release failed: $(grep -E '^(test .*FAILED|failures:|error)' results/tests.log | head -n 5 | paste -sd' ' -)"
fi

# The output floor of scripts/autoresearch-bench.sh, from the same bench readings (tuning/measure.sh).
FLICKER_MAX=${FLICKER_MAX:-5.02}
QUALITY_MAX=${QUALITY_MAX:-0.011}
floor=$scratch/floor
(cd "$tree" && sandboxed target/release/person-blur-bench --clip assets/speaker-720p30.mp4 \
  --variants "$harness/tuning/candidate.toml" --out "$floor" --repeat 3 --idle-seconds 2 \
  --snapshots 30,150,300,450,570 --metrics) > results/floor.log 2> results/floor.err \
  || fail floor "the bench did not run on the try: $(tail -n 3 results/floor.err | paste -sd' ' -)"
reading() { sed -n "s/^METRIC $1=//p" results/floor.log; }
flicker=$(reading mask_flicker_pct)
quality=$(reading quality_loss)
[ -n "$flicker" ] && [ -n "$quality" ] || fail floor "the bench printed no mask_flicker_pct or quality_loss"
awk -v v="$flicker" -v m="$FLICKER_MAX" 'BEGIN { exit !(v > m) }' && fail floor "mask_flicker_pct $flicker is above $FLICKER_MAX"
awk -v v="$quality" -v m="$QUALITY_MAX" 'BEGIN { exit !(v > m) }' && fail floor "quality_loss $quality is above $QUALITY_MAX"

if sandboxed node scripts/bench-ab.mjs --base "$BASE" --head "$TRY" --out "$scratch/ab" --only baseline --frames 150 --minutes 8 --work "$CACHE/ab" > results/ab.log 2>&1; then
  cp "$scratch/ab/ab.json" "$scratch/ab/ab.md" results/
  { echo "Timed in turn with $BASE in $(( (SECONDS - started + 30) / 60 )) min (tests and floor included): flicker $flicker, quality loss $quality."; echo; cat results/ab.md; } > results/change.md
else
  echo "The in-turn timing did not finish." > results/change.md
fi
