#!/bin/bash
# The command of the ultra-night job: one pi-autoresearch session on ultra's local model.
# ultra-night runs it in person-blur/ with ULTRA_NIGHT_DEADLINE (epoch seconds) set; see
# tuning/ultra-night-job.json. Only ollama-local/qwen3-coder:30b is used: if the local server or
# the model is missing the run fails, it never falls back to another model.
#
# Experiments are logged to .auto/log.jsonl (pi-autoresearch 2.x), each as keep or discard.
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
git switch -c "autoresearch/$(date +%Y%m%d-%H%M)"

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
trap summary EXIT

pi -p --model "$MODEL" "/autoresearch Lower instructions_m_per_frame. Read .auto/prompt.md first; keep the quality floor in it. Run up to $MAX_EXPERIMENTS experiments, then stop."
