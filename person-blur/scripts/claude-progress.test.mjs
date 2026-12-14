// node --test scripts/claude-progress.test.mjs
//
// PEB-21: under ultra-night, which stops a job after 30 minutes without output, a Claude run prints a
// line per session start, tool start and end, model text and run end; the run store reads its
// model, turns, tokens and cost from the same events. The event shapes are those of
// `claude -p --output-format stream-json --verbose` (Claude Code 2.1).
import assert from "node:assert/strict";
import { test } from "node:test";
import { linesFor, newState } from "./claude-progress.mjs";
import { summarizeClaude } from "./autoresearch-runs.mjs";

const events = [
  { type: "active_goal", value: null },
  { type: "system", subtype: "init", model: "claude-test", tools: ["Bash", "Read"] },
  {
    type: "assistant",
    message: { id: "m1", content: [{ type: "tool_use", id: "t1", name: "Bash", input: { command: "node scripts/claude-experiment.ts run --description \"Reuse the tensor\"" } }], usage: { input_tokens: 10, cache_read_input_tokens: 990, output_tokens: 40 } },
  },
  {
    type: "user",
    message: { content: [{ type: "tool_result", tool_use_id: "t1", content: "KEEP #2: instructions_m_per_frame 55.7, 0.71% below the best kept 56.1.\n9 left", is_error: false }] },
  },
  { type: "assistant", message: { id: "m2", content: [{ type: "tool_use", id: "t2", name: "Read", input: { file_path: "/w/src/segment.rs" } }], usage: { input_tokens: 5, output_tokens: 9 } } },
  { type: "user", message: { content: [{ type: "tool_result", tool_use_id: "t2", content: [{ type: "text", text: "fn main() {}" }] }] } },
  { type: "assistant", message: { id: "m3", content: [{ type: "tool_use", id: "t3", name: "Edit", input: { file_path: "/w/tests/model.rs" } }], usage: {} } },
  { type: "user", message: { content: [{ type: "tool_result", tool_use_id: "t3", content: "tests/model.rs is not a file you may edit now.", is_error: true }] } },
  { type: "assistant", message: { id: "m4", content: [{ type: "text", text: "One kept,\nnone left." }], usage: { input_tokens: 7, output_tokens: 3 } } },
  { type: "result", subtype: "success", is_error: false, num_turns: 4, total_cost_usd: 1.234, duration_ms: 95000, result: "One kept.", usage: { input_tokens: 100, cache_read_input_tokens: 900, cache_creation_input_tokens: 50, output_tokens: 70 } },
];

test("a Claude run prints its tool starts and ends, its words and its end, and nothing for other events", () => {
  const state = newState();
  const printed = events.flatMap((e, i) => linesFor(state, JSON.stringify(e), i * 1000));
  assert.deepEqual(printed, [
    "session start (model claude-test)",
    'tool Bash start: node scripts/claude-experiment.ts run --description "Reuse the tensor"',
    "tool Bash end (ok, 1.0 s): KEEP #2: instructions_m_per_frame 55.7, 0.71% below the best kept 56.1.",
    "tool Read start: /w/src/segment.rs",
    "tool Read end (ok, 1.0 s)",
    "tool Edit start: /w/tests/model.rs",
    "tool Edit end (error, 1.0 s): tests/model.rs is not a file you may edit now.",
    "model (7 tokens in, 3 out): One kept, none left.",
    "run end (success, 4 turns, $1.23, 95.0 s): One kept.",
  ]);
  assert.deepEqual(linesFor(state, "not json", 0), ["not json"]);
  assert.deepEqual(linesFor(state, JSON.stringify({ type: "result", subtype: "error_max_budget_usd", is_error: true, num_turns: 9 }), 0), [
    "run end (error_max_budget_usd, 9 turns)",
    "error: error_max_budget_usd",
  ]);
});

test("the run store reads model, turns, tokens and cost from the result, or turns and tokens of a stopped process", () => {
  const done = events.map((e) => JSON.stringify(e)).join("\n");
  const stopped = events.slice(0, 5).map((e) => JSON.stringify(e)).join("\n");
  assert.deepEqual(summarizeClaude([done, stopped]), {
    model: "claude/claude-test",
    thinking: [],
    turns: 4 + 2,
    tokensIn: 1050 + 1000 + 5,
    tokensOut: 70 + 40 + 9,
    costUsd: 1.234,
  });
});
