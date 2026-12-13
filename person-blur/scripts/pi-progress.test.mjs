// node --test scripts/pi-progress.test.mjs
//
// The night script's ask: under ultra-night, which stops a run after 30 minutes without output,
// pi's events print one line per tool start and end, per model turn end and per error; token
// deltas print nothing but a "model writing" line at most once a minute while they flow.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { linesFor, newState } from "./pi-progress.mjs";

// The .tsv fixtures are stdout of `pi -p --mode json` (pi 1.8.0), recorded live: each line is the
// ms since recording began, a tab, then one record. Local paths are replaced by /work.
function replay(name) {
  const state = newState(0);
  const printed = [];
  for (const line of readFileSync(new URL(`fixtures/${name}`, import.meta.url), "utf8").split("\n")) {
    if (line === "") continue;
    const tab = line.indexOf("\t");
    const ms = Number(line.slice(0, tab));
    for (const out of linesFor(state, line.slice(tab + 1), ms)) printed.push([ms, out]);
  }
  return printed;
}

test("a run on qwen3-coder:30b prints its tool starts and ends and turn ends, and nothing for its 112 token deltas", () => {
  // Two read calls, the second of a missing file, then an answer; every delta came within 5 s.
  assert.deepEqual(replay("pi-events-qwen3-coder.tsv"), [
    [2358, "tool read start: Cargo.toml"],
    [2363, "tool read end (ok, 3 ms)"],
    [
      2363,
      "turn end (toolUse, 2.0 s, 1535 tokens in, 53 out): I'll help you understand what this crate builds by reading the relevant files. First, let me read the Cargo.toml file t…",
    ],
    [3333, "tool read start: missing-notes.md"],
    [3334, "tool read end (error, 0 ms): ENOENT: no such file or directory, access '/work/person-blur/missing-notes.md'"],
    [3334, "turn end (toolUse, 971 ms, 1980 tokens in, 35 out): Now let me read the missing-notes.md file to get more context:"],
    [
      4376,
      "turn end (stop, 1.0 s, 2069 tokens in, 59 out): Based on the Cargo.toml file, this crate builds a person-aware background blur system that can work with either wgpu (G…",
    ],
  ]);
});

test("a model server that refuses connections prints each failed turn, each retry and the final error", () => {
  const refused = "Connection error.: bad port";
  assert.deepEqual(replay("pi-events-server-down.tsv"), [
    [215, `turn end (error, 14 ms): ${refused}`],
    [218, "retrying in 2.0 s (attempt 1 of 3)"],
    [2222, `turn end (error, 2 ms): ${refused}`],
    [2222, "retrying in 4.0 s (attempt 2 of 3)"],
    [6225, `turn end (error, 1 ms): ${refused}`],
    [6225, "retrying in 8.0 s (attempt 3 of 3)"],
    [14229, `turn end (error, 1 ms): ${refused}`],
    [14230, `error: gave up after 3 retries: ${refused}`],
  ]);
});

test("while the model streams for 200 s, 'model writing' prints once a minute has passed since the last line", () => {
  // pi against a stand-in model server that sends one "word " every 2 s for 200 s, as long as
  // qwen3-coder takes to write a large file. Of the 102 updates, the first to arrive 60 s after the
  // previous line prints: at 60286, 120341 and 180399 ms; the next would be due after 240399 ms.
  assert.deepEqual(replay("pi-events-slow-stream.tsv"), [
    [60286, "model writing"],
    [120341, "model writing"],
    [180399, "model writing"],
    [202421, `turn end (stop, 202 s, 100 tokens in, 100 out): ${"word ".repeat(23)}word…`],
  ]);
});

test("an experiment prints its start and its outcome, and nothing for its 80 progress updates", () => {
  // The baseline experiment of a night run on ultra, its tool_execution_* records as pi wrote them
  // (timing not recorded); /var/folders paths are replaced by /tmp.
  const state = newState(0);
  const records = readFileSync(new URL("fixtures/pi-events-experiment.jsonl", import.meta.url), "utf8").split("\n");
  assert.deepEqual(
    records.flatMap((record) => linesFor(state, record, 0)),
    ["tool experiment start: Baseline measurement", "tool experiment end (ok, 79.0 s): ✅ KEEP #1: Baseline measurement"],
  );
});
