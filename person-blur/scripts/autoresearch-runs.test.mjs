// node --test scripts/autoresearch-runs.test.mjs
//
// The ask: a page that compares the autoresearch runs - model, effort, time, expense, experiments
// tried and kept, and the gain against the baseline - drawn from the runs' logs, so that a new run
// appears on it without hand edits.
//
// Fixtures in fixtures/runs/ are records of two real runs on an M1 Ultra with qwen3-coder:30b:
// night-log.jsonl is the first night's .auto/log.jsonl (59 experiments, three stretches) and
// night-progress.log the start of its night script output; day-log.jsonl and day-session-*.jsonl
// are a daytime run's log and pi session files, cut to the fields the page reads, with the session's
// local path replaced by /work.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, utimesSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { RUNNING_FOR_MS, summarizeLog, summarizeProgress, summarizeRun, summarizeSessions } from "./autoresearch-runs.mjs";

const fixture = (name) => readFileSync(new URL(`fixtures/runs/${name}`, import.meta.url), "utf8");
const script = fileURLToPath(new URL("autoresearch-runs.mjs", import.meta.url));

test("the first night: 59 experiments, two kept, from its 56.89 M baseline to 56.05 M", () => {
  const night = summarizeLog(fixture("night-log.jsonl"));
  assert.equal(night.tried, 59);
  assert.equal(night.kept, 2);
  assert.equal(night.discarded, 46);
  assert.equal(night.failed, 10);
  assert.equal(night.baseline, 56.89);
  assert.equal(night.best, 56.05);
  // (56.89 - 56.05) / 56.89
  assert.ok(Math.abs(night.gainPct - 1.4765) < 1e-4, `gain ${night.gainPct}`);
  assert.deepEqual(
    night.keptChanges.map((k) => k.metric),
    [56.35, 56.05],
  );
});

test("a run that kept only its baseline shows that baseline and no gain", () => {
  // Three baseline attempts failed before the fourth measured 56.35 M; nothing was kept after it.
  const day = summarizeLog(fixture("day-log.jsonl"));
  assert.deepEqual(
    { tried: day.tried, kept: day.kept, failed: day.failed, baseline: day.baseline, best: day.best, gainPct: day.gainPct },
    { tried: 4, kept: 0, failed: 3, baseline: 56.35, best: 56.35, gainPct: 0 },
  );
  assert.deepEqual(
    day.points.map((p) => p.status),
    ["crash", "crash", "crash", "baseline"],
  );
});

test("a run that resumes a session counts only its own experiments, against the best kept before it", () => {
  // The night's third stretch began at 02:47:33 PST, after 13 experiments; it measured no baseline
  // of its own, so its baseline is the first stretch's 56.89 M.
  const third = summarizeLog(fixture("night-log.jsonl"), Date.parse("2026-12-13T10:47:33Z"));
  assert.equal(third.tried, 59 - 13);
  assert.equal(third.baseline, 56.89);
  assert.equal(third.kept, 2);
  assert.ok(!third.points.some((p) => p.status === "baseline"));
});

test("model, thinking level, turns and tokens come from pi's session files", () => {
  const usage = summarizeSessions([fixture("day-session-1.jsonl"), fixture("day-session-2.jsonl")]);
  // Totals of the 81 assistant messages, summed with jq over the uncut session files.
  assert.deepEqual(usage, {
    model: "ollama-local/qwen3-coder:30b",
    thinking: ["off"],
    turns: 81,
    tokensIn: 1850140,
    tokensOut: 38226,
    costUsd: 0,
  });
});

test("a run without session files reads its turns and tokens from the night script's turn end lines", () => {
  // Four turn end lines: 4383 + 5590 + 5928 + 6079 tokens in, 58 + 151 + 57 + 37 out.
  assert.deepEqual(summarizeProgress(fixture("night-progress.log")), { turns: 4, tokensIn: 21980, tokensOut: 303 });
});

test("a recorded run appears on the page, running until its end is recorded", () => {
  const store = mkdtempSync(join(tmpdir(), "autoresearch-runs-"));
  try {
    const dir = join(store, "20261213-1012");
    const run = (...args) => execFileSync(process.execPath, [script, ...args], { encoding: "utf8" });
    const logPath = fileURLToPath(new URL("fixtures/runs/day-log.jsonl", import.meta.url));
    // As scripts/autoresearch-night.sh records it: the start, then the log after a pi run.
    run("record", dir, "--model", "ollama-local/qwen3-coder:30b", "--started", "1797185519");
    run("record", dir, "--log", logPath);
    // Its last sign of life is its last logged experiment: the files were last written then.
    const lastEntry = 1797188916620;
    for (const name of ["run.json", "log.jsonl"]) utimesSync(join(dir, name), lastEntry / 1000, lastEntry / 1000);
    assert.equal(summarizeRun(dir, lastEntry + 60_000).state, "running");
    assert.equal(summarizeRun(dir, lastEntry + RUNNING_FOR_MS + 600_000).state, "stopped");

    run("record", dir, "--log", logPath, "--ended", "1797190354");
    const page = readFileSync(run("page", store).trim(), "utf8");
    assert.equal(summarizeRun(dir).state, "finished");
    assert.match(page, /<meta name="viewport" content="width=device-width,initial-scale=1">/);
    assert.match(page, /4 logged: 1 baseline, 0 kept, 0 discarded, 3 failed/);
    assert.match(page, /qwen3-coder:30b \(local\)/);
  } finally {
    rmSync(store, { recursive: true, force: true });
  }
});
