#!/usr/bin/env node
// A stand-in for `pi -p --mode json`, for the box's tests. It prints pi's JSON events (message_end
// with usage, tool_execution_start and _end) and writes a pi session file, and does what a worker
// does through pi-autoresearch, for real: runs .auto/measure.sh, logs each experiment to
// .auto/log.jsonl, commits a kept change and reverts a discarded one, and stops at
// .auto/config.json's maxIterations.
//
// A run with /box-wait-until-settled among its messages is a worker; any other is the planner.
//   STAND_IN_CALLS      appends one JSON line per run: its arguments and environment names
//   STAND_IN_PLAN       the planner's answer (default: a one-item plan)
//   STAND_IN_TURN_USD   the cost pi reports per model turn (default 0.01); 0 reports none
//   STAND_IN_EDITS      the worker's edits after the baseline, in order: sqrt, slower (default "sqrt slower")
//   STAND_IN_HANG=1     the worker keeps taking model turns after its edits, as a runaway loop would,
//                       for up to 400 turns, so a loop that fails to stop it fails the test instead
//                       of hanging it
import { execFileSync, spawnSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const args = process.argv.slice(2);
const flag = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : null);
const model = flag("--model");
const sessionDir = flag("--session-dir");
const worker = args.includes("/box-wait-until-settled");
if (process.env.STAND_IN_CALLS) {
  appendFileSync(process.env.STAND_IN_CALLS, JSON.stringify({ args, envNames: Object.keys(process.env).sort(), cwd: process.cwd() }) + "\n");
}
mkdirSync(sessionDir, { recursive: true });
const sessionFile = join(sessionDir, `${Date.now()}-${process.pid}.jsonl`);
const turnUsd = Number(process.env.STAND_IN_TURN_USD ?? "0.01");

const emit = (event) => process.stdout.write(JSON.stringify(event) + "\n");
function turn(text) {
  const message = {
    role: "assistant",
    model: model.replace(/^.*\//, ""),
    content: text ? [{ type: "text", text }] : [],
    usage: { input: 2000, output: 300, cacheRead: 0, cacheWrite: 0, cost: { total: turnUsd } },
  };
  emit({ type: "message_end", message });
  appendFileSync(sessionFile, JSON.stringify({ type: "message", message }) + "\n");
}

if (!worker) {
  turn(process.env.STAND_IN_PLAN ?? "1. In primes.py, test divisors only up to the square root of n.");
  process.exit(0);
}

const log = join(".auto", "log.jsonl");
const entries = () => (existsSync(log) ? readFileSync(log, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)).filter((e) => e.status) : []);
const cap = () => JSON.parse(readFileSync(join(".auto", "config.json"), "utf8")).maxIterations ?? Infinity;
function measure() {
  const out = spawnSync(".auto/measure.sh", { encoding: "utf8" });
  const metrics = {};
  for (const [, name, value] of out.stdout.matchAll(/^METRIC (\S+)=(\S+)$/gm)) metrics[name] = Number(value);
  return { ok: out.status === 0, metrics };
}
function experiment(description, metricName) {
  emit({ type: "tool_execution_start", toolName: "experiment", args: {} });
  const done = entries();
  const { ok, metrics } = measure();
  const metric = metrics[metricName];
  const best = Math.min(...done.filter((e) => e.status === "keep").map((e) => e.metric));
  let status = !ok ? "crash" : done.length === 0 || metric < best * 0.995 ? "keep" : "discard";
  let commit = null;
  const changed = execFileSync("git", ["status", "--porcelain", "--untracked-files=no"], { encoding: "utf8" }).trim();
  if (status === "keep" && changed) {
    execFileSync("git", ["commit", "-qam", description]);
    commit = execFileSync("git", ["rev-parse", "--short", "HEAD"], { encoding: "utf8" }).trim();
  } else if (status !== "keep") execFileSync("git", ["checkout", "--", "."]);
  const { [metricName]: _, ...secondary } = metrics;
  appendFileSync(log, JSON.stringify({ run: done.length + 1, commit, metric, metrics: secondary, status, description, timestamp: Date.now(), segment: 0 }) + "\n");
  emit({ type: "tool_execution_end", toolName: "experiment", isError: false });
  turn("");
}

const edits = {
  sqrt: ["Test divisors only up to the square root of n", (s) => s.replace("range(2, n))", "range(2, int(n ** 0.5) + 1))")],
  // Adds a fixed 3-million-step sum to every call: slower than any version of the loop above.
  slower: ["Precompute a running total first", (s) => s.replace("    count = 0\n", "    count = 0\n    sum(range(3_000_000))\n")],
};
const metricName = process.env.STAND_IN_METRIC ?? "primes_ms";
turn("Starting.");
if (entries().length === 0 && entries().length < cap()) experiment("Baseline", metricName);
for (const name of (process.env.STAND_IN_EDITS ?? "sqrt slower").split(" ").filter(Boolean)) {
  if (entries().length >= cap()) break;
  const [description, edit] = edits[name];
  writeFileSync("primes.py", edit(readFileSync("primes.py", "utf8")));
  experiment(description, metricName);
}
if (process.env.STAND_IN_HANG === "1") {
  let left = 400;
  const timer = setInterval(() => {
    turn("Still trying.");
    if (--left === 0) clearInterval(timer);
  }, 50);
} else {
  turn("Done with this round's experiments.");
}
