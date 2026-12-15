#!/usr/bin/env node
// The box's experiment tool, for a project whose profile names no tool of its own. The agent
// session calls it through `run.sh experiment`, once per idea:
//
//   node experiment.mjs <profile.json> <workdir> run --description "what changed" [--hypothesis "why"]
//   node experiment.mjs <profile.json> <workdir> status
//
// `run` measures the code on disk with .auto/measure.sh. The session's first experiment measures
// the unchanged code as its baseline. After it a change is kept, and committed, only when the
// profile's metric beats the best kept reading by keep_margin_pct (default 0.5%) and the profile's
// checks pass; anything else is reverted. Every experiment is logged to .auto/log.jsonl in
// pi-autoresearch 2.4.0's format, the format person-blur's own runners write, which summary.mjs reads.
//
// What it holds whatever the agent does:
// - Only files in the profile's scope may differ from the last commit (every file of workdir when
//   it names none); never the bench, the session document, the profile or anything outside workdir.
// - At most AUTORESEARCH_MAX_EXPERIMENTS experiments (default 30) are logged, and none starts after
//   AUTORESEARCH_DEADLINE (epoch seconds).
// - It commits on the current branch only, and never pushes or merges.
//
// Exit status: 0 when the command ran (a discard or a crash is a result), 2 for a usage error, 3
// when the command was refused; the message says why, written for the agent.
import { execFileSync, spawnSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const DEFAULT_MAX_EXPERIMENTS = 30;
export const DEFAULT_KEEP_MARGIN_PCT = 0.5;
export const DEFAULT_TIMEOUT_SECONDS = 3600;

function jsonLines(text) {
  const out = [];
  for (const line of text.split("\n")) {
    if (line.trim() === "") continue;
    try {
      const value = JSON.parse(line);
      if (value !== null && typeof value === "object" && !Array.isArray(value)) out.push(value);
    } catch {
      // A line cut short by a run that was killed while writing it.
    }
  }
  return out;
}

/** The experiment lines of a pi-autoresearch log: every line with a status, hooks aside. */
export function experiments(logPath) {
  if (!existsSync(logPath)) return [];
  return jsonLines(readFileSync(logPath, "utf8")).filter((e) => typeof e.status === "string" && e.type !== "hook");
}

/** METRIC name=value lines of the bench's output. */
export function parseMetrics(stdout) {
  const out = {};
  for (const line of stdout.split("\n")) {
    const m = /^METRIC ([A-Za-z0-9_.]+)=(-?[0-9.]+(?:e-?[0-9]+)?)\s*$/.exec(line);
    if (m) out[m[1]] = Number(m[2]);
  }
  return out;
}

/** Keep or discard a reading against the best kept one, by the profile's margin and direction. */
export function decide(value, best, direction, marginPct) {
  if (best === undefined) return { status: "keep" };
  const ratio = direction === "higher" ? value / best : best / value;
  const gainPct = (ratio - 1) * 100;
  if (ratio >= 1 + marginPct / 100 - 1e-12) return { status: "keep", gainPct };
  return { status: "discard", gainPct, reason: `gain ${gainPct >= 0 ? "+" : ""}${gainPct.toFixed(2)}% is below the keep margin of ${marginPct}%` };
}

/** Whether a path (relative to workdir) is one the agent may change. */
export function editable(file, profile) {
  const fixed = [profile.bench, profile.session, "autoresearch-box.json"].filter(Boolean);
  if (fixed.includes(file) || file === ".auto" || file.startsWith(".auto/")) return false;
  if (!profile.scope?.length) return true;
  return profile.scope.some((s) => {
    const dir = s.replace(/\/+$/, "");
    return file === dir || file.startsWith(`${dir}/`);
  });
}

function refuse(message) {
  console.log(`REFUSED: ${message}`);
  process.exit(3);
}

/** Files that differ from the last commit, relative to workdir; outside lists those beyond it. */
function changes(workdir) {
  const git = (...args) => execFileSync("git", ["-C", workdir, ...args], { encoding: "utf8" });
  const prefix = git("rev-parse", "--show-prefix").trim();
  const raw = git("status", "--porcelain=v1", "-z", "--untracked-files=all");
  const fields = raw.split("\0").filter(Boolean);
  const files = [];
  const outside = [];
  for (let i = 0; i < fields.length; i++) {
    const code = fields[i].slice(0, 2);
    const path = fields[i].slice(3);
    // A rename's entry is followed by its source path.
    if (code[0] === "R" || code[0] === "C") i++;
    if (!path.startsWith(prefix)) outside.push(path);
    else if (!path.slice(prefix.length).startsWith(".auto/")) files.push(path.slice(prefix.length));
  }
  return { files, outside };
}

function revert(workdir) {
  // Back to the last commit, inside workdir: tracked files restored, new files removed. The run's
  // log and measure script in .auto/ are untracked too, so clean must skip them by name.
  execFileSync("git", ["-C", workdir, "checkout", "HEAD", "--", "."], { stdio: "ignore" });
  execFileSync("git", ["-C", workdir, "clean", "-fdq", "-e", ".auto/", "--", "."], { stdio: "ignore" });
}

function settings(profile, env) {
  const max = Number(env.AUTORESEARCH_MAX_EXPERIMENTS || DEFAULT_MAX_EXPERIMENTS);
  const deadline = env.AUTORESEARCH_DEADLINE ? Number(env.AUTORESEARCH_DEADLINE) : undefined;
  return {
    max: Number.isInteger(max) && max > 0 ? max : DEFAULT_MAX_EXPERIMENTS,
    deadline: Number.isFinite(deadline) ? deadline : undefined,
    margin: profile.keep_margin_pct ?? DEFAULT_KEEP_MARGIN_PCT,
    timeout: (profile.timeout_seconds ?? DEFAULT_TIMEOUT_SECONDS) * 1000,
  };
}

function bestKept(entries, direction) {
  const kept = entries.filter((e) => e.status === "keep" && typeof e.metric === "number").map((e) => e.metric);
  if (kept.length === 0) return undefined;
  return direction === "higher" ? Math.max(...kept) : Math.min(...kept);
}

function run(profile, workdir, description, hypothesis) {
  const auto = join(workdir, ".auto");
  const log = join(auto, "log.jsonl");
  mkdirSync(auto, { recursive: true });
  const { max, deadline, margin, timeout } = settings(profile, process.env);
  const before = experiments(log);
  if (before.length >= max) refuse(`This run has logged ${before.length} experiments, its cap of ${max}. Stop experimenting and deliver.`);
  if (deadline !== undefined && Date.now() / 1000 >= deadline) refuse("The run's deadline has passed. Stop experimenting and deliver.");

  const { files, outside } = changes(workdir);
  if (outside.length) refuse(`These files outside the project's folder differ from the last commit: ${outside.join(", ")}. Undo them first.`);
  const fixed = files.filter((f) => !editable(f, profile));
  if (fixed.length) {
    const scope = profile.scope?.length ? `only ${profile.scope.join(", ")}` : "any file but the bench, the session document and the profile";
    refuse(`These files may not change in this run: ${fixed.join(", ")}. You may change ${scope}. Undo them first.`);
  }
  const baseline = before.some((e) => e.status === "keep");
  if (!baseline && files.length) {
    refuse(`The first experiment measures the unchanged code as the baseline, and these files differ from the last commit: ${files.join(", ")}. Undo them, then run it again.`);
  }
  if (baseline && !files.length) refuse("Nothing differs from the last kept commit, so this would measure the same code again. Change a file first.");

  const metric = profile.metric;
  if (!jsonLines(existsSync(log) ? readFileSync(log, "utf8") : "").some((e) => e.type === "config")) {
    const config = { type: "config", name: profile.goal, metricName: metric.name, metricUnit: "", bestDirection: metric.direction, maxIterations: max };
    appendFileSync(log, `${JSON.stringify(config)}\n`);
  }

  const startedAt = Date.now();
  let status;
  let reason;
  let metrics = {};
  let value;
  let tail = "";
  for (const step of profile.checks ?? []) {
    const check = spawnSync("bash", ["-c", step], { cwd: workdir, encoding: "utf8", timeout, maxBuffer: 1 << 26 });
    if (check.status !== 0) {
      status = "checks_failed";
      reason = `check failed: ${step}`;
      tail = `${check.stdout ?? ""}${check.stderr ?? ""}`.trim().split("\n").slice(-30).join("\n");
      break;
    }
  }
  if (!status) {
    const bench = spawnSync(join(auto, "measure.sh"), [], { cwd: workdir, encoding: "utf8", timeout, maxBuffer: 1 << 26 });
    metrics = parseMetrics(bench.stdout ?? "");
    value = metrics[metric.name];
    if (bench.status !== 0 || typeof value !== "number") {
      status = "crash";
      reason = bench.error ? `the bench did not finish: ${bench.error.code ?? bench.error.message}` : `the bench exited ${bench.status ?? bench.signal} without ${metric.name}`;
      tail = `${bench.stderr ?? ""}`.trim().split("\n").slice(-30).join("\n");
    } else {
      const decision = decide(value, baseline ? bestKept(before, metric.direction) : undefined, metric.direction, margin);
      status = decision.status;
      reason = decision.reason;
      metrics.gain_pct = decision.gainPct;
    }
  }
  const endedAt = Date.now();
  const best = bestKept(before, metric.direction);
  const runNumber = Math.max(0, ...before.map((e) => (typeof e.run === "number" ? e.run : 0))) + 1;
  const git = (...args) => execFileSync("git", ["-C", workdir, ...args], { encoding: "utf8" }).trim();
  if (status === "keep" && baseline) {
    git("add", "-A", "--", ...files);
    git("commit", "-q", "-m", `autoresearch #${runNumber}: ${description}`, "-m", `${metric.name} ${value} (best kept before: ${best}). Kept by the autoresearch box.`);
  } else if (status !== "keep") {
    revert(workdir);
  }
  const { [metric.name]: _primary, gain_pct: _gain, ...others } = metrics;
  const asi = {};
  if (hypothesis) asi.hypothesis = hypothesis;
  if (reason) asi[status === "discard" ? "discard_reason" : "rollback_reason"] = reason;
  const entry = {
    run: runNumber,
    commit: git("rev-parse", "--short", "HEAD"),
    metric: typeof value === "number" && status !== "crash" ? value : 0,
    metrics: status === "crash" ? {} : others,
    status,
    description,
    timestamp: endedAt,
    segment: 0,
    confidence: null,
    asi,
    timing: { runSeconds: Math.round(endedAt - startedAt) / 1000 },
    metricName: metric.name,
    metricUnit: "",
    direction: metric.direction,
    runner: "autoresearch-box",
  };
  appendFileSync(log, `${JSON.stringify(entry)}\n`);

  const left = max - before.length - 1;
  if (status === "keep" && !baseline) console.log(`BASELINE #${runNumber}: ${metric.name} ${value}. Next: change one thing, then run an experiment.`);
  else if (status === "keep") console.log(`KEEP #${runNumber}: ${metric.name} ${value}, ${metrics.gain_pct.toFixed(2)}% better than the best kept ${best}. Committed as ${entry.commit}.`);
  else if (status === "discard") console.log(`DISCARD #${runNumber}: ${metric.name} ${value} against the best kept ${best}: ${reason}. The change was reverted.`);
  else console.log(`${status === "crash" ? "CRASH" : "CHECKS FAILED"} #${runNumber}: ${reason}. The change was reverted.\n${tail}`);
  console.log(`${left} experiments left in this run.`);
}

function status(profile, workdir) {
  const entries = experiments(join(workdir, ".auto", "log.jsonl"));
  const { max, deadline } = settings(profile, process.env);
  const baseline = entries.find((e) => e.status === "keep");
  const counts = new Map();
  for (const e of entries) counts.set(e.status, (counts.get(e.status) ?? 0) + 1);
  console.log(`goal: ${profile.goal}`);
  console.log(`metric: ${profile.metric.name}, ${profile.metric.direction} is better; files you may change: ${profile.scope?.length ? profile.scope.join(", ") : "any file but the bench, the session document and the profile"}`);
  console.log(`baseline: ${baseline ? baseline.metric : "none yet (the first experiment measures the unchanged code)"}`);
  console.log(`best kept: ${bestKept(entries, profile.metric.direction) ?? "none"}`);
  console.log(`experiments logged: ${entries.length} (${[...counts].map(([k, v]) => `${v} ${k}`).join(", ") || "none"}); left: ${Math.max(0, max - entries.length)}`);
  if (deadline !== undefined) console.log(`minutes left before the deadline: ${Math.max(0, Math.floor((deadline - Date.now() / 1000) / 60))}`);
  for (const e of entries.slice(-30)) console.log(`  #${e.run} ${e.status} ${e.metric}: ${e.description}`);
}

function usage() {
  console.error('usage: experiment.mjs <profile.json> <workdir> run --description "what changed" [--hypothesis "why"]\n       experiment.mjs <profile.json> <workdir> status');
  process.exit(2);
}

function main(argv) {
  const [profilePath, workdir, command, ...rest] = argv;
  if (!profilePath || !workdir) usage();
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    if (!rest[i].startsWith("--") || rest[i + 1] === undefined) usage();
    opts[rest[i].slice(2)] = rest[i + 1];
  }
  const profile = JSON.parse(readFileSync(profilePath, "utf8"));
  if (command === "status" && rest.length === 0) status(profile, workdir);
  else if (command === "run" && opts.description?.trim()) run(profile, workdir, opts.description.trim(), opts.hypothesis?.trim() || undefined);
  else usage();
}

// node loads the script it runs by its real path, while argv[1] keeps the path as typed, such as
// through macOS's linked /var/folders temp folder; compare the two resolved.
if (process.argv[1] && realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1])) main(process.argv.slice(2));
