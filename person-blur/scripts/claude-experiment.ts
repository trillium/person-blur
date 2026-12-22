#!/usr/bin/env node
// The experiment tool of the Claude Code autoresearch loop: the one command the loop's model may run
// (tuning/claude-settings.json allows it and nothing else in Bash). It does for Claude what
// pi-autoresearch's `experiment` tool and .pi/extensions/autoresearch-session/ do for pi, and logs
// to the same .auto/log.jsonl, line for line in pi-autoresearch 2.4.0's format, so either runner can
// resume the other's session and scripts/autoresearch-runs.mjs reads both.
//
//   node scripts/claude-experiment.ts check
//       cargo check of the library and the bench, as pi's cargo_check. `run` refuses code that has
//       not passed it.
//   node scripts/claude-experiment.ts run --description "what changed" [--hypothesis "why"]
//       One experiment: scripts/autoresearch-bench.sh on the code on disk. The session's first
//       experiment measures the unchanged code as its baseline; after it a change is kept, and
//       committed, only when instructions_m_per_frame is at least 0.5% below the best kept reading
//       (best / new >= 1.005, autoresearch.md). Anything else is reverted, except an experiment the
//       bench could not measure: that one is refused, with the change left as it is.
//   node scripts/claude-experiment.ts status
//       The baseline, the best kept reading, the experiments logged and how many are left.
//   node scripts/claude-experiment.ts studio run --description "what changed" [--hypothesis "why"]
//   node scripts/claude-experiment.ts studio wait
//       Studio mode, for a box that does not measure (PERSON_BLUR_STUDIO is set, which makes `run` refuse):
//       the one agent commits its change as a try, pushes it to the run's try branch
//       (autoresearch/<run branch>-try) and asks GitHub Actions for Studio bench (.github/workflows/studio-bench.yml,
//       inputs quick, base = the last kept commit and try), which tests and counts it on the self-hosted Mac Studio.
//       The workflow is dispatched on main, or on PERSON_BLUR_STUDIO_REF before main has the `try` input. The tool
//       waits for the run in stretches under 10 minutes (`studio wait` goes on), reads the verdict from the run's
//       notice annotation and keeps or discards: KEEP pushes the run branch, DISCARD and FAILED return to the last
//       kept commit. A run still queued 20 minutes after it was dispatched is cancelled and the session stops; one
//       running past 45 minutes is cancelled and read as NOT MEASURED. NOT MEASURED, a cancelled run and a missing
//       verdict are never a discard: the try is asked for once more, then the session stops with the run branch
//       back at the last kept commit. The first run sends the unchanged code, which must read DISCARD.
//
// Guardrails it holds by itself, whatever the model or the hook does:
// - Only the files of this run's target (PERSON_BLUR_TARGET, tuning/targets.json; every target's
//   files when none is named) may differ from the last commit, .auto/ aside.
// - The quality floor is the bench's: it prints no metric when the floor breaks, which is a crash.
// - At most MAX_EXPERIMENTS experiments are logged (default .auto/config.json's maxIterations, else
//   100), and none starts after AUTORESEARCH_DEADLINE or ULTRA_NIGHT_DEADLINE (epoch seconds).
// - It commits on the current branch only, never merges. It pushes only in Studio mode: the run branch
//   (autoresearch/...) on a KEEP and its try branch.
//
// Exit status: 0 when the command ran (a discard and a crash are results, not failures), 2 for a
// usage error, 3 when the command was refused; the message says why, written for the model.
import { execFileSync, spawnSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { editableFiles, parseTargets, srcFingerprint } from "../.pi/extensions/autoresearch-session/guard.ts";
import { SESSION_SETUP, changedFiles, hasBaseline } from "../.pi/extensions/autoresearch-session/session.ts";

const PROJECT = join(dirname(fileURLToPath(import.meta.url)), "..");
const AUTO = join(PROJECT, ".auto");
const LOG = join(AUTO, "log.jsonl");
const CHECKED = join(AUTO, "claude-checked");
const BENCH = join(PROJECT, "scripts", "autoresearch-bench.sh");
/** The bench's status for a machine that could not run it (NOT_MEASURED in scripts/resource-guard.sh). */
const NOT_MEASURED = 75;

const PRIMARY = SESSION_SETUP.objectives[0];
const MIN_DELTA_PERCENT = PRIMARY.min_delta_percent;

type Entry = Record<string, unknown>;

function jsonLines(text: string): Entry[] {
  const out: Entry[] = [];
  for (const line of text.split("\n")) {
    if (line.trim() === "") continue;
    try {
      const value: unknown = JSON.parse(line);
      if (value !== null && typeof value === "object" && !Array.isArray(value)) out.push(value as Entry);
    } catch {
      // A line cut short by a run that was killed while writing it.
    }
  }
  return out;
}

const readLog = () => (existsSync(LOG) ? readFileSync(LOG, "utf8") : "");

/** The experiment lines of the log: every line with a run number and a status. */
export function runs(logText: string): Entry[] {
  return jsonLines(logText).filter((e) => typeof e.run === "number" && typeof e.status === "string");
}

/**
 * The segment the next experiment belongs to, as pi-autoresearch 2.4.0 numbers them: a config line
 * after a logged run starts a new one unless it says resetBaseline false.
 */
export function currentSegment(logText: string): number {
  let segment = 0;
  let anyRun = false;
  for (const entry of jsonLines(logText)) {
    if (entry.type === "config") {
      if (entry.resetBaseline !== false && anyRun) segment += 1;
    } else if (typeof entry.run === "number") {
      anyRun = true;
      if (typeof entry.segment === "number") segment = entry.segment;
    }
  }
  return segment;
}

/** The best kept reading of the current segment, or undefined before its baseline. */
export function bestKept(logText: string): number | undefined {
  const segment = currentSegment(logText);
  const kept = runs(logText)
    .filter((e) => (e.segment ?? 0) === segment && e.status === "keep" && typeof e.metric === "number")
    .map((e) => e.metric as number);
  return kept.length > 0 ? Math.min(...kept) : undefined;
}

/** pi-autoresearch's config line for SESSION_SETUP, the first line of a session's log. */
export function configLine(maxIterations: number): Entry {
  return {
    type: "config",
    name: SESSION_SETUP.name,
    metricName: PRIMARY.name,
    metricUnit: PRIMARY.unit,
    bestDirection: PRIMARY.direction,
    selectionStrategy: SESSION_SETUP.strategy,
    maxRegressionPercent: null,
    maxIterations,
    experimentTimeGoalSeconds: 240,
    objectives: SESSION_SETUP.objectives.map((o) => ({
      name: o.name,
      unit: o.unit,
      direction: o.direction,
      weight: "weight" in o ? o.weight : 1,
      ...("min_delta_percent" in o ? { minDeltaPercent: o.min_delta_percent } : {}),
    })),
  };
}

/** METRIC name=value lines of the bench's stdout. */
export function parseMetrics(stdout: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const line of stdout.split("\n")) {
    const m = /^METRIC ([A-Za-z0-9_]+)=(-?[0-9.]+(?:e-?[0-9]+)?)\s*$/.exec(line);
    if (m) out[m[1]] = Number(m[2]);
  }
  return out;
}

/** Keep or discard a reading against the best kept one: the session's 0.5% margin. */
export function decide(metric: number, best: number | undefined): { status: "keep" | "discard"; reason?: string; gainPct?: number } {
  if (best === undefined) return { status: "keep" };
  const gainPct = (best / metric - 1) * 100;
  if (best / metric >= 1 + MIN_DELTA_PERCENT / 100 - 1e-12) return { status: "keep", gainPct };
  const sign = gainPct >= 0 ? "+" : "";
  return {
    status: "discard",
    gainPct,
    reason: `gain ${sign}${gainPct.toFixed(2)}% below min_delta_percent (${MIN_DELTA_PERCENT.toFixed(2)}%)`,
  };
}

function maxExperiments(): number {
  const fromEnv = Number(process.env.MAX_EXPERIMENTS);
  if (Number.isInteger(fromEnv) && fromEnv > 0) return fromEnv;
  try {
    const config = JSON.parse(readFileSync(join(AUTO, "config.json"), "utf8"));
    if (Number.isInteger(config.maxIterations) && config.maxIterations > 0) return config.maxIterations;
  } catch {
    // No config: the default below.
  }
  return 100;
}

function deadline(): number | undefined {
  for (const name of ["AUTORESEARCH_DEADLINE", "ULTRA_NIGHT_DEADLINE"]) {
    const value = Number(process.env[name]);
    if (process.env[name] && Number.isFinite(value)) return value;
  }
  return undefined;
}

function editable(): string[] {
  const targets = parseTargets(readFileSync(join(PROJECT, "tuning", "targets.json"), "utf8"));
  const files = editableFiles(targets, process.env.PERSON_BLUR_TARGET);
  if (!files) refuse(`Unknown target ${process.env.PERSON_BLUR_TARGET} (tuning/targets.json).`);
  return files;
}

function refuse(message: string): never {
  console.log(`REFUSED: ${message}`);
  process.exit(3);
}

const git = (...args: string[]) => execFileSync("git", args, { cwd: PROJECT, encoding: "utf8" }).trim();

/** Why the working tree may not be measured: a change outside this run's files. */
export function outsideRefusal(changes: { edited: readonly string[]; added: readonly string[] }, allowed: readonly string[]): string | undefined {
  const outside = [...changes.edited, ...changes.added].filter((file) => !allowed.includes(file));
  if (outside.length === 0) return undefined;
  return (
    `These files differ from the last commit but are not files you may edit in this run: ${outside.join(", ")}. ` +
    `You may edit only: ${allowed.join(", ")}. Undo the others before you run an experiment.`
  );
}

function check(): void {
  mkdirSync(AUTO, { recursive: true });
  const before = srcFingerprint(PROJECT);
  const result = spawnSync(
    "cargo",
    ["check", "--release", "--lib", "--bin", "person-blur-bench", "-j", "4", "--message-format", "short", "-q"],
    { cwd: PROJECT, encoding: "utf8", timeout: 300_000, maxBuffer: 1 << 24 },
  );
  if (result.status === 0) {
    writeFileSync(CHECKED, `${before}\n`);
    console.log("cargo check passed. Run the experiment next.");
    return;
  }
  rmSync(CHECKED, { force: true });
  const output = `${result.stdout ?? ""}${result.stderr ?? ""}`.trim() || String(result.error ?? "");
  console.log(`cargo check failed:\n${output.split("\n").slice(0, 40).join("\n")}`);
  process.exitCode = 1;
}

function revert(allowed: readonly string[]): void {
  // Back to the last commit: the tracked files this run may edit, and new files among them.
  const { edited, added } = changedFiles(PROJECT);
  const restore = edited.filter((file) => allowed.includes(file));
  if (restore.length > 0) git("checkout", "HEAD", "--", ...restore);
  for (const file of added.filter((f) => allowed.includes(f))) rmSync(join(PROJECT, file), { force: true });
}

function run(description: string, hypothesis: string | undefined): void {
  if (process.env.PERSON_BLUR_STUDIO) {
    refuse("This box does not measure: the Studio does. Use `node scripts/claude-experiment.ts studio run --description \"...\"` instead.");
  }
  mkdirSync(AUTO, { recursive: true });
  const logText = readLog();
  const max = maxExperiments();
  const logged = runs(logText).length;
  if (logged >= max) refuse(`The session has logged ${logged} experiments, its cap of ${max}. Stop now: end your turn.`);
  const until = deadline();
  if (until !== undefined && Date.now() / 1000 >= until) refuse("The run's deadline has passed. Stop now: end your turn.");

  const allowed = editable();
  const changes = changedFiles(PROJECT);
  const outside = outsideRefusal(changes, allowed);
  if (outside) refuse(outside);

  const baseline = hasBaseline(logText);
  if (!baseline) {
    const changed = [...changes.edited, ...changes.added];
    if (changed.length > 0) {
      refuse(
        `The session has no baseline yet, and its first experiment must measure the unchanged code. These files differ from the last commit: ${changed.join(", ")}. ` +
          "Undo them, then run the experiment again.",
      );
    }
  } else if (!changes.edited.some((file) => file.startsWith("src/"))) {
    refuse(
      "No committed file under src/ differs from the last kept commit, so this would measure the same code again. " +
        "A new file changes nothing until a file the build already uses refers to it, such as a mod line in src/lib.rs. " +
        "Change one file you may edit first, then run cargo check, then the experiment.",
    );
  }
  const checked = existsSync(CHECKED) ? readFileSync(CHECKED, "utf8").trim() : undefined;
  if (checked !== srcFingerprint(PROJECT)) {
    refuse("The code on disk has not passed cargo check. Run `node scripts/claude-experiment.ts check` first and fix what it reports.");
  }

  if (logText === "" || !jsonLines(logText).some((e) => e.type === "config")) {
    appendFileSync(LOG, `${JSON.stringify(configLine(max))}\n`);
  }

  const lastMs = Math.max(0, ...jsonLines(readLog()).map((e) => (typeof e.timestamp === "number" ? e.timestamp : 0)));
  const startedAt = Date.now();
  const bench = spawnSync(BENCH, [], {
    cwd: PROJECT,
    encoding: "utf8",
    maxBuffer: 1 << 26,
    env: { ...process.env, AUTORESEARCH_LOG: LOG },
  });
  if (bench.status === NOT_MEASURED) {
    const reason = (bench.stderr ?? "").trim().split("\n").at(-1);
    refuse(`This machine could not run the experiment (${reason}). Nothing was logged and your change is still on disk: run the same experiment again.`);
  }
  const endedAt = Date.now();
  const metrics = parseMetrics(bench.stdout ?? "");
  const metric = metrics[PRIMARY.name];
  const ok = bench.status === 0 && typeof metric === "number";

  const best = bestKept(readLog());
  const decision = ok ? decide(metric, baseline ? best : undefined) : undefined;
  const status = decision?.status ?? "crash";
  const segment = currentSegment(readLog());
  const runNumber = Math.max(0, ...runs(readLog()).map((e) => e.run as number)) + 1;

  let commit = git("rev-parse", "--short", "HEAD");
  if (status === "keep" && baseline) {
    const files = [...new Set([...changedFiles(PROJECT).edited, ...changedFiles(PROJECT).added])].filter((f) => allowed.includes(f));
    git("add", "--", ...files);
    git(
      "commit",
      "-q",
      "-m",
      `autoresearch #${runNumber}: ${description}`,
      "-m",
      `${PRIMARY.name} ${metric} (best kept before: ${best}). Kept by scripts/claude-experiment.ts.`,
    );
    commit = git("rev-parse", "--short", "HEAD");
  } else if (status !== "keep") {
    revert(allowed);
  }
  rmSync(CHECKED, { force: true });

  const runSeconds = (endedAt - startedAt) / 1000;
  const loopSeconds = lastMs > 0 ? (endedAt - lastMs) / 1000 : runSeconds;
  const other = Math.max(0, loopSeconds - runSeconds);
  const { [PRIMARY.name]: _primary, ...others } = metrics;
  const asi: Entry = {};
  if (hypothesis) asi.hypothesis = hypothesis;
  if (decision?.reason) asi.discard_reason = decision.reason;
  if (!ok) asi.rollback_reason = `benchmark failed (exit ${bench.status ?? bench.signal})`;
  const entry: Entry = {
    run: runNumber,
    commit,
    metric: ok ? metric : 0,
    metrics: ok ? others : {},
    status,
    description,
    timestamp: endedAt,
    segment,
    confidence: null,
    asi,
    timing: {
      loopSeconds: round3(loopSeconds),
      runSeconds: round3(runSeconds),
      checksSeconds: 0,
      spans: [{ name: "experiment", startedAt, endedAt, source: "automatic" }],
      longest: other > runSeconds ? { name: "agent/other", seconds: round3(other) } : { name: "experiment", seconds: round3(runSeconds) },
      warnings: [],
    },
    metricName: PRIMARY.name,
    metricUnit: PRIMARY.unit,
    direction: PRIMARY.direction,
    runner: "claude",
  };
  appendFileSync(LOG, `${JSON.stringify(entry)}\n`);

  const left = max - runs(readLog()).length;
  if (status === "crash") {
    const tail = `${bench.stderr ?? ""}`.trim().split("\n").slice(-30).join("\n");
    console.log(`CRASH #${runNumber}: the bench failed or broke the quality floor; the change was reverted.\n${tail}`);
  } else if (status === "keep" && !baseline) {
    console.log(`BASELINE #${runNumber}: ${PRIMARY.name} ${metric}. Next: change code in a file you may edit.`);
  } else if (status === "keep") {
    console.log(`KEEP #${runNumber}: ${PRIMARY.name} ${metric}, ${decision?.gainPct?.toFixed(2)}% below the best kept ${best}. Committed as ${commit}.`);
  } else {
    console.log(`DISCARD #${runNumber}: ${PRIMARY.name} ${metric} against the best kept ${best}: ${decision?.reason}. The change was reverted.`);
  }
  console.log(`${left} experiments left in this session.`);
}

function status(): void {
  const logText = readLog();
  const all = runs(logText);
  const segment = currentSegment(logText);
  const inSegment = all.filter((e) => (e.segment ?? 0) === segment);
  const baseline = inSegment.find((e) => e.status === "keep");
  const counts = new Map<string, number>();
  for (const e of all) counts.set(e.status as string, (counts.get(e.status as string) ?? 0) + 1);
  console.log(`target: ${process.env.PERSON_BLUR_TARGET ?? "(none: every target's files)"}; files you may edit: ${editable().join(", ")}`);
  console.log(`baseline: ${baseline ? baseline.metric : "none yet (the first experiment measures the unchanged code)"}`);
  console.log(`best kept: ${bestKept(logText) ?? "none"}`);
  console.log(`experiments logged: ${all.length} (${[...counts].map(([k, v]) => `${v} ${k}`).join(", ") || "none"}); left: ${Math.max(0, maxExperiments() - all.length)}`);
  for (const e of inSegment.slice(-30)) console.log(`  #${e.run} ${e.status} ${e.metric}: ${e.description}`);
  const waiting = readState();
  if (waiting) console.log(waiting.stopped ?? `Waiting for the Studio: run ${waiting.run} judges ${waiting.try.slice(0, 7)} (${waiting.description}). Run \`studio wait\`.`);
}

// ---- Studio mode ----------------------------------------------------------------------------------

const STUDIO_STATE = join(AUTO, "studio.json");
const STUDIO_WORKFLOW = "studio-bench.yml";
/** The branch the workflow is dispatched on, whose copy of it judges. Before a change to the workflow merges, its own branch. */
const STUDIO_REF = process.env.PERSON_BLUR_STUDIO_REF || "main";
/** A run still queued this long after its dispatch means the Studio's runner is down. */
const QUEUE_LIMIT_MS = 20 * 60_000;
/** A run still running this long is cancelled and not measured: its pairs never agreed or the Mac is overloaded. */
const RUN_LIMIT_MS = 45 * 60_000;
/** One command waits less than the 10 minutes a tool call may take. */
const STRETCH_MS = (Number(process.env.PERSON_BLUR_STUDIO_STRETCH_S) || 540) * 1000;
const POLL_MS = (Number(process.env.PERSON_BLUR_STUDIO_POLL_S) || 20) * 1000;

/** What one try is waiting on, kept in .auto/ so that `studio wait` goes on where `studio run` left off. */
export interface StudioTry {
  try: string;
  base: string;
  description: string;
  hypothesis?: string;
  branch: string;
  tryBranch: string;
  baseline: boolean;
  run: number;
  dispatchedAt: number;
  retries: number;
  stopped?: string;
}

/** The verdict the workflow publishes as a notice annotation (person-blur/scripts/studio-verdict.mjs). */
export interface StudioVerdict {
  verdict: "KEEP" | "DISCARD" | "FAILED" | "NOT MEASURED";
  base: string;
  try: string;
  base_m?: number;
  try_m?: number;
  ratio?: number;
  check?: string;
  detail?: string;
}

/** The verdict in an annotation list, only when it is about the commits that were dispatched. */
export function verdictOf(annotations: readonly { message?: string | null }[], wanted: { try: string; base: string }): StudioVerdict | undefined {
  for (const { message } of annotations) {
    if (!message?.startsWith('{"studio_bench":1,')) continue;
    try {
      const found = JSON.parse(message) as StudioVerdict;
      if (found.try === wanted.try && found.base === wanted.base) return found;
    } catch {
      // Not ours.
    }
  }
  return undefined;
}

/**
 * The first counted verdict, KEEP or DISCARD, counted the unchanged code too, as its base: that is the baseline's
 * reading, which the unchanged first run could not give (it counts nothing). Returns the log with the baseline line filled in, or undefined
 * when the base is not a baseline still without one.
 */
export function withBaselineReading(logText: string, baseCommit: string, reading: number): string | undefined {
  let filled = false;
  const lines = logText.split("\n").map((line) => {
    if (filled) return line;
    try {
      const entry = JSON.parse(line) as Entry;
      const asi = entry.asi as Entry | undefined;
      if (entry.status !== "keep" || entry.metric !== 0 || entry.commit !== baseCommit.slice(0, 7) || !asi?.note) return line;
      filled = true;
      return JSON.stringify({ ...entry, metric: reading, asi: { ...asi, note: `${asi.note} Its reading is the Studio's count of this commit as the base of the first counted try.` } });
    } catch {
      return line;
    }
  });
  return filled ? lines.join("\n") : undefined;
}

function gh(args: string[]): any {
  let out: string;
  try {
    out = execFileSync("gh", args, { cwd: PROJECT, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 120_000 });
  } catch (error) {
    const stderr = (error as { stderr?: string }).stderr ?? String(error);
    throw new Error(`gh ${args.slice(0, 3).join(" ")}: ${stderr.trim().split("\n").slice(-3).join(" ")}`);
  }
  return out.trim() === "" ? undefined : JSON.parse(out);
}

function studioRepo(): string {
  if (process.env.PERSON_BLUR_REPO) return process.env.PERSON_BLUR_REPO;
  const url = git("remote", "get-url", "origin");
  const m = /github\.com[:/]([^/]+\/[^/]+?)(?:\.git)?$/.exec(url);
  if (!m) refuse(`The origin remote (${url}) is not a GitHub repository, so the Studio bench cannot be asked.`);
  return m[1];
}

const sleep = (ms: number) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
const readState = (): StudioTry | undefined => (existsSync(STUDIO_STATE) ? (JSON.parse(readFileSync(STUDIO_STATE, "utf8")) as StudioTry) : undefined);
const writeState = (state: StudioTry) => writeFileSync(STUDIO_STATE, `${JSON.stringify(state, null, 2)}\n`);

/** A line of its own kind: it carries no `run`, which pi-autoresearch's readers take for an experiment's number. */
function logStudioEvent(event: Entry): void {
  appendFileSync(LOG, `${JSON.stringify({ type: "studio", timestamp: Date.now(), ...event })}\n`);
}

/** Asks for the run and returns its id. A refusal by GitHub stops the session: the fallback is a push trigger. */
function dispatch(state: StudioTry): number {
  let answer: any;
  try {
    answer = gh([
      "api", "-X", "POST", `repos/${studioRepo()}/actions/workflows/${STUDIO_WORKFLOW}/dispatches`,
      "-f", `ref=${STUDIO_REF}`, "-F", "return_run_details=true",
      "-f", "inputs[quick]=true", "-f", `inputs[base]=${state.base}`, "-f", `inputs[try]=${state.try}`,
    ]);
  } catch (error) {
    throw new Error(`GitHub refused to start Studio bench (${(error as Error).message}). Nothing was measured. Stop now: end your turn with a report of this message.`);
  }
  const id = answer?.workflow_run_id;
  if (!Number.isInteger(id)) throw new Error("GitHub accepted the request but named no run, so its verdict cannot be read. Stop now: end your turn with a report.");
  logStudioEvent({ event: "dispatched", studio_run: id, try: state.try, base: state.base, attempt: state.retries + 1 });
  return id;
}

type Reading = { kind: "verdict"; verdict: StudioVerdict } | { kind: "pending" } | { kind: "missing"; why: string };

/** Waits for the run for one stretch, and cancels it past its queue or running limit. */
function awaitRun(state: StudioTry): Reading {
  const repo = studioRepo();
  const until = Date.now() + STRETCH_MS;
  for (;;) {
    const run = gh(["api", `repos/${repo}/actions/runs/${state.run}`]);
    const now = Date.now();
    if (run.status === "completed") {
      if (run.conclusion !== "success") return { kind: "missing", why: `the run ended ${run.conclusion}` };
      const job = gh(["api", `repos/${repo}/actions/runs/${state.run}/jobs`]).jobs?.find((j: { name: string }) => j.name === "bench");
      if (!job) return { kind: "missing", why: "the run has no bench job" };
      const verdict = verdictOf(gh(["api", `repos/${repo}/check-runs/${job.id}/annotations`]) ?? [], state);
      return verdict ? { kind: "verdict", verdict } : { kind: "missing", why: "the run published no verdict for these commits" };
    }
    if (run.status === "in_progress") {
      const started = Date.parse(run.run_started_at ?? run.created_at);
      if (now - started > RUN_LIMIT_MS) {
        gh(["api", "-X", "POST", `repos/${repo}/actions/runs/${state.run}/cancel`]);
        return { kind: "missing", why: "the run was cancelled after 45 minutes of running" };
      }
    } else if (now - Date.parse(run.created_at ?? "") > QUEUE_LIMIT_MS || now - state.dispatchedAt > QUEUE_LIMIT_MS) {
      gh(["api", "-X", "POST", `repos/${repo}/actions/runs/${state.run}/cancel`]);
      logStudioEvent({ event: "queued-too-long", studio_run: state.run, try: state.try });
      stopSession(state, `The Studio's run was still queued 20 minutes after it was dispatched and was cancelled: its runner is probably down. Nothing was measured, and the run branch is back at ${state.base.slice(0, 7)}. Stop now: end your turn with a report that says so.`);
    }
    if (now >= until) return { kind: "pending" };
    sleep(Math.min(POLL_MS, until - now));
  }
}

/**
 * Ends the session on a try that was not judged: the run branch goes back to the last kept commit, so that nothing
 * unjudged is delivered as kept (the try stays on its try branch), and nothing is logged as a run.
 */
function stopSession(state: StudioTry, message: string): never {
  if (git("rev-parse", "HEAD") !== state.base) git("reset", "--hard", state.base);
  state.stopped = message;
  writeState(state);
  rmSync(CHECKED, { force: true });
  refuse(message);
}

/** Puts the Studio's verdict into effect: the branch, the log and what the model reads next. */
function settle(state: StudioTry, verdict: StudioVerdict): void {
  const logText = readLog();
  const max = maxExperiments();
  const segment = currentSegment(logText);
  const runNumber = Math.max(0, ...runs(logText).map((e) => e.run as number)) + 1;
  const asi: Entry = { studio_run: state.run, studio_verdict: verdict.verdict };
  if (state.hypothesis) asi.hypothesis = state.hypothesis;
  if (verdict.ratio !== undefined) asi.ratio = verdict.ratio;
  let status: "keep" | "discard" | "crash";
  let message: string;
  let pushed = "";
  // Every counted verdict counted the base too, which is the baseline's reading until a KEEP moves the base on.
  const filled = state.baseline || verdict.base_m === undefined ? undefined : withBaselineReading(logText, state.base, verdict.base_m);
  if (filled) writeFileSync(LOG, filled);
  if (state.baseline) {
    if (verdict.verdict !== "DISCARD") {
      stopSession(state, `The unchanged first run read ${verdict.verdict}${verdict.check ? ` (${verdict.check}: ${verdict.detail})` : ""} where DISCARD was expected, so the Studio is not judging this run's code the way the run needs. Stop now: end your turn with a report that says so.`);
    }
    status = "keep";
    asi.note = "The unchanged code, which the Studio reads as DISCARD: the dispatch works. It counts nothing, so this baseline has no reading.";
    message = `BASELINE #${runNumber}: the Studio read the unchanged code as DISCARD, so its bench works from here. Next: change code in a file you may edit.`;
  } else if (verdict.verdict === "KEEP") {
    status = "keep";
    try {
      git("push", "origin", `HEAD:refs/heads/${state.branch}`);
      pushed = " Pushed to the run branch.";
    } catch (error) {
      pushed = ` The run branch was NOT pushed (${String(error).split("\n")[0]}); it holds the commit locally.`;
    }
    message = `KEEP #${runNumber}: ${verdict.try_m} M instructions per frame against ${verdict.base_m} M, ${((verdict.ratio! - 1) * 100).toFixed(2)}% fewer. Committed as ${state.try.slice(0, 7)}.${pushed}`;
  } else {
    status = verdict.verdict === "FAILED" ? "crash" : "discard";
    git("reset", "--hard", state.base);
    if (verdict.verdict === "FAILED") {
      asi.rollback_reason = `${verdict.check}: ${verdict.detail}`;
      message = `CRASH #${runNumber}: the Studio's ${verdict.check} check failed: ${verdict.detail}. The change was reverted to ${state.base.slice(0, 7)}.`;
    } else {
      const gain = ((verdict.ratio ?? 1) - 1) * 100;
      asi.discard_reason = `gain ${gain >= 0 ? "+" : ""}${gain.toFixed(2)}% below min_delta_percent (${MIN_DELTA_PERCENT.toFixed(2)}%)`;
      message = `DISCARD #${runNumber}: ${verdict.try_m} M instructions per frame against ${verdict.base_m} M: ${asi.discard_reason}. The change was reverted to ${state.base.slice(0, 7)}.`;
    }
  }
  const now = Date.now();
  appendFileSync(
    LOG,
    `${JSON.stringify({
      run: runNumber,
      commit: state.try.slice(0, 7),
      metric: status === "crash" ? 0 : (verdict.try_m ?? 0),
      metrics: {},
      status,
      description: state.description,
      timestamp: now,
      segment,
      confidence: null,
      asi,
      timing: { loopSeconds: round3((now - state.dispatchedAt) / 1000), runSeconds: round3((now - state.dispatchedAt) / 1000), checksSeconds: 0, spans: [], longest: { name: "experiment", seconds: round3((now - state.dispatchedAt) / 1000) }, warnings: [] },
      metricName: PRIMARY.name,
      metricUnit: PRIMARY.unit,
      direction: PRIMARY.direction,
      runner: "claude",
    })}\n`,
  );
  rmSync(STUDIO_STATE, { force: true });
  rmSync(CHECKED, { force: true });
  console.log(message);
  console.log(`${Math.max(0, max - runs(readLog()).length)} experiments left in this session.`);
}

/** Waits for the pending try, and gives the Studio a second chance once when it could not measure. */
function studioWait(): void {
  const state = readState();
  if (!state) refuse("No try is waiting for the Studio. Make a change and run `studio run`.");
  if (state.stopped) refuse(state.stopped);
  for (;;) {
    const reading = awaitRun(state);
    if (reading.kind === "pending") {
      console.log(`WAITING: Studio bench run ${state.run} for try ${state.try.slice(0, 7)} has not finished. Run \`node scripts/claude-experiment.ts studio wait\` again.`);
      return;
    }
    if (reading.kind === "verdict" && reading.verdict.verdict !== "NOT MEASURED") return settle(state, reading.verdict);
    const why = reading.kind === "verdict" ? `the Studio could not count it (${reading.verdict.detail})` : reading.why;
    logStudioEvent({ event: "not-measured", studio_run: state.run, try: state.try, why });
    if (state.retries >= 1) {
      stopSession(state, `The Studio could not measure this try twice (${why}). It is not a discard: the commit ${state.try.slice(0, 7)} stays on the try branch only, and the run branch is back at ${state.base.slice(0, 7)}. Stop now: end your turn with a report that says so.`);
    }
    state.retries += 1;
    try {
      state.run = dispatch(state);
    } catch (error) {
      stopSession(state, (error as Error).message);
    }
    state.dispatchedAt = Date.now();
    writeState(state);
    console.log(`Asked the Studio again (${why}); waiting for run ${state.run}.`);
  }
}

function studioRun(description: string, hypothesis: string | undefined): void {
  mkdirSync(AUTO, { recursive: true });
  const pending = readState();
  if (pending) refuse(pending.stopped ?? "A try is still waiting for the Studio: run `node scripts/claude-experiment.ts studio wait`.");
  const logText = readLog();
  const max = maxExperiments();
  const logged = runs(logText).length;
  if (logged >= max) refuse(`The session has logged ${logged} experiments, its cap of ${max}. Stop now: end your turn.`);
  const until = deadline();
  if (until !== undefined && Date.now() / 1000 >= until) refuse("The run's deadline has passed, so no new try starts. Stop now: end your turn.");
  const branch = git("rev-parse", "--abbrev-ref", "HEAD");
  if (!branch.startsWith("autoresearch/")) refuse(`The run branch is ${branch}; the Studio judges only commits on an autoresearch/ branch. Stop now: end your turn with a report.`);

  const allowed = editable();
  const changes = changedFiles(PROJECT);
  const outside = outsideRefusal(changes, allowed);
  if (outside) refuse(outside);
  const baseline = !hasBaseline(logText);
  const changed = [...changes.edited, ...changes.added];
  const base = git("rev-parse", "HEAD");
  if (baseline) {
    if (changed.length > 0) {
      refuse(`The session has no baseline yet, and its first run must send the unchanged code. These files differ from the last commit: ${changed.join(", ")}. Undo them, then run it again.`);
    }
  } else {
    if (!changes.edited.some((file) => file.startsWith("src/"))) {
      refuse("No file under src/ differs from the last kept commit, so there is nothing for the Studio to count. Change one file you may edit first, then run cargo check, then `studio run`.");
    }
    const checked = existsSync(CHECKED) ? readFileSync(CHECKED, "utf8").trim() : undefined;
    if (checked !== srcFingerprint(PROJECT)) {
      refuse("The code on disk has not passed cargo check. Run `node scripts/claude-experiment.ts check` first and fix what it reports.");
    }
  }

  const runNumber = Math.max(0, ...runs(logText).map((e) => e.run as number)) + 1;
  if (!baseline) {
    git("add", "--", ...changed.filter((f) => allowed.includes(f)));
    git("commit", "-q", "-m", `autoresearch #${runNumber}: ${description}`, "-m", "A try: kept only if the Studio bench reads KEEP (scripts/claude-experiment.ts studio).");
  }
  const tip = git("rev-parse", "HEAD");
  const tryBranch = `${branch}-try`;
  try {
    git("push", "--force", "origin", `${tip}:refs/heads/${tryBranch}`);
  } catch (error) {
    if (!baseline) git("reset", "-q", "--mixed", base);
    refuse(`The try could not be pushed to ${tryBranch} (${String(error).split("\n")[0]}). Your change is still on disk. Stop now if this repeats: end your turn with a report.`);
  }

  if (!jsonLines(logText).some((e) => e.type === "config")) appendFileSync(LOG, `${JSON.stringify(configLine(max))}\n`);
  const state: StudioTry = { try: tip, base: baseline ? tip : base, description, hypothesis, branch, tryBranch, baseline, run: 0, dispatchedAt: Date.now(), retries: 0 };
  try {
    state.run = dispatch(state);
  } catch (error) {
    if (!baseline) git("reset", "-q", "--mixed", base);
    refuse((error as Error).message);
  }
  writeState(state);
  console.log(`Asked the Studio to judge ${tip.slice(0, 7)} against ${state.base.slice(0, 7)} (run ${state.run}).`);
  studioWait();
}

const round3 = (n: number) => Math.round(n * 1000) / 1000;

function options(args: string[]): Record<string, string> {
  const opts: Record<string, string> = {};
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i];
    if (!key.startsWith("--") || args[i + 1] === undefined) usage();
    opts[key.slice(2)] = args[i + 1];
  }
  return opts;
}

function studioCommand([sub, ...rest]: string[]): void {
  const opts = options(rest);
  if (sub === "wait" && rest.length === 0) studioWait();
  else if (sub === "run" && opts.description?.trim()) studioRun(opts.description.trim(), opts.hypothesis?.trim() || undefined);
  else usage();
}

function main(argv: string[]): void {
  const [command, ...rest] = argv;
  const opts = command === "studio" ? {} : options(rest);
  if (command === "studio") return studioCommand(rest);
  if (command === "check" && rest.length === 0) check();
  else if (command === "status" && rest.length === 0) status();
  else if (command === "run" && opts.description?.trim()) run(opts.description.trim(), opts.hypothesis?.trim() || undefined);
  else usage();
}

function usage(): never {
  console.error(
    'usage: node scripts/claude-experiment.ts check\n       node scripts/claude-experiment.ts run --description "what changed" [--hypothesis "why"]\n       node scripts/claude-experiment.ts status\n       node scripts/claude-experiment.ts studio run --description "what changed" [--hypothesis "why"]\n       node scripts/claude-experiment.ts studio wait',
  );
  process.exit(2);
}

// node loads the script it runs by its real path, while argv[1] keeps the path as typed. Started
// through a link, such as macOS's /var/folders temp folder, an unresolved comparison skips main():
// the tool then exits 0 having done nothing.
if (process.argv[1] && realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1])) main(process.argv.slice(2));
