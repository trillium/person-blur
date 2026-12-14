#!/usr/bin/env node
// The run's experiment loop: rounds of a planner pi run and a worker pi run, inside an experiment
// cap, a deadline and a dollar budget.
//
//   node autoresearch-box/loop.mjs <config.json>
//
// run.sh writes the config (see configFrom in run.sh for every field). Each round:
//   1. the planner (a strong hosted model, read-only tools, no project extensions) reads the
//      project, the brief and the results so far, and names up to experimentsPerRound changes, or
//      answers NO IDEAS;
//   2. the worker (a cheaper hosted model) runs pi-autoresearch's /autoresearch on that plan with
//      the profile's tools: it edits, and each `experiment` call measures, keeps or reverts.
// pi-autoresearch stops the worker at .auto/config.json's maxIterations, which the loop sets to
// the round's end; the loop also stops it itself, as below.
//
// Spending: every assistant message pi emits carries its usage. The loop adds each one's cost as
// it arrives and stops the running pi (its whole process group) when the run's spend would pass
// the budget, so one long worker run cannot overspend. pi's own cost is used when it reports one;
// a provider entry without prices reports 0, and then the cost comes from prices.json. After each
// pi process the spend is counted again from its session files, and the larger count is kept.
//
// The loop ends at the experiment cap, at the deadline, when less than reserveUsd of the budget
// is left, or after stalledRounds rounds in a row added no experiment. It writes loop.json in the
// run folder: rounds, spend and why it stopped. Plans hold the brief's words, so they go in the
// private folder, which is never uploaded.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const box = dirname(fileURLToPath(import.meta.url));

export function readJsonLines(path) {
  if (!existsSync(path)) return [];
  const out = [];
  for (const line of readFileSync(path, "utf8").split("\n")) {
    if (!line.trim()) continue;
    try {
      out.push(JSON.parse(line));
    } catch {
      // a line pi-autoresearch was still writing when the process stopped
    }
  }
  return out;
}

/** The experiments in a pi-autoresearch log: entries with a status (config and hook entries have none). */
export function experiments(logPath) {
  return readJsonLines(logPath).filter((e) => e && typeof e.status === "string" && e.type !== "hook");
}

/** The dollar cost of one assistant message: pi's own figure, else tokens at the price table's rates. */
export function messageCost(message, prices) {
  const usage = message?.usage ?? {};
  const reported = usage.cost?.total ?? 0;
  if (reported > 0) return { usd: reported, priced: true };
  const tokens = (usage.input ?? 0) + (usage.output ?? 0) + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
  if (tokens === 0) return { usd: 0, priced: true };
  const rate = prices[String(message.model ?? "").replace(/^.*\//, "")];
  if (!rate) return { usd: 0, priced: false };
  const usd =
    ((usage.input ?? 0) * rate.input +
      (usage.output ?? 0) * rate.output +
      (usage.cacheRead ?? 0) * rate.cacheRead +
      (usage.cacheWrite ?? 0) * rate.cacheWrite) /
    1e6;
  return { usd, priced: true };
}

/** The spend recorded in pi session files under a folder. */
export function sessionSpend(dir, prices) {
  let usd = 0;
  const walk = (d) => {
    if (!existsSync(d)) return;
    for (const entry of readdirSync(d, { withFileTypes: true })) {
      const path = join(d, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (entry.name.endsWith(".jsonl")) {
        for (const e of readJsonLines(path)) {
          if (e.type === "message" && e.message?.role === "assistant") usd += messageCost(e.message, prices).usd;
        }
      }
    }
  };
  walk(dir);
  return usd;
}

/** The environment for pi: the box's own secrets removed, the model's key kept. */
export function scrubbedEnv(env, keep = []) {
  const out = {};
  for (const [name, value] of Object.entries(env)) {
    const secret =
      /^(TS_|BEADS_|MYSQL_|ACTIONS_)/.test(name) ||
      /(TOKEN|PASSWORD|_PWD|AUTHKEY|AUTH_KEY|SECRET)$/.test(name) ||
      name === "GITHUB_TOKEN";
    if (!secret || keep.includes(name)) out[name] = value;
  }
  return out;
}

function resultsTable(entries, metricName) {
  if (entries.length === 0) return "None yet. The worker measures the unchanged code first, as the baseline.";
  return entries
    .map((e, i) => `${i + 1}. ${e.status}, ${metricName} ${e.metric ?? "?"}: ${String(e.description ?? "").replace(/\s+/g, " ").slice(0, 200)}`)
    .join("\n");
}

function targetFor(config, round) {
  if (!config.targets) return null;
  const list = JSON.parse(readFileSync(join(config.workdir, config.targets.file), "utf8"));
  if (!Array.isArray(list) || list.length === 0) throw new Error(`${config.targets.file} lists no targets`);
  return list[(round - 1) % list.length];
}

function targetLine(target) {
  if (!target) return "";
  const files = Array.isArray(target.files) ? ` Files you may edit: ${target.files.join(", ")}.` : "";
  return `This round's target: ${target.id}. ${target.idea ?? ""}${files}`;
}

export function plannerPrompt(config, brief, entries, target, n) {
  return [
    "You plan the next experiments of an autoresearch run on this project. You may read files; you cannot edit or run anything.",
    `Goal: ${config.goal}`,
    `Primary metric: ${config.metric.name}, ${config.metric.direction} is better.`,
    config.session ? `The project's session document is ${config.session}; read it first.` : "",
    "The run's brief, word for word from its bead, is between the markers:",
    "<<<BRIEF",
    brief,
    "BRIEF>>>",
    "Results so far, in order:",
    resultsTable(entries, config.metric.name),
    targetLine(target),
    `Read what you need, then answer with at most ${n} changes for the worker to try, as a numbered list: for each, the file, the edit, and why it should move ${config.metric.name}. Do not repeat an idea the results show was tried. If nothing seems worth trying, answer exactly NO IDEAS.`,
  ]
    .filter(Boolean)
    .join("\n\n");
}

export function workerPrompt(config, brief, entries, target, plan, n) {
  return [
    `/autoresearch ${config.goal}`,
    "Read .auto/prompt.md first and keep its rules.",
    "The run's brief, word for word from its bead, is between the markers:",
    "<<<BRIEF",
    brief,
    "BRIEF>>>",
    targetLine(target),
    config.workerNotes ?? "",
    entries.length === 0 ? "No experiment is logged yet: first run experiment once on the unchanged code to measure the baseline." : "",
    `Then try these changes, one experiment each, and stop after them (at most ${n} experiments):`,
    plan,
  ]
    .filter(Boolean)
    .join("\n\n");
}

export function isNoIdeas(plan) {
  return /^\s*NO IDEAS\s*\.?\s*$/i.test(plan);
}

/** pi's last stderr lines with the brief's lines taken out, since the job's log can be public. */
export function redacted(text, brief) {
  let out = text;
  for (const line of brief.split("\n").map((l) => l.trim()).filter((l) => l.length >= 8)) out = out.split(line).join("[brief]");
  return out.trim().split("\n").slice(-5).join("\n");
}

function killGroup(child, why, log) {
  if (child.exitCode !== null || child.signalCode !== null) return;
  log(`stopping pi: ${why}`);
  try {
    process.kill(-child.pid, "SIGTERM");
  } catch {
    child.kill("SIGTERM");
  }
  setTimeout(() => {
    try {
      process.kill(-child.pid, "SIGKILL");
    } catch {
      // already gone
    }
  }, 10_000).unref();
}

/**
 * Runs one pi process in its own process group and follows its JSON events.
 * watch(event, stop) sees every event; stop(why) ends the process group.
 * Resolves with the process's exit, the cost its messages reported live, and the last
 * assistant message's text.
 */
export function runPi(config, args, { env, cwd, watch, log, timeoutMs }) {
  return new Promise((resolve) => {
    const [cmd, ...pre] = config.pi;
    const child = spawn(cmd, [...pre, ...args], { cwd, env, detached: true, stdio: ["ignore", "pipe", "pipe"] });
    let liveUsd = 0;
    let unpriced = null;
    let lastText = "";
    let stoppedFor = null;
    let buffer = "";
    const stop = (why) => {
      if (stoppedFor) return;
      stoppedFor = why;
      killGroup(child, why, log);
    };
    const timer = timeoutMs ? setTimeout(() => stop(`no end after ${Math.round(timeoutMs / 60000)} minutes`), timeoutMs) : null;
    child.stdout.on("data", (chunk) => {
      buffer += chunk;
      let at;
      while ((at = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, at);
        buffer = buffer.slice(at + 1);
        let event;
        try {
          event = JSON.parse(line);
        } catch {
          continue;
        }
        if (event.type === "message_end" && event.message?.role === "assistant") {
          const cost = messageCost(event.message, config.prices);
          if (!cost.priced) unpriced = event.message.model ?? "unknown model";
          liveUsd += cost.usd;
          const text = (event.message.content ?? []).filter((b) => b.type === "text").map((b) => b.text).join("");
          if (text.trim()) lastText = text;
        }
        if (event.type === "tool_execution_start") log(`tool ${event.toolName} start`);
        if (event.type === "tool_execution_end") log(`tool ${event.toolName} end (${event.isError ? "error" : "ok"})`);
        if (event.type === "turn_end" && (event.message?.stopReason === "error" || event.message?.stopReason === "aborted")) {
          log(`model turn ${event.message.stopReason}`);
        }
        if (unpriced) stop(`no price for ${unpriced}, so the budget cannot be held; add it to prices.json`);
        else watch?.(event, stop, liveUsd);
      }
    });
    // pi's stderr can quote the prompt; keep it out of the public log.
    let stderrTail = "";
    child.stderr.on("data", (chunk) => {
      stderrTail = (stderrTail + chunk).slice(-4000);
    });
    child.on("close", (code, signal) => {
      if (timer) clearTimeout(timer);
      resolve({ code, signal, liveUsd, lastText, stoppedFor, unpriced, stderrTail });
    });
    child.on("error", (error) => {
      if (timer) clearTimeout(timer);
      resolve({ code: null, signal: null, liveUsd, lastText, stoppedFor: `could not start pi: ${error.message}`, unpriced, stderrTail });
    });
  });
}

function cleanTree(workdir, log) {
  // Kept changes are commits, so an edit still in the tree was never kept: a worker stopped
  // mid-edit, or one that ended between an edit and its experiment. The next round starts from
  // the last kept code. Untracked files stay, since setup may have made them.
  const status = spawnSync("git", ["status", "--porcelain", "--untracked-files=no"], { cwd: workdir, encoding: "utf8" });
  if (status.stdout.trim()) {
    log("discarding the worker's unkept edit");
    spawnSync("git", ["checkout", "--", "."], { cwd: workdir });
  }
}

export async function runLoop(config, { now = () => Date.now(), log = (line) => console.log(line) } = {}) {
  const logPath = join(config.workdir, ".auto", "log.jsonl");
  const brief = readFileSync(config.brief, "utf8");
  const sessions = join(config.runDir, "sessions");
  const plans = join(config.runDir, "private", "plans");
  mkdirSync(plans, { recursive: true });
  const env = { ...scrubbedEnv(process.env, config.keepEnv ?? []), ...(config.agentDir ? { PI_CODING_AGENT_DIR: config.agentDir } : {}) };
  const n = config.experimentsPerRound ?? 3;
  const reserve = config.reserveUsd ?? 0.25;
  const state = { rounds: [], spentUsd: 0, budgetUsd: config.budgetUsd, maxExperiments: config.maxExperiments, stopReason: null };
  const save = () => writeFileSync(join(config.runDir, "loop.json"), JSON.stringify({ ...state, experiments: experiments(logPath).length, planner: config.planner.model, worker: config.worker.model }, null, 2) + "\n");
  const recount = () => {
    state.spentUsd = Math.max(state.spentUsd, sessionSpend(sessions, config.prices));
  };
  const deadlineMs = config.deadline * 1000;
  let stalled = 0;

  for (let round = 1; ; round++) {
    const entries = experiments(logPath);
    if (entries.length >= config.maxExperiments) state.stopReason = `experiment cap of ${config.maxExperiments} reached`;
    else if (now() >= deadlineMs - 120_000) state.stopReason = "deadline reached";
    else if (config.budgetUsd - state.spentUsd < reserve) state.stopReason = `budget of $${config.budgetUsd} spent to within $${reserve}`;
    else if (stalled >= (config.stalledRounds ?? 3)) state.stopReason = `${stalled} rounds in a row added no experiment`;
    if (state.stopReason) break;

    const target = targetFor(config, round);
    const record = { round, target: target?.id ?? null, plannerUsd: 0, workerUsd: 0, experimentsBefore: entries.length };
    state.rounds.push(record);
    log(`round ${round}${target ? ` on target ${target.id}` : ""}: ${entries.length} experiments so far, $${state.spentUsd.toFixed(2)} of $${config.budgetUsd} spent`);

    const budgetWatch = (start) => (event, stop, liveUsd) => {
      if (start + liveUsd >= config.budgetUsd) stop(`budget of $${config.budgetUsd} reached`);
      else if (now() >= deadlineMs) stop("deadline reached");
    };

    const startPlanner = state.spentUsd;
    const planner = await runPi(
      config,
      ["-p", "--mode", "json", "--no-extensions", "--no-skills", "--model", config.planner.model, "--tools", config.planner.tools ?? "read,grep,find,ls", "--session-dir", join(sessions, "planner"), plannerPrompt(config, brief, entries, target, n)],
      { env, cwd: config.workdir, watch: budgetWatch(startPlanner), log, timeoutMs: Math.min(20 * 60_000, Math.max(60_000, deadlineMs - now())) },
    );
    record.plannerUsd = planner.liveUsd;
    state.spentUsd = startPlanner + planner.liveUsd;
    recount();
    record.plannerUsd = Math.max(record.plannerUsd, state.spentUsd - startPlanner);
    if (planner.unpriced) {
      state.stopReason = `no price for ${planner.unpriced}`;
      break;
    }
    const plan = planner.lastText.trim();
    writeFileSync(join(plans, `round-${round}.md`), plan + "\n");
    if (planner.code !== 0 || !plan) {
      log(`planner ended without a plan (exit ${planner.code ?? planner.signal}${planner.stoppedFor ? `, ${planner.stoppedFor}` : ""})`);
      if (planner.stderrTail.trim()) log(`pi said: ${redacted(planner.stderrTail, brief)}`);
      record.result = "no plan";
      stalled++;
      save();
      continue;
    }
    if (isNoIdeas(plan)) {
      log("planner: no ideas for this round");
      record.result = "no ideas";
      stalled++;
      save();
      continue;
    }

    // The round ends at its own experiment count: pi-autoresearch reads maxIterations at every
    // experiment call, and tells the worker to stop once its segment holds that many.
    const baseline = entries.length === 0 ? 1 : 0;
    const roundEnd = Math.min(config.maxExperiments, entries.length + baseline + n);
    const autoConfig = join(config.workdir, ".auto", "config.json");
    writeFileSync(autoConfig, JSON.stringify({ ...config.autoConfig, maxIterations: roundEnd }, null, 2) + "\n");

    const startWorker = state.spentUsd;
    let graceTimer = null;
    const workerArgs = ["-p", "--approve", "--mode", "json", "--model", config.worker.model, "--tools", config.tools, "--session-dir", join(sessions, "worker"), ...(config.piArgs ?? [])];
    const worker = await runPi(config, [...workerArgs, workerPrompt(config, brief, entries, target, plan, roundEnd - entries.length), "/box-wait-until-settled"], {
      env: { ...env, ...(config.targets && target ? { [config.targets.env]: target.id } : {}) },
      cwd: config.workdir,
      log,
      watch: (event, stop, liveUsd) => {
        budgetWatch(startWorker)(event, stop, liveUsd);
        if (event.type === "tool_execution_end" && event.toolName === "experiment" && !graceTimer) {
          const count = experiments(logPath).length;
          // A worker that starts a new segment would pass maxIterations; the loop holds the count.
          if (count >= roundEnd) graceTimer = setTimeout(() => stop(`round's ${roundEnd} experiments logged`), 90_000);
        }
      },
    });
    if (graceTimer) clearTimeout(graceTimer);
    record.workerUsd = worker.liveUsd;
    state.spentUsd = startWorker + worker.liveUsd;
    recount();
    record.workerUsd = Math.max(record.workerUsd, state.spentUsd - startWorker);
    cleanTree(config.workdir, log);
    record.experimentsAfter = experiments(logPath).length;
    record.result = worker.stoppedFor ?? `pi exited ${worker.code ?? worker.signal}`;
    if (worker.code !== 0 && !worker.stoppedFor) {
      log(`worker pi exited ${worker.code ?? worker.signal}`);
      if (worker.stderrTail.trim()) log(`pi said: ${redacted(worker.stderrTail, brief)}`);
    }
    stalled = record.experimentsAfter > record.experimentsBefore ? 0 : stalled + 1;
    if (worker.unpriced) state.stopReason = `no price for ${worker.unpriced}`;
    save();
    if (state.stopReason) break;
  }
  log(`loop stopped: ${state.stopReason}; ${experiments(logPath).length} experiments, $${state.spentUsd.toFixed(2)} spent`);
  save();
  return state;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const configPath = process.argv[2];
  if (!configPath) {
    console.error("usage: loop.mjs <config.json>");
    process.exit(2);
  }
  const config = JSON.parse(readFileSync(configPath, "utf8"));
  config.prices ??= JSON.parse(readFileSync(process.env.AUTORESEARCH_PRICES || join(box, "prices.json"), "utf8")).models;
  const stamp = () => new Date().toISOString().slice(11, 19);
  runLoop(config, { log: (line) => console.log(`${stamp()} ${line}`) }).then(
    (state) => process.exit(state.stopReason?.startsWith("no price") ? 1 : 0),
    (error) => {
      console.error(`loop: ${error.message}`);
      process.exit(1);
    },
  );
}
