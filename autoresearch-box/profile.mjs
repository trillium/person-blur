#!/usr/bin/env node
// Reads a project's box profile, autoresearch-box.json at the top of its repository, which is all
// a project needs to plug into the box:
//
//   {
//     "workdir": "app",                         folder pi runs in, relative to the repository top
//     "bench": "scripts/bench.sh",              prints METRIC <name>=<number> lines; relative to workdir
//     "goal": "Lower parse_ms ...",             one sentence the worker and planner read
//     "metric": { "name": "parse_ms", "direction": "lower" },
//     "readings": { "cpu": "...", "memory": "...", "wall": "..." },   optional: the bench's own
//                                               METRIC names for CPU time, peak memory and wall time;
//                                               without them the box meter adds box_cpu_s,
//                                               box_peak_rss_mb and box_wall_s
//     "session": "autoresearch.md",             optional: the session document pi-autoresearch keeps
//                                               as .auto/prompt.md; one is written from goal and scope
//     "scope": ["src/"],                        optional: what the worker may change (written session)
//     "tools": "read,grep,find,ls,edit,write,experiment*",   optional: the worker's pi tools
//     "targets": { "file": "targets.json", "env": "TARGET" },  optional: rotate one target per round
//     "worker_notes": "...",                    optional: one paragraph added to every worker prompt
//     "apt": ["ffmpeg"], "setup": ["cargo build --release"],   optional: run before the baseline
//     "path": ["~/.cargo/bin"],                 optional: folders put first on PATH for setup and pi
//     "experiment_seconds": 240,                optional: pi-autoresearch's experimentTimeGoalSeconds.
//                                               A slower experiment gets the worker told to make
//                                               measure.sh faster, so keep it well above one reading
//     "title_scope": "app"                      optional: the pull request title's scope
//   }
//
//   node profile.mjs check <profile>
//   node profile.mjs apt|setup|path <profile>                 one item per line
//   node profile.mjs session <profile> <workdir> <box>        writes .auto/prompt.md and measure.sh
//   node profile.mjs config <profile> <run-dir> <box>         prints loop.mjs's config
//   node profile.mjs title <profile> <summary.json>           the pull request's title
import { chmodSync, copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { pathToFileURL } from "node:url";

export const DEFAULT_TOOLS = "read,grep,find,ls,edit,write,experiment*";
export const PI_AUTORESEARCH = "npm:pi-autoresearch@2.4.0";

const relative = (v) => typeof v === "string" && v !== "" && !v.startsWith("/") && !v.split("/").includes("..");

/** The profile's faults, as sentences; empty when it is usable. */
export function faults(p) {
  const out = [];
  if (p === null || typeof p !== "object") return ["the profile is not a JSON object"];
  if (!relative(p.workdir) && p.workdir !== ".") out.push("workdir must be a path inside the repository");
  if (!relative(p.bench)) out.push("bench must be a path inside workdir");
  if (typeof p.goal !== "string" || !p.goal.trim()) out.push("goal must be a sentence");
  if (!/^[A-Za-z0-9_.]+$/.test(p.metric?.name ?? "")) out.push("metric.name must be a METRIC name");
  if (!["lower", "higher"].includes(p.metric?.direction)) out.push("metric.direction must be lower or higher");
  if (p.session !== undefined && !relative(p.session)) out.push("session must be a path inside workdir");
  if (p.readings !== undefined) {
    for (const k of ["cpu", "memory", "wall"]) {
      if (!/^[A-Za-z0-9_.]+$/.test(p.readings?.[k] ?? "")) out.push(`readings.${k} must be a METRIC name`);
    }
  }
  if (p.tools !== undefined && !/^[A-Za-z0-9_*,-]+$/.test(p.tools)) out.push("tools must be a comma-separated list of pi tool names");
  if (p.targets !== undefined && (!relative(p.targets?.file) || !/^[A-Z_][A-Z0-9_]*$/.test(p.targets?.env ?? ""))) {
    out.push("targets needs a file inside workdir and an env variable name");
  }
  if (p.apt !== undefined && !(Array.isArray(p.apt) && p.apt.every((x) => /^[a-z0-9][a-z0-9.+-]*$/.test(x)))) out.push("apt must list Debian package names");
  if (p.setup !== undefined && !(Array.isArray(p.setup) && p.setup.every((x) => typeof x === "string"))) out.push("setup must list shell commands");
  if (p.path !== undefined && !(Array.isArray(p.path) && p.path.every((x) => typeof x === "string" && !x.includes(":")))) out.push("path must list folders");
  if (p.scope !== undefined && !(Array.isArray(p.scope) && p.scope.every((x) => typeof x === "string"))) out.push("scope must list paths");
  if (p.experiment_seconds !== undefined && !(p.experiment_seconds > 0)) out.push("experiment_seconds must be above 0");
  return out;
}

export function writtenSession(p) {
  return [
    "# Autoresearch session",
    "",
    `Goal: ${p.goal}`,
    "",
    `Primary metric: ${p.metric.name}, ${p.metric.direction} is better. .auto/measure.sh runs ${p.bench} and prints it.`,
    "",
    `Files in scope: ${p.scope?.length ? p.scope.join(", ") : "the project's source files"}. Never edit the benchmark, its inputs or anything under .auto/.`,
    "",
    "One idea per experiment. A change stays only when experiment keeps it; a discarded idea is not tried again in the same form.",
    "",
  ].join("\n");
}

export function measureScript(p, box) {
  const bench = JSON.stringify(`./${p.bench}`);
  const run = p.readings ? `exec ${bench}` : `exec python3 ${JSON.stringify(join(box, "meter.py"))} ${bench}`;
  return `#!/bin/bash\n# Written by the autoresearch box from the project's profile.\ncd "$(dirname "$0")/.."\n${run}\n`;
}

/** pi's extra arguments: pi-autoresearch when the project's own pi settings do not load it, and the box's wait. */
export function piArgs(workdir, box) {
  const settings = join(workdir, ".pi", "settings.json");
  let packages = [];
  if (existsSync(settings)) {
    try {
      packages = JSON.parse(readFileSync(settings, "utf8")).packages ?? [];
    } catch {
      packages = [];
    }
  }
  const loads = packages.some((x) => String(typeof x === "string" ? x : x?.source ?? "").startsWith("npm:pi-autoresearch"));
  return [...(loads ? [] : ["-e", PI_AUTORESEARCH]), "-e", join(box, "pi", "box-wait.ts")];
}

export function loopConfig(p, workdir, runDir, box, env) {
  const number = (name, fallback) => {
    const v = Number(env[name] ?? fallback);
    if (!Number.isFinite(v) || v <= 0) throw new Error(`${name} must be a number above 0`);
    return v;
  };
  return {
    workdir,
    runDir,
    brief: join(runDir, "private", "brief.md"),
    agentDir: join(runDir, "pi-agent"),
    pi: [env.AUTORESEARCH_PI || "pi"],
    piArgs: piArgs(workdir, box),
    planner: { model: env.AUTORESEARCH_PLANNER_MODEL || "anthropic/claude-opus-5-5", tools: "read,grep,find,ls" },
    worker: { model: env.AUTORESEARCH_WORKER_MODEL || "anthropic/claude-sonnet-5-5" },
    tools: p.tools ?? DEFAULT_TOOLS,
    goal: p.goal,
    metric: p.metric,
    session: p.session ?? null,
    workerNotes: p.worker_notes ?? null,
    targets: p.targets ?? null,
    budgetUsd: number("AUTORESEARCH_BUDGET_USD", 20),
    reserveUsd: number("AUTORESEARCH_RESERVE_USD", 0.25),
    maxExperiments: Math.floor(number("AUTORESEARCH_MAX_EXPERIMENTS", 30)),
    experimentsPerRound: Math.floor(number("AUTORESEARCH_EXPERIMENTS_PER_ROUND", 3)),
    stalledRounds: Math.floor(number("AUTORESEARCH_STALLED_ROUNDS", 3)),
    deadline: number("AUTORESEARCH_DEADLINE"),
    keepEnv: (env.AUTORESEARCH_KEEP_ENV ?? "").split(",").filter(Boolean),
    autoConfig: p.experiment_seconds ? { experimentTimeGoalSeconds: p.experiment_seconds } : {},
    prices: JSON.parse(readFileSync(env.AUTORESEARCH_PRICES || join(box, "prices.json"), "utf8")).models,
  };
}

export function title(p, summary) {
  const scope = p.title_scope ? `(${p.title_scope})` : "";
  const best = summary.best?.vsBaseline?.[p.metric.name];
  if (typeof best !== "number") return `perf${scope}: autoresearch run on ${p.metric.name}`;
  return `perf${scope}: ${best < 0 ? "lower" : "raise"} ${p.metric.name} by ${Math.abs(best)}% (autoresearch run)`;
}

function load(path) {
  const p = JSON.parse(readFileSync(path, "utf8"));
  const found = faults(p);
  if (found.length) {
    console.error(`${path}:\n  ${found.join("\n  ")}`);
    process.exit(1);
  }
  return p;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const [command, path, a, b] = process.argv.slice(2);
  if (!command || !path) {
    console.error("usage: profile.mjs check|apt|setup|session|config|title <profile> ...");
    process.exit(2);
  }
  const p = load(path);
  const workdirOf = () => join(dirname(path), p.workdir);
  switch (command) {
    case "check":
      console.log(`profile ok: ${p.metric.name} (${p.metric.direction} is better) in ${p.workdir}`);
      break;
    case "apt":
      if (p.apt?.length) console.log(p.apt.join(" "));
      break;
    case "setup":
      for (const step of p.setup ?? []) console.log(step);
      break;
    case "path":
      for (const dir of p.path ?? []) console.log(dir.replace(/^~(?=\/|$)/, homedir()));
      break;
    case "session": {
      const [workdir, box] = [a, b];
      mkdirSync(join(workdir, ".auto"), { recursive: true });
      if (p.session) copyFileSync(join(workdir, p.session), join(workdir, ".auto", "prompt.md"));
      else writeFileSync(join(workdir, ".auto", "prompt.md"), writtenSession(p));
      writeFileSync(join(workdir, ".auto", "measure.sh"), measureScript(p, box));
      chmodSync(join(workdir, ".auto", "measure.sh"), 0o755);
      break;
    }
    case "config":
      console.log(JSON.stringify(loopConfig(p, workdirOf(), a, b, process.env), null, 2));
      break;
    case "title":
      console.log(title(p, JSON.parse(readFileSync(a, "utf8"))));
      break;
    default:
      console.error(`unknown command ${command}`);
      process.exit(2);
  }
}
