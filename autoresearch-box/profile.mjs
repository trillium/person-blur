#!/usr/bin/env node
// Reads a project's box profile, autoresearch-box.json at the top of its repository, which is all
// a project needs to plug into the box:
//
//   {
//     "workdir": "app",                         the project's folder, relative to the repository top
//     "bench": "scripts/bench.sh",              prints METRIC <name>=<number> lines; relative to workdir
//     "goal": "Lower parse_ms ...",             one sentence the agent reads
//     "metric": { "name": "parse_ms", "direction": "lower" },
//     "readings": { "cpu": "...", "memory": "...", "wall": "..." },   optional: the bench's own
//                                               METRIC names for CPU time, peak memory and wall time;
//                                               without them the box meter adds box_cpu_s,
//                                               box_peak_rss_mb and box_wall_s
//     "session": "autoresearch.md",             optional: the session document, kept as .auto/prompt.md;
//                                               one is written from goal and scope
//     "scope": ["src/"],                        optional: what the agent may change (default: any
//                                               file but the bench, the session document and the profile)
//     "checks": ["cargo test -q"],              optional: commands that must pass before a change is
//                                               kept, the quality floor; the box's experiment tool runs them
//     "keep_margin_pct": 0.5,                   optional: how much better a kept change must measure
//     "timeout_seconds": 3600,                  optional: the longest one check or bench may take
//     "experiment": "node scripts/tool.ts",     optional: the project's own experiment tool, used
//                                               instead of the box's; it logs to .auto/log.jsonl in
//                                               pi-autoresearch's format
//     "instructions": "SKILL.md",               optional: the project's own loop instructions for the
//                                               agent, read instead of the box's
//     "notes": "...",                           optional: one paragraph the agent reads before it starts
//     "apt": ["ffmpeg"], "setup": ["cargo build --release"],   optional: run before the baseline
//     "path": ["~/.cargo/bin"],                 optional: folders put first on PATH for setup and experiments
//     "title_scope": "app"                      optional: the pull request title's scope
//   }
//
//   node profile.mjs check <profile>
//   node profile.mjs apt|setup|path <profile>                 one item per line
//   node profile.mjs session <profile> <workdir> <box>        writes .auto/prompt.md and measure.sh
//   node profile.mjs experiment <profile>                     the project's own experiment tool, if any
//   node profile.mjs brief <profile>                          what the agent reads before it starts
//   node profile.mjs title <profile> <summary.json>           the pull request's title
import { chmodSync, copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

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
  if (p.checks !== undefined && !(Array.isArray(p.checks) && p.checks.every((x) => typeof x === "string" && x.trim()))) out.push("checks must list shell commands");
  if (p.keep_margin_pct !== undefined && !(p.keep_margin_pct >= 0)) out.push("keep_margin_pct must be 0 or more");
  if (p.timeout_seconds !== undefined && !(p.timeout_seconds > 0)) out.push("timeout_seconds must be above 0");
  if (p.experiment !== undefined && !(typeof p.experiment === "string" && p.experiment.trim())) out.push("experiment must be a command");
  if (p.instructions !== undefined && !relative(p.instructions)) out.push("instructions must be a path inside workdir");
  if (p.notes !== undefined && typeof p.notes !== "string") out.push("notes must be a paragraph");
  if (p.apt !== undefined && !(Array.isArray(p.apt) && p.apt.every((x) => /^[a-z0-9][a-z0-9.+-]*$/.test(x)))) out.push("apt must list Debian package names");
  if (p.setup !== undefined && !(Array.isArray(p.setup) && p.setup.every((x) => typeof x === "string"))) out.push("setup must list shell commands");
  if (p.path !== undefined && !(Array.isArray(p.path) && p.path.every((x) => typeof x === "string" && !x.includes(":")))) out.push("path must list folders");
  if (p.scope !== undefined && !(Array.isArray(p.scope) && p.scope.every((x) => typeof x === "string"))) out.push("scope must list paths");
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
    "One idea per experiment. A change stays only when the experiment tool keeps it; a discarded idea is not tried again in the same form.",
    "",
  ].join("\n");
}

export function measureScript(p, box) {
  const bench = JSON.stringify(`./${p.bench}`);
  const run = p.readings ? `exec ${bench}` : `exec python3 ${JSON.stringify(join(box, "meter.py"))} ${bench}`;
  return `#!/bin/bash\n# Written by the autoresearch box from the project's profile.\ncd "$(dirname "$0")/.."\n${run}\n`;
}

/** What the agent reads before its first experiment: the goal, the rules and how to run one. */
export function brief(p) {
  const tool = p.experiment
    ? `This project has its own experiment tool. \`autoresearch-box/run.sh experiment <arguments>\` runs \`${p.experiment} <arguments>\` in ${p.workdir}${p.instructions ? `; ${p.instructions} there says which arguments and how the loop goes. Follow it` : ""}.`
    : 'Run one experiment with `autoresearch-box/run.sh experiment run --description "what changed" --hypothesis "why it should help"`, and see where things stand with `autoresearch-box/run.sh experiment status`.';
  return [
    `Goal: ${p.goal}`,
    `Metric: ${p.metric.name}, ${p.metric.direction} is better, measured on this machine against this run's own baseline.`,
    // A project's own tool holds its own file rules, which its instructions give.
    ...(p.experiment && !p.scope?.length ? [] : [`Files you may change: ${p.scope?.length ? p.scope.join(", ") : "any file but the bench, the session document and the profile"}.`]),
    tool,
    ...(p.notes ? [p.notes] : []),
  ].join("\n");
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
    console.error("usage: profile.mjs check|apt|setup|path|session|experiment|brief|title <profile> ...");
    process.exit(2);
  }
  const p = load(path);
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
    case "experiment":
      if (p.experiment) console.log(p.experiment);
      break;
    case "brief":
      console.log(brief(p));
      break;
    case "title":
      console.log(title(p, JSON.parse(readFileSync(a, "utf8"))));
      break;
    default:
      console.error(`unknown command ${command}`);
      process.exit(2);
  }
}
