#!/usr/bin/env node
// The run's summary, for the pull request, the bead comment and the job's page:
//
//   node autoresearch-box/summary.mjs <run-dir> <workdir> <profile.json>
//
// Writes <run-dir>/public/summary.md and summary.json. Every reading is compared with the
// baseline this run measured on this box: the first kept experiment of a log that started empty
// here. Nothing is compared with another machine, since the same build reads differently on two
// machines of one kind.
//
// The readings are the profile's own (readings.cpu, readings.memory, readings.wall name METRIC
// lines of its bench), or the box meter's (box_cpu_s, box_peak_rss_mb, box_wall_s) when the
// profile names none. The summary names the bead and the brief's sha256, never the brief's words.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { experiments } from "./loop.mjs";

export const METER_READINGS = { cpu: "box_cpu_s", memory: "box_peak_rss_mb", wall: "box_wall_s" };

function reading(entry, name) {
  if (!name) return null;
  if (name === entry.metricName) return entry.metric;
  const value = entry.metrics?.[name];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** Percent change from base to value, rounded to 0.1; null when either is missing or base is 0. */
export function change(base, value) {
  if (typeof base !== "number" || typeof value !== "number" || base === 0) return null;
  return Math.round(((value - base) / base) * 1000) / 10;
}

export function summarize(entries, profile, extra = {}) {
  const metric = profile.metric.name;
  const readings = profile.readings ?? METER_READINGS;
  const counts = {};
  for (const e of entries) counts[e.status] = (counts[e.status] ?? 0) + 1;
  const baseline = entries.find((e) => e.status === "keep" && Number.isFinite(e.metric)) ?? null;
  const row = (e) => {
    const values = {
      [metric]: e.metric,
      cpu: reading(e, readings.cpu),
      memory: reading(e, readings.memory),
      wall: reading(e, readings.wall),
    };
    const base = baseline && {
      [metric]: baseline.metric,
      cpu: reading(baseline, readings.cpu),
      memory: reading(baseline, readings.memory),
      wall: reading(baseline, readings.wall),
    };
    return {
      run: e.run ?? null,
      commit: e.commit ?? null,
      status: e.status,
      description: String(e.description ?? "").replace(/\s+/g, " ").trim(),
      values,
      vsBaseline: base ? Object.fromEntries(Object.keys(values).map((k) => [k, change(base[k], values[k])])) : null,
    };
  };
  const kept = entries.filter((e) => e.status === "keep" && e !== baseline).map(row);
  const better = (a, b) => (profile.metric.direction === "higher" ? a > b : a < b);
  let best = null;
  for (const k of kept) if (best === null || better(k.values[metric], best.values[metric])) best = k;
  if (best && baseline && !better(best.values[metric], baseline.metric)) best = null;
  return {
    metric: { ...profile.metric, readings },
    experiments: entries.length,
    counts,
    baseline: baseline ? row(baseline) : null,
    kept,
    best,
    ...extra,
  };
}

const fmt = (v) => (typeof v === "number" ? String(Math.round(v * 1000) / 1000) : "-");
const pct = (v) => (typeof v === "number" ? `${v > 0 ? "+" : ""}${v}%` : "-");

export function markdown(s) {
  const lines = ["## Autoresearch run", ""];
  if (s.bead) lines.push(`Brief: bead \`${s.bead.id}\`, sha256 \`${s.bead.brief_sha256}\` (${s.bead.brief_bytes} bytes).`, "");
  lines.push(
    `${s.experiments} experiments: ${Object.entries(s.counts).map(([k, v]) => `${v} ${k}`).join(", ") || "none"}.`,
    s.loop ? `Spent $${s.loop.spentUsd.toFixed(2)} of $${s.loop.budgetUsd}; stopped because ${s.loop.stopReason}. Planner ${s.loop.planner}, worker ${s.loop.worker}.` : "",
    "",
  );
  if (!s.baseline) {
    lines.push("No baseline was measured, so nothing can be compared.");
    return lines.filter((l, i, all) => l !== "" || all[i - 1] !== "").join("\n") + "\n";
  }
  const m = s.metric.name;
  lines.push(
    `Every figure is compared with this run's baseline, measured on the same machine before any change. ${m} decides; ${s.metric.direction} is better.`,
    "",
    `| Experiment | ${m} | CPU (${s.metric.readings.cpu}) | Peak memory (${s.metric.readings.memory}) | Wall (${s.metric.readings.wall}) |`,
    "| --- | --- | --- | --- | --- |",
    `| Baseline | ${fmt(s.baseline.values[m])} | ${fmt(s.baseline.values.cpu)} | ${fmt(s.baseline.values.memory)} | ${fmt(s.baseline.values.wall)} |`,
  );
  for (const k of s.kept) {
    const v = k.values;
    const d = k.vsBaseline;
    lines.push(`| ${k.description.slice(0, 80) || k.commit || "kept"} | ${fmt(v[m])} (${pct(d[m])}) | ${fmt(v.cpu)} (${pct(d.cpu)}) | ${fmt(v.memory)} (${pct(d.memory)}) | ${fmt(v.wall)} (${pct(d.wall)}) |`);
  }
  lines.push("", s.best ? `Best: ${s.best.description || s.best.commit}, ${m} ${pct(s.best.vsBaseline[m])} against the baseline.` : "No experiment beat the baseline.");
  return lines.join("\n") + "\n";
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const [runDir, workdir, profilePath] = process.argv.slice(2);
  if (!runDir || !workdir || !profilePath) {
    console.error("usage: summary.mjs <run-dir> <workdir> <profile.json>");
    process.exit(2);
  }
  const optional = (path) => (existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null);
  const profile = JSON.parse(readFileSync(profilePath, "utf8"));
  const s = summarize(experiments(join(workdir, ".auto", "log.jsonl")), profile, {
    bead: optional(join(runDir, "private", "bead.json")),
    loop: optional(join(runDir, "loop.json")),
  });
  mkdirSync(join(runDir, "public"), { recursive: true });
  writeFileSync(join(runDir, "public", "summary.json"), JSON.stringify(s, null, 2) + "\n");
  writeFileSync(join(runDir, "public", "summary.md"), markdown(s));
  process.stdout.write(markdown(s));
}
