#!/usr/bin/env node
// The run store of the autoresearch loop, and the page that compares its runs.
//
//   node scripts/autoresearch-runs.mjs record <run-dir> [--model M] [--started S] [--ended S]
//        [--title T] [--note N] [--log FILE] [--sessions DIR] [--claude DIR] [--progress FILE]
//   node scripts/autoresearch-runs.mjs page [<store>]
//
// The store is AUTORESEARCH_RUNS, by default ~/.local/share/person-blur/autoresearch-runs, with one
// folder per run (scripts/autoresearch-night.sh names it after the run's branch, such as
// 20261213-0247), holding:
//   run.json      model, start and end in epoch seconds, and an optional title and note
//   log.jsonl     a copy of the run's .auto/log.jsonl
//   sessions/     pi's session files: tokens, cost, model and thinking level of every model turn
//   claude/       a Claude run's stream-json events (scripts/autoresearch-claude.sh writes them there
//                 through scripts/claude-progress.mjs): its model, and turns, tokens and cost from
//                 each claude process's result event
//   progress.log  the night script's output, read for tokens only when sessions/ is missing
// `record` merges the given fields into run.json and copies the given files in. `page` writes
// <store>/site/index.html, one self-contained page drawn from every run folder.
//
// .auto/log.jsonl outlives a run: a checkout's next run resumes its session. So a run counts only
// the experiments logged between its start and its end, and its baseline is the best kept reading
// when it began (its own baseline measurement when the session began with it).
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { pathToFileURL } from "node:url";

export function defaultStore(env = process.env) {
  if (env.AUTORESEARCH_RUNS) return env.AUTORESEARCH_RUNS;
  return join(env.XDG_DATA_HOME || join(homedir(), ".local", "share"), "person-blur", "autoresearch-runs");
}

// A run with no recorded end whose last sign of life is older than this has stopped without one,
// as when ultra-night kills the night script after its grace period.
export const RUNNING_FOR_MS = 60 * 60_000;

function jsonLines(text) {
  const out = [];
  for (const line of text.split("\n")) {
    if (line.trim() === "") continue;
    try {
      const value = JSON.parse(line);
      if (value !== null && typeof value === "object") out.push(value);
    } catch {
      // A line cut short by a run that was killed while writing it.
    }
  }
  return out;
}

const FAILED = new Set(["crash", "checks_failed"]);

/**
 * What a run did, from the text of its .auto/log.jsonl, counting the experiments logged from
 * `startMs` to `endMs` (epoch ms, both inclusive).
 */
export function summarizeLog(text, startMs = -Infinity, endMs = Infinity) {
  const lines = jsonLines(text);
  const config = lines.filter((l) => l.type === "config").at(-1) ?? {};
  const lower = (config.bestDirection ?? "lower") !== "higher";
  const better = (a, b) => (b === null ? a : lower ? Math.min(a, b) : Math.max(a, b));
  const summary = {
    metricName: config.metricName ?? null,
    metricUnit: config.metricUnit ?? "",
    direction: lower ? "lower" : "higher",
    tried: 0,
    kept: 0,
    failed: 0,
    discarded: 0,
    benchSeconds: 0,
    baseline: null,
    best: null,
    gainPct: null,
    firstMs: null,
    lastMs: null,
    points: [],
    keptChanges: [],
  };
  let segment;
  let best = null;
  let begun = false;
  for (const entry of lines) {
    if (typeof entry.status !== "string" || typeof entry.timestamp !== "number") continue;
    if (entry.segment !== segment) {
      // A new segment is a new baseline: its first kept reading.
      segment = entry.segment;
      best = null;
      if (begun) summary.baseline = null;
    }
    const metric = typeof entry.metric === "number" && !FAILED.has(entry.status) ? entry.metric : null;
    if (entry.timestamp > endMs) break;
    if (entry.timestamp < startMs) {
      if (entry.status === "keep" && metric !== null) best = better(metric, best);
      continue;
    }
    if (!begun || summary.baseline === null) summary.baseline = best;
    begun = true;
    summary.tried += 1;
    summary.firstMs ??= entry.timestamp;
    summary.lastMs = entry.timestamp;
    summary.benchSeconds += entry.timing?.runSeconds ?? 0;
    if (FAILED.has(entry.status)) summary.failed += 1;
    else if (entry.status === "discard") summary.discarded += 1;
    let status = entry.status;
    if (entry.status === "keep" && metric !== null) {
      if (best === null) {
        summary.baseline = metric;
        status = "baseline";
      } else {
        summary.kept += 1;
        summary.keptChanges.push({ metric, description: entry.description ?? "", commit: entry.commit ?? "" });
      }
      best = better(metric, best);
    }
    summary.points.push({ metric, status, description: entry.description ?? "" });
  }
  summary.best = begun ? best : null;
  if (summary.baseline !== null && summary.best !== null) {
    const change = lower ? summary.baseline - summary.best : summary.best - summary.baseline;
    summary.gainPct = (change / summary.baseline) * 100;
  }
  return summary;
}

/** Model, thinking level, turns, tokens and cost from the texts of a run's pi session files. */
export function summarizeSessions(texts) {
  const out = { model: null, thinking: [], turns: 0, tokensIn: 0, tokensOut: 0, costUsd: 0 };
  for (const text of texts) {
    for (const entry of jsonLines(text)) {
      if (entry.type === "model_change" && entry.modelId) {
        out.model = entry.provider ? `${entry.provider}/${entry.modelId}` : entry.modelId;
      } else if (entry.type === "thinking_level_change" && entry.thinkingLevel) {
        if (!out.thinking.includes(entry.thinkingLevel)) out.thinking.push(entry.thinkingLevel);
      } else if (entry.type === "message" && entry.message?.role === "assistant") {
        const usage = entry.message.usage ?? {};
        out.turns += 1;
        // As scripts/pi-progress.mjs counts them: every token the turn read, cached or not.
        out.tokensIn += (usage.input ?? 0) + (usage.cacheRead ?? 0) + (usage.cacheWrite ?? 0);
        out.tokensOut += usage.output ?? 0;
        out.costUsd += usage.cost?.total ?? 0;
      }
    }
  }
  return out;
}

/** Model, turns, tokens and cost from the texts of a Claude run's stream-json event files. */
export function summarizeClaude(texts) {
  const out = { model: null, thinking: [], turns: 0, tokensIn: 0, tokensOut: 0, costUsd: 0 };
  for (const text of texts) {
    const events = jsonLines(text);
    const init = events.find((e) => e.type === "system" && e.subtype === "init" && e.model);
    if (init) out.model = `claude/${init.model}`;
    const result = events.findLast((e) => e.type === "result");
    if (result) {
      const usage = result.usage ?? {};
      out.turns += result.num_turns ?? 0;
      out.tokensIn += (usage.input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0) + (usage.cache_creation_input_tokens ?? 0);
      out.tokensOut += usage.output_tokens ?? 0;
      out.costUsd += result.total_cost_usd ?? 0;
      continue;
    }
    // A claude process that was stopped before its result: its turns and tokens, but no cost.
    const turns = new Map();
    for (const e of events) if (e.type === "assistant" && e.message?.id) turns.set(e.message.id, e.message.usage ?? {});
    for (const usage of turns.values()) {
      out.turns += 1;
      out.tokensIn += (usage.input_tokens ?? 0) + (usage.cache_read_input_tokens ?? 0) + (usage.cache_creation_input_tokens ?? 0);
      out.tokensOut += usage.output_tokens ?? 0;
    }
  }
  return out;
}

const TURN_END = /turn end \([^,]+, [^,]+, (\d+) tokens in, (\d+) out\)/;

/** Turns and tokens from the turn end lines scripts/pi-progress.mjs prints. */
export function summarizeProgress(text) {
  const out = { turns: 0, tokensIn: 0, tokensOut: 0 };
  for (const line of text.split("\n")) {
    const m = TURN_END.exec(line);
    if (!m) continue;
    out.turns += 1;
    out.tokensIn += Number(m[1]);
    out.tokensOut += Number(m[2]);
  }
  return out;
}

function readText(path) {
  return existsSync(path) ? readFileSync(path, "utf8") : null;
}

function sessionFiles(dir) {
  if (!existsSync(dir)) return [];
  const files = [];
  for (const name of readdirSync(dir).sort()) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) files.push(...sessionFiles(path));
    else if (name.endsWith(".jsonl")) files.push(path);
  }
  return files;
}

/** Everything the page shows of one run folder, at time `nowMs`. */
export function summarizeRun(dir, nowMs = Date.now()) {
  const run = JSON.parse(readText(join(dir, "run.json")) ?? "{}");
  const startMs = typeof run.started === "number" ? run.started * 1000 : -Infinity;
  const endMs = typeof run.ended === "number" ? run.ended * 1000 : Infinity;
  const logText = readText(join(dir, "log.jsonl"));
  const log = summarizeLog(logText ?? "", startMs, endMs);
  const piFiles = sessionFiles(join(dir, "sessions"));
  const claudeFiles = sessionFiles(join(dir, "claude"));
  const files = [...piFiles, ...claudeFiles];
  let usage = null;
  let usageFrom = null;
  if (piFiles.length > 0) {
    usage = summarizeSessions(piFiles.map((f) => readFileSync(f, "utf8")));
    usageFrom = "sessions";
  } else if (claudeFiles.length > 0) {
    usage = summarizeClaude(claudeFiles.map((f) => readFileSync(f, "utf8")));
    usageFrom = "claude";
  } else {
    const progress = readText(join(dir, "progress.log"));
    if (progress !== null) {
      usage = { ...summarizeProgress(progress), model: null, thinking: [], costUsd: null };
      usageFrom = "progress";
    }
  }
  const model = usage?.model ?? run.model ?? null;
  const thinking = usage?.thinking?.length ? usage.thinking : run.thinking ? [run.thinking] : [];
  let costUsd = usage?.costUsd ?? null;
  // A local model costs no money per token; the machine's time is the run's time.
  if (costUsd === null && typeof model === "string" && model.startsWith("ollama-local/")) costUsd = 0;
  const lastSign = Math.max(
    log.lastMs ?? -Infinity,
    startMs,
    ...files.map((f) => statSync(f).mtimeMs),
    ...["log.jsonl", "run.json"].filter((n) => existsSync(join(dir, n))).map((n) => statSync(join(dir, n)).mtimeMs),
  );
  let state = "finished";
  let shownEndMs = endMs;
  if (endMs === Infinity) {
    state = nowMs - lastSign <= RUNNING_FOR_MS ? "running" : "stopped";
    shownEndMs = state === "running" ? nowMs : lastSign;
  }
  return {
    id: basename(dir),
    title: run.title ?? null,
    note: run.note ?? null,
    model,
    local: typeof model === "string" && model.startsWith("ollama-local/"),
    thinking,
    startMs: Number.isFinite(startMs) ? startMs : log.firstMs,
    endMs: Number.isFinite(shownEndMs) ? shownEndMs : log.lastMs,
    state,
    turns: usage?.turns ?? null,
    tokensIn: usage?.tokensIn ?? null,
    tokensOut: usage?.tokensOut ?? null,
    costUsd,
    usageFrom,
    ...log,
  };
}

export function summarizeStore(store, nowMs = Date.now()) {
  if (!existsSync(store)) return [];
  return readdirSync(store)
    .filter((name) => existsSync(join(store, name, "run.json")))
    .map((name) => summarizeRun(join(store, name), nowMs))
    .sort((a, b) => (b.startMs ?? 0) - (a.startMs ?? 0));
}

// ---------------------------------------------------------------------------------------------
// The page

const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

function fmtDuration(ms) {
  if (ms === null || !Number.isFinite(ms)) return "–";
  const min = Math.round(ms / 60_000);
  if (min < 60) return `${min} min`;
  return `${Math.floor(min / 60)} h ${String(min % 60).padStart(2, "0")} min`;
}

function fmtTokens(n) {
  if (n === null) return "–";
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} M`;
  if (n >= 1e3) return `${Math.round(n / 1e3)} k`;
  return String(n);
}

function fmtCost(run) {
  if (run.costUsd === null) return "unknown";
  if (run.costUsd === 0) return run.local ? "$0, local" : "$0";
  return run.costUsd < 0.01 ? "under 1¢" : `$${run.costUsd.toFixed(2)}`;
}

// The loop keeps a change only past a 0.5% margin and a reading repeats to about 0.16%, so one
// decimal is all a gain can claim.
const fmtGain = (run) => (run.gainPct === null ? "–" : `${run.gainPct.toFixed(1)}%`);

const fmtMetric = (v, unit) => (v === null ? "–" : `${v.toFixed(2)}${unit ? ` ${unit}` : ""}`);

function modelName(run) {
  if (!run.model) return "unknown model";
  const [provider, ...rest] = run.model.split("/");
  const name = rest.length ? rest.join("/") : provider;
  return run.local ? `${name} (local)` : name;
}

function effort(run) {
  const thinking = run.thinking.length ? `thinking ${run.thinking.join(", ")}` : "thinking not recorded";
  return run.turns === null ? thinking : `${thinking}; ${run.turns} turns`;
}

function makeTime(zone) {
  const day = new Intl.DateTimeFormat("en-US", { timeZone: zone, weekday: "short", month: "short", day: "numeric" });
  const clock = new Intl.DateTimeFormat("en-US", { timeZone: zone, hour: "numeric", minute: "2-digit" });
  return {
    day: (ms) => day.format(ms),
    clock: (ms) => clock.format(ms),
    span(run) {
      if (run.startMs === null) return "time not recorded";
      const end = run.state === "running" ? "now" : run.endMs === null ? "?" : clock.format(run.endMs);
      const nextDay = run.endMs !== null && day.format(run.endMs) !== day.format(run.startMs) && run.state !== "running";
      return `${day.format(run.startMs)}, ${clock.format(run.startMs)} to ${nextDay ? `${day.format(run.endMs)}, ` : ""}${end}`;
    },
  };
}

const runTitle = (run, time) => run.title ?? (run.startMs === null ? run.id : `${time.day(run.startMs)}, ${time.clock(run.startMs)}`);

// One run's experiments in order: each reading as a dot, the best kept reading as a step line,
// the baseline as a dashed line, failed experiments as crosses under the plot.
function experimentChart(run) {
  const readings = run.points.filter((p) => p.metric !== null).map((p) => p.metric);
  if (run.points.length === 0) return `<p class="muted">No experiment logged.</p>`;
  const W = 360;
  const H = 150;
  const left = 44;
  const right = 8;
  const top = 10;
  const plotBottom = 112;
  const failRow = 128;
  const n = run.points.length;
  const values = readings.length ? [...readings].sort((a, b) => a - b) : [0];
  let lo = values[0];
  // One wild reading would flatten the rest: when the highest is further above the next one than
  // half the rest's spread, the scale stops at the next one and it sits on the edge, off the scale.
  const [top1, top2] = [values.at(-1), values.at(-2)];
  let hi = values.length > 2 && top1 - top2 > (top2 - lo) / 2 ? top2 : top1;
  hi = Math.max(hi, run.baseline ?? -Infinity);
  if (hi - lo < 0.2) {
    lo -= 0.1;
    hi += 0.1;
  }
  const pad = (hi - lo) * 0.08;
  lo -= pad;
  hi += pad;
  const x = (i) => left + (n === 1 ? (W - left - right) / 2 : (i / (n - 1)) * (W - left - right));
  const y = (v) => top + ((hi - Math.min(v, hi)) / (hi - lo)) * (plotBottom - top);
  const parts = [];
  parts.push(`<line class="axis" x1="${left}" y1="${plotBottom}" x2="${W - right}" y2="${plotBottom}"/>`);
  for (const v of readings.length ? [hi - pad, lo + pad] : []) {
    parts.push(`<text class="tick" x="${left - 4}" y="${(y(v) + 4).toFixed(1)}" text-anchor="end">${v.toFixed(2)}</text>`);
  }
  if (run.baseline !== null) {
    const yb = y(run.baseline).toFixed(1);
    parts.push(`<line class="base" x1="${left}" y1="${yb}" x2="${W - right}" y2="${yb}"/>`);
  }
  // The best line starts with the run only when its baseline came from before it.
  let best = run.points.some((p) => p.status === "baseline") ? null : run.baseline;
  let path = "";
  run.points.forEach((p, i) => {
    if (p.status === "baseline") best = p.metric;
    else if (p.status === "keep") best = p.metric;
    if (best === null) return;
    const px = x(i).toFixed(1);
    const py = y(best).toFixed(1);
    path += path === "" ? `M${px},${py}` : `H${px}V${py}`;
  });
  if (path) parts.push(`<path class="best" d="${path}"/>`);
  run.points.forEach((p, i) => {
    const px = x(i);
    const label = `${i + 1}: ${p.status}${p.metric === null ? "" : ` ${p.metric}`}: ${p.description}`;
    if (p.metric === null) {
      const d = 3.5;
      parts.push(
        `<path class="fail" d="M${(px - d).toFixed(1)},${failRow - d}L${(px + d).toFixed(1)},${failRow + d}M${(px - d).toFixed(1)},${failRow + d}L${(px + d).toFixed(1)},${failRow - d}"><title>${esc(label)}</title></path>`,
      );
    } else {
      const cls = p.status === "keep" || p.status === "baseline" ? "kept" : "tried";
      if (p.metric > hi) {
        const py = y(p.metric);
        parts.push(`<path class="off" d="M${(px - 4).toFixed(1)},${(py + 3).toFixed(1)}L${px.toFixed(1)},${(py - 4).toFixed(1)}L${(px + 4).toFixed(1)},${(py + 3).toFixed(1)}Z"><title>${esc(label)}</title></path>`);
        return;
      }
      parts.push(`<circle class="${cls}" cx="${px.toFixed(1)}" cy="${y(p.metric).toFixed(1)}" r="${cls === "kept" ? 4.5 : 3}"><title>${esc(label)}</title></circle>`);
    }
  });
  parts.push(`<text class="tick" x="${left}" y="${H - 4}">1</text>`);
  parts.push(`<text class="tick" x="${W - right}" y="${H - 4}" text-anchor="end">${n}</text>`);
  parts.push(`<text class="tick" x="${(left + W - right) / 2}" y="${H - 4}" text-anchor="middle">experiment</text>`);
  const alt = `${n} experiments; baseline ${fmtMetric(run.baseline, run.metricUnit)}, best ${fmtMetric(run.best, run.metricUnit)}`;
  return `<figure class="chart"><svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="${esc(alt)}">${parts.join("")}</svg>
<figcaption><span class="key kept"></span>kept <span class="key tried"></span>discarded <span class="key fail">×</span>failed <span class="key base"></span>baseline${readings.some((v) => v > hi) ? ` <span class="key off">▲</span>off the scale` : ""}</figcaption></figure>`;
}

function gainBars(runs, time) {
  const max = Math.max(0, ...runs.map((r) => r.gainPct ?? 0));
  const rows = runs.map((run) => {
    const width = max > 0 && run.gainPct > 0 ? Math.max(2, (run.gainPct / max) * 100) : 0;
    return `<li><span class="bar-label">${esc(runTitle(run, time))} <span class="muted">${esc(modelName(run))}</span></span>
<span class="bar-track"><span class="bar" style="width:${width.toFixed(1)}%"></span><span class="bar-value">${esc(run.gainPct === null ? "no baseline" : fmtGain(run))}</span></span></li>`;
  });
  return `<ul class="bars">${rows.join("\n")}</ul>`;
}

function compareTable(runs, time) {
  // Gain, time and expense first: they fit beside the run column on a phone.
  const head = ["Gain", "Time", "Expense", "Kept", "Tried", "Failed", "Tokens in / out", "Effort", "Baseline", "Best"];
  const rows = runs.map((run) => {
    const cells = [
      fmtGain(run),
      fmtDuration(run.startMs === null || run.endMs === null ? null : run.endMs - run.startMs),
      fmtCost(run),
      run.kept,
      run.tried,
      run.failed,
      `${fmtTokens(run.tokensIn)} / ${fmtTokens(run.tokensOut)}`,
      effort(run),
      fmtMetric(run.baseline, ""),
      fmtMetric(run.best, ""),
    ];
    return `<tr><th scope="row"><a href="#run-${esc(run.id)}">${esc(runTitle(run, time))}</a><small>${esc(modelName(run))}</small></th>${cells
      .map((c) => `<td>${esc(c)}</td>`)
      .join("")}</tr>`;
  });
  return `<div class="scroll"><table><thead><tr><th scope="col">Run</th>${head.map((h) => `<th scope="col">${h}</th>`).join("")}</tr></thead>
<tbody>${rows.join("\n")}</tbody></table></div>`;
}

function gainWords(run) {
  if (run.baseline === null) return "no baseline was measured";
  if (!(run.gainPct > 0)) return `kept only its baseline, ${fmtMetric(run.baseline, run.metricUnit)}`;
  const better = run.direction === "lower" ? "lower" : "higher";
  return `${better} than its baseline: ${fmtMetric(run.baseline, "")} to ${fmtMetric(run.best, run.metricUnit)}`;
}

function runCard(run, time) {
  const unit = run.metricUnit;
  const facts = [
    ["Model", modelName(run)],
    ["Effort", effort(run)],
    ["Time", `${fmtDuration(run.startMs === null || run.endMs === null ? null : run.endMs - run.startMs)}, ${fmtDuration(run.benchSeconds * 1000)} of it benchmarking`],
    ["Expense", `${fmtCost(run)}; ${fmtTokens(run.tokensIn)} tokens in, ${fmtTokens(run.tokensOut)} out`],
    ["Experiments", `${run.tried} logged: ${run.tried - run.kept - run.discarded - run.failed} baseline, ${run.kept} kept, ${run.discarded} discarded, ${run.failed} failed`],
    ["Baseline", fmtMetric(run.baseline, unit)],
    ["Best kept", fmtMetric(run.best, unit)],
  ];
  const kept = run.keptChanges.length
    ? `<h4>Kept changes</h4><ol class="kept-list">${run.keptChanges
        .map((k) => `<li><b>${esc(fmtMetric(k.metric, unit))}</b> ${esc(k.description)}</li>`)
        .join("")}</ol>`
    : "";
  const state = run.state === "finished" ? "" : `<span class="chip ${run.state}">${run.state === "running" ? "running" : "stopped, no end recorded"}</span>`;
  return `<article class="run" id="run-${esc(run.id)}">
<header><h3>${esc(runTitle(run, time))}</h3>${state}</header>
<p class="span muted">${esc(time.span(run))}</p>
<p class="gain"><span class="big">${esc(run.gainPct !== null && run.gainPct > 0 ? fmtGain(run) : "no gain")}</span> <span class="muted">${esc(gainWords(run))}</span></p>
${run.note ? `<p class="note">${esc(run.note)}</p>` : ""}
<dl>${facts.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>
${experimentChart(run)}
${kept}
</article>`;
}

const STYLE = `
:root{color-scheme:light;--bg:#fff;--card:#f6f6f4;--fg:#191919;--fg2:#666;--line:#e2e2de;--accent:#257de0;--fail:#ec4647;--track:#e9e9e5}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#111;--card:#1c1c1c;--fg:#efefef;--fg2:#9c9c9c;--line:#333;--accent:#338ced;--fail:#eb6263;--track:#2a2a2a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;-webkit-text-size-adjust:100%}
main{max-width:960px;margin:0 auto;padding:16px 14px 40px}
h1{font-size:22px;margin:4px 0 4px}h2{font-size:17px;margin:28px 0 8px}h3{font-size:16px;margin:0}h4{font-size:14px;margin:14px 0 6px}
p{margin:6px 0}.muted{color:var(--fg2)}
.bars{list-style:none;margin:0;padding:0}.bars li{margin:0 0 10px}
.bar-label{display:block;font-size:14px}
.bar-track{display:flex;align-items:center;gap:8px;height:22px}
.bar{display:block;height:14px;background:var(--accent);border-radius:0 4px 4px 0;max-width:calc(100% - 90px)}
.bar-value{font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;min-width:100%}
th,td{padding:7px 10px;text-align:left;white-space:nowrap;border-bottom:1px solid var(--line)}
thead th{color:var(--fg2);font-weight:600}
tbody th{position:sticky;left:0;background:var(--bg);font-weight:600;box-shadow:1px 0 0 var(--line);white-space:normal;min-width:120px;max-width:150px}
tbody th a{color:inherit;text-decoration:none}tbody th small{display:block;font-weight:400;color:var(--fg2)}
thead th:first-child{position:sticky;left:0;background:var(--bg);box-shadow:1px 0 0 var(--line)}
tbody tr:last-child th,tbody tr:last-child td{border-bottom:0}
.run{background:var(--card);border-radius:10px;padding:14px;margin:0 0 14px}
.run header{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
.chip{font-size:12px;padding:2px 8px;border-radius:10px;border:1px solid var(--line);color:var(--fg2)}
.chip.running{color:var(--accent);border-color:var(--accent)}
.gain{margin:10px 0}.big{font-size:28px;font-weight:650;font-variant-numeric:tabular-nums;margin-right:4px}
.note{border-left:3px solid var(--accent);padding-left:8px}
dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 12px;margin:10px 0;font-size:14px}
dt{color:var(--fg2)}dd{margin:0;font-variant-numeric:tabular-nums}
.chart{margin:10px 0 0}.chart svg{display:block;max-width:560px}
.chart figcaption{font-size:12px;color:var(--fg2);display:flex;flex-wrap:wrap;gap:4px 10px;align-items:center}
.axis{stroke:var(--line);stroke-width:1}
.tick{fill:var(--fg2);font-size:11px}
.base{stroke:var(--fg2);stroke-width:1.5;stroke-dasharray:6 4}
.best{fill:none;stroke:var(--accent);stroke-width:2;stroke-linejoin:round}
circle.kept{fill:var(--accent);stroke:var(--card);stroke-width:2}
circle.tried{fill:none;stroke:var(--fg2);stroke-width:1.5}
path.off{fill:var(--fg2)}
path.fail{stroke:var(--fail);stroke-width:1.8;stroke-linecap:round}
.key{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}
.key.kept{background:var(--accent)}.key.tried{border:1.5px solid var(--fg2)}
.key.fail{width:auto;height:auto;border-radius:0;color:var(--fail);font-weight:700;margin-right:2px}
.key.off{width:auto;height:auto;border-radius:0;color:var(--fg2);font-size:10px;margin-right:2px}
.key.base{width:16px;height:0;border-radius:0;border-top:1.5px dashed var(--fg2)}
.kept-list{margin:0;padding-left:22px;font-size:14px}.kept-list li{margin:0 0 4px}
`;

/** The whole page, at time `nowMs`, with times shown in `zone` (default: this computer's). */
export function renderPage(runs, nowMs = Date.now(), zone = undefined) {
  const time = makeTime(zone);
  const unit = runs.find((r) => r.metricUnit)?.metricUnit ?? "";
  const metric = runs.find((r) => r.metricName)?.metricName ?? "the metric";
  const body = runs.length
    ? `<h2>Gain against each run's baseline</h2>
${gainBars(runs, time)}
<h2>Side by side</h2>
<p class="muted">Readings in ${esc(unit || "units")} of ${esc(metric)}. Scroll the table sideways.</p>
${compareTable(runs, time)}
<h2>Each run</h2>
${runs.map((r) => runCard(r, time)).join("\n")}`
    : `<p>No run recorded yet.</p>`;
  return `<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Person-blur autoresearch runs</title>
<style>${STYLE}</style></head>
<body><main>
<h1>Person-blur autoresearch runs</h1>
<p class="muted">Each run is one autoresearch loop: a model proposes code changes, the benchmark measures ${esc(metric)} (lower is better), and a change is kept only when it beats the best kept reading by the session's margin. Updated ${esc(time.day(nowMs))}, ${esc(time.clock(nowMs))}.</p>
${body}
</main></body></html>
`;
}

// ---------------------------------------------------------------------------------------------
// The command line

function parseArgs(args) {
  const out = { _: [] };
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a.startsWith("--")) {
      if (i + 1 >= args.length) throw new Error(`${a} needs a value`);
      out[a.slice(2)] = args[++i];
    } else out._.push(a);
  }
  return out;
}

function writeAtomic(path, text) {
  writeFileSync(`${path}.tmp`, text);
  renameSync(`${path}.tmp`, path);
}

/** Merges fields into a run folder's run.json and copies files into it. */
export function record(dir, opts) {
  mkdirSync(dir, { recursive: true });
  const path = join(dir, "run.json");
  const run = JSON.parse(readText(path) ?? "{}");
  for (const key of ["model", "title", "note", "thinking"]) if (opts[key] !== undefined) run[key] = opts[key];
  for (const key of ["started", "ended"]) {
    if (opts[key] === undefined) continue;
    const seconds = Number(opts[key]);
    if (!Number.isFinite(seconds)) throw new Error(`--${key} takes epoch seconds, not ${opts[key]}`);
    run[key] = seconds;
  }
  writeAtomic(path, `${JSON.stringify(run, null, 2)}\n`);
  if (opts.log !== undefined && existsSync(opts.log)) copyFileSync(opts.log, join(dir, "log.jsonl"));
  if (opts.progress !== undefined) copyFileSync(opts.progress, join(dir, "progress.log"));
  if (opts.sessions !== undefined) {
    mkdirSync(join(dir, "sessions"), { recursive: true });
    for (const file of sessionFiles(opts.sessions)) copyFileSync(file, join(dir, "sessions", basename(file)));
  }
  if (opts.claude !== undefined) {
    mkdirSync(join(dir, "claude"), { recursive: true });
    for (const file of sessionFiles(opts.claude)) copyFileSync(file, join(dir, "claude", basename(file)));
  }
}

/** Writes <store>/site/index.html. */
export function writePage(store, nowMs = Date.now()) {
  const site = join(store, "site");
  mkdirSync(site, { recursive: true });
  const path = join(site, "index.html");
  writeAtomic(path, renderPage(summarizeStore(store, nowMs), nowMs));
  return path;
}

function main(argv) {
  const [command, ...rest] = argv;
  const opts = parseArgs(rest);
  if (command === "record" && opts._.length === 1) {
    record(opts._[0], opts);
  } else if (command === "page" && opts._.length <= 1) {
    console.log(writePage(opts._[0] ?? defaultStore()));
  } else {
    console.error("usage: autoresearch-runs.mjs record <run-dir> [--model M] [--started S] [--ended S] [--title T] [--note N] [--thinking L] [--log FILE] [--sessions DIR] [--claude DIR] [--progress FILE]");
    console.error("       autoresearch-runs.mjs page [<store>]");
    process.exit(2);
  }
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) main(process.argv.slice(2));
