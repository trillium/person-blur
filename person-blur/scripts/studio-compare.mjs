#!/usr/bin/env node
// The verdict on a pull request that the Studio bench comments (.github/workflows/studio-bench.yml),
// written from results/ab.json, which scripts/bench-ab.mjs left after timing the pull request's head in
// turn with the commit it started from:
//
//   node scripts/studio-compare.mjs results       writes results/verdict.md and prints it
//
// Three answers, each from this run's own pairs and never from a number stored on another day or Mac:
//   work       less work, more work or the same: M instructions per frame, base against head. A change
//              counts only when it exceeds WORK_MARGIN_PCT and how far each side's second-lowest count sits above
//              its lowest, so a side whose lowest count does not repeat needs a larger gain to count.
//   time       faster, slower, the same speed or unsettled: bench-ab's verdict on unpaced frame times,
//              given only when the pairs agree on it.
//   disturbed  whether heat or waiting for a core marked any run.
// It informs only; the job passes whatever it says.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** The loop's keep margin (scripts/studio-verdict.mjs KEEP_RATIO), as a percent of work. */
export const WORK_MARGIN_PCT = 0.5;

const sides = ["base", "head"];
const round1 = (n) => n.toFixed(1);
const signed = (pct) => `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;

/**
 * Percent between each side's lowest and second-lowest count across the pairs, the larger of the two.
 * Load only ever adds to a count, so the lowest is the estimate and how far the next one sits above it says
 * how well it repeats; the highest count says only how loaded the Mac was once (one Studio run's read 25%).
 */
function countSpreadPct(runs) {
  return Math.max(
    ...sides.map((side) => {
      const counts = runs.map((pair) => pair[side]?.instructions_m_per_frame).filter(Number.isFinite).sort((x, y) => x - y);
      return counts.length < 2 ? 0 : (counts[1] / counts[0] - 1) * 100;
    }),
  );
}

/** Less work, more work or the same, from one variant of ab.json. */
export function workVerdict({ instructions, runs = [] }) {
  if (!instructions || !Number.isFinite(instructions.base) || !Number.isFinite(instructions.head)) return { verdict: "not measured" };
  const spread = countSpreadPct(runs);
  const margin = Math.max(WORK_MARGIN_PCT, spread);
  const { base, head, change_pct: change } = instructions;
  const verdict = change <= -margin ? "less work" : change >= margin ? "more work" : "the same work";
  return { verdict, change_pct: change, base, head, spread_pct: spread, margin_pct: margin };
}

const TIMES = { faster: "faster", slower: "slower", same: "the same speed", unsettled: "unsettled" };

/** What marked the runs of one variant: the reasons bench-ab kept in each run's `disturbed`. */
export function disturbance({ runs = [], disturbed: pairs = 0, pairs: total = 0 }) {
  const reasons = new Set();
  const replayReasons = new Set();
  let replayed = 0;
  for (const pair of runs) {
    for (const side of sides) {
      const run = pair[side];
      if (run?.replays) replayed += 1;
      for (const reason of run?.replayed_for ?? []) replayReasons.add(reason);
      for (const reason of run?.disturbed ?? []) reasons.add(reason);
    }
  }
  return { pairs, total, replayed, reasons: [...reasons], replayReasons: [...replayReasons] };
}

function disturbedText({ pairs, total, replayed, reasons, replayReasons }) {
  const again = replayed > 0 ? `${replayed} runs were disturbed (${replayReasons.join(", ")}) and played again` : "";
  if (pairs > 0) return `${pairs} of ${total} pairs still had a disturbed run after replays and were left out of the frame times (${reasons.join(", ")})${again ? `; ${again}` : ""}`;
  if (replayed > 0) return `${again} clean`;
  return "no run was disturbed by heat or waiting";
}

/** The comment text for people, from ab.json parsed. */
export function comment(ab) {
  const results = ab?.results ?? [];
  if (results.length === 0) return "The Studio did not measure this change: no variant was timed.\n";
  const lines = [];
  for (const variant of results) {
    const work = workVerdict(variant);
    const disturbed = disturbance(variant);
    const time = TIMES[variant.verdict] ?? "unsettled";
    const speed = time === "unsettled" ? "speed unsettled" : time;
    const workWords = work.verdict === "not measured" ? "work not measured" : work.verdict;
    const countLine = work.verdict === "not measured"
      ? "the instruction counts are missing"
      : `${signed(work.change_pct)}, ${work.base.toFixed(2)} → ${work.head.toFixed(2)} M instructions per frame (${round1(work.margin_pct)}% margin, set by ${work.margin_pct > WORK_MARGIN_PCT ? "how far this side's second-lowest count sits above its lowest" : "the loop's keep rule"})`;
    const timeLine = variant.time
      ? `${signed(variant.time.change_pct)}${variant.time.range_pct ? ` (${variant.time.range_pct.map(signed).join(" to ")} across ${variant.timed} timed of ${variant.pairs} pairs)` : ""}, ${variant.time.base.toFixed(2)} → ${variant.time.head.toFixed(2)} ms`
      : `no clean pair to time, of ${variant.pairs}`;
    lines.push(
      `**${variant.variant}: ${workWords}, ${speed}.**`,
      "",
      `- Work: ${countLine}.`,
      `- Frame time, unpaced, fastest 5%: ${timeLine}.`,
      `- Disturbance: ${disturbedText(disturbed)}.`,
      "",
    );
  }
  return lines.join("\n");
}

function main() {
  const [dir, ...extra] = process.argv.slice(2);
  if (!dir || extra.length > 0) {
    console.error("usage: studio-compare.mjs <results folder>");
    process.exit(2);
  }
  const file = join(dir, "ab.json");
  const text = existsSync(file) ? comment(JSON.parse(readFileSync(file, "utf8"))) : "";
  if (text === "") return;
  writeFileSync(join(dir, "verdict.md"), text);
  console.log(text);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
