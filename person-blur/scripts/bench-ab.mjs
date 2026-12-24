#!/usr/bin/env node
// Times one commit against another on this machine, in turn, so that load cannot decide the answer
// (README, "Measuring on a busy machine"):
//
//   node scripts/bench-ab.mjs --base main --head HEAD --out results [--only baseline,cpu] [--work folder]
//                          [--minutes N]
//
// It plays the clip to base and to head in pairs, one right after the other, the order alternating,
// and looks only at the change within each pair: load that lasts longer than the few seconds of a
// pair falls on both. The answer is the median over the pairs, given only once the pairs agree on it;
// a comparison still open after MAX_PAIRS or --minutes (default MAX_MINUTES; the quick and try jobs pass 8,
// to end inside their 15-minute job) is "unsettled" and decides nothing.
//
// Within a run it reads the fastest twentieth of the frames: under load most frames wait for a
// processor, and how long says nothing of the code. That holds only without pauses (--unpaced). Between
// paced frames an idle Mac lowers its clock and a busy one does not, so paced frames read faster under
// load and the fastest are the most loaded ones. A pair whose fastest frames ran at different clocks is
// left out, and no run is picked for being fast.
//
// The bench marks a run disturbed when it waited for a core, ran off the performance cores or the Mac's
// heat level rose (`disturbed`, person-blur-bench). Such a run is played again straight away, up to
// MAX_REPLAYS times; a pair with a run still disturbed then is left out of the frame times and counted
// as disturbed. A variant ends early, unsettled, once so many pairs are disturbed that the pairs left up to
// MAX_PAIRS could not reach MIN_PAIRS clean ones. Only unpaced runs are timed.
//
// Each commit runs in a checkout of its own, with its own variants.toml, model and clip, so a
// changed setting is compared like changed code. Writes results/ab.json and results/ab.md.
//
// With --work the two checkouts live in that folder and stay after the run, each with its target/, so the
// next comparison there compiles only person-blur and not its dependencies (the Studio bench's quick mode).
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

export const MIN_PAIRS = 12;
export const MAX_PAIRS = 60;
/**
 * Ends a comparison that load has made slow before it outlasts the job that asked: at twice as many busy
 * threads as processors, one run of the CPU backend took 45 seconds for 5, and 40 pairs did not agree.
 */
export const MAX_MINUTES = 20;
/** Percent the frame time must move to count as faster or slower. */
export const TIME_MARGIN_PCT = 1;
/**
 * How many times a run the bench marked disturbed (another program, heat or a move off the performance
 * cores) is played again at once. A run still disturbed after that stays marked and its pair leaves the
 * time comparison. The tool never waits for the machine to quiet down.
 */
export const MAX_REPLAYS = 2;
/** Percent by which the clocks of the fastest frames of a pair's two runs may differ. */
export const CLOCK_MARGIN_PCT = 2;
/** The pairs are looked at again and again as they come, which makes a chance answer likelier than once. */
const CONFIDENCE = 0.998;

const SIDES = ["base", "head"];
const changePct = (from, to) => (to / from - 1) * 100;
const ascending = (values) => values.toSorted((a, b) => a - b);
function median(values) {
  const sorted = ascending(values);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * The range that holds the true median with that confidence, from the order of the values alone (the
 * sign test), so one wild run cannot widen or move it. Undefined below 10 values, which cannot say.
 */
function medianRange(values) {
  const sorted = ascending(values);
  const n = sorted.length;
  let chance = 0.5 ** n;
  let tail = 0;
  let cut = 0;
  while (2 * (tail + chance) <= 1 - CONFIDENCE) {
    tail += chance;
    chance = (chance * (n - cut)) / (cut + 1);
    cut += 1;
  }
  return cut === 0 ? undefined : [sorted[cut - 1], sorted[n - cut]];
}

const disturbed = (run) => Array.isArray(run.disturbed) && run.disturbed.length > 0;
/** Only back-to-back frames say what the code costs; paced frames read faster the more the Mac is loaded. */
const timeable = ({ base, head }) => ![base, head].some((run) => run.paced === true || disturbed(run));
const sameClock = ({ base, head }) => {
  const [from, to] = [base.fastest.clock_ghz, head.fastest.clock_ghz];
  return from == null || to == null || Math.abs(changePct(from, to)) <= CLOCK_MARGIN_PCT;
};

/** What the pairs of one variant say. Each is `{ base, head }`, the bench's own runs. */
export function compare(pairs) {
  const calm = pairs.filter(timeable);
  const used = calm.filter(sameClock);
  const counts = (side) => pairs.map((pair) => pair[side].instructions_m_per_frame);
  const times = (side) => used.map((pair) => pair[side].fastest.frame_ms);
  const result = { verdict: "unsettled", pairs: pairs.length, timed: used.length, clock_differed: calm.length - used.length, disturbed: pairs.filter((pair) => SIDES.some((side) => disturbed(pair[side]))).length, paced: pairs.filter((pair) => SIDES.some((side) => pair[side].paced === true)).length, time: null, instructions: null };
  if (pairs.length > 0 && SIDES.every((side) => counts(side).every(Number.isFinite))) {
    // Other programs only ever add to a count, so each side's lowest is the closest to its own work.
    const [base, head] = SIDES.map((side) => Math.min(...counts(side)));
    result.instructions = { base, head, change_pct: changePct(base, head) };
  }
  if (used.length === 0) return result;
  const changes = used.map(({ base, head }) => changePct(base.fastest.frame_ms, head.fastest.frame_ms));
  const change = median(changes);
  const range = medianRange(changes);
  result.time = { base: median(times("base")), head: median(times("head")), change_pct: change, range_pct: range ?? null };
  if (!range || pairs.length < MIN_PAIRS) return result;
  const [low, high] = range;
  if (high < 0 && change <= -TIME_MARGIN_PCT) result.verdict = "faster";
  else if (low > 0 && change >= TIME_MARGIN_PCT) result.verdict = "slower";
  else if (Math.abs(change) < TIME_MARGIN_PCT && high - low <= 2 * TIME_MARGIN_PCT) result.verdict = "same";
  return result;
}

/**
 * Plays one variant until its pairs agree, at most `minutes` long (the quick and try jobs pass less than
 * MAX_MINUTES, to end inside their own timeout); `measureOnce(side, pair)` plays the clip once and returns
 * its run.
 */
export function playInPairs(measureOnce, now = Date.now, minutes = MAX_MINUTES) {
  const measure = (side, pair) => {
    let run = measureOnce(side, pair);
    // The replay replaces the marked run, so what marked it is kept beside it for the verdict's comment.
    const earlier = new Set();
    for (let replay = 0; disturbed(run) && replay < MAX_REPLAYS; replay++) {
      run.disturbed.forEach((reason) => earlier.add(reason));
      run = { ...measureOnce(side, pair), replays: replay + 1, replayed_for: [...earlier] };
    }
    return run;
  };
  const pairs = [];
  const end = now() + minutes * 60_000;
  while (pairs.length < MAX_PAIRS && now() < end) {
    if (MAX_PAIRS - pairs.filter((pair) => SIDES.some((side) => disturbed(pair[side]))).length < MIN_PAIRS) break;
    const n = pairs.length;
    const runs = {};
    for (const side of n % 2 ? SIDES.toReversed() : SIDES) runs[side] = measure(side, n);
    pairs.push(runs);
    // Looked at after both orders, so that neither side is first more often.
    if (pairs.length >= MIN_PAIRS && pairs.length % 2 === 0 && compare(pairs).verdict !== "unsettled") break;
  }
  return pairs;
}

const signed = (pct) => `${pct > 0 ? "+" : ""}${pct.toFixed(1)}%`;
const VERDICTS = {
  faster: "**faster**",
  same: "same speed",
  slower: "**slower**",
  unsettled: "unsettled: run it again",
};

/** The table for people: one row per variant. */
export function markdown(results) {
  const rows = results.map(({ variant, verdict, pairs, time, instructions, disturbed: disturbedPairs = 0 }) => {
    const ms = time
      ? `${signed(time.change_pct)}${time.range_pct ? ` (${time.range_pct.map(signed).join(" to ")})` : ""}, ${time.base.toFixed(2)} → ${time.head.toFixed(2)} ms`
      : "-";
    const count = instructions ? `${signed(instructions.change_pct)}, ${instructions.base.toFixed(2)} → ${instructions.head.toFixed(2)} M` : "-";
    return `| ${variant} | ${VERDICTS[verdict]} | ${ms} | ${count} | ${pairs}${disturbedPairs ? ` (${disturbedPairs} disturbed)` : ""} |`;
  });
  return ["| Variant | Verdict | Time per frame (fastest 5%) | Instructions per frame | Pairs |", "|---|---|---|---|---:|", ...rows, ""].join("\n");
}

function main() {
  const { values: args } = parseArgs({
    options: {
      base: { type: "string" },
      head: { type: "string", default: "HEAD" },
      out: { type: "string" },
      only: { type: "string", default: "baseline,cpu" },
      variants: { type: "string", default: "variants.toml" },
      frames: { type: "string", default: "300" },
      work: { type: "string" },
      minutes: { type: "string", default: String(MAX_MINUTES) },
    },
  });
  if (!args.base || !args.out) {
    console.error("usage: bench-ab.mjs --base <commit> --out <folder> [--head <commit>] [--only a,b] [--variants file.toml] [--frames N] [--work folder] [--minutes N]");
    process.exit(2);
  }
  const root = dirname(dirname(fileURLToPath(import.meta.url)));
  const commitOf = (ref) => execFileSync("git", ["rev-parse", "--verify", `${ref}^{commit}`], { cwd: root, encoding: "utf8" }).trim();
  const commits = { base: commitOf(args.base), head: commitOf(args.head) };
  // The two folders' names are of one length: the length of a program's path moves its stack, and one
  // build has read 22% slower for the folder it ran from.
  const work = args.work ? resolve(args.work) : mkdtempSync(join(tmpdir(), "bench-ab-"));
  mkdirSync(work, { recursive: true });
  try {
    for (const side of SIDES) {
      console.error(`building ${side} ${commits[side]}`);
      execFileSync(join(root, "scripts/build-ref.sh"), [commits[side], join(work, side)], {
        stdio: ["ignore", "ignore", "inherit"],
        env: { ...process.env, HARNESS: root },
      });
    }
    const results = args.only.split(",").map((variant) => {
      const runs = playInPairs((side, pair) => {
        const out = join(work, "out");
        execFileSync(
          join(work, side, "target/release/person-blur-bench"),
          ["--unpaced", "--clip", "assets/speaker-720p30.mp4", "--variants", args.variants, "--only", variant, "--out", out]
            .concat(["--frames", args.frames, "--idle-seconds", "0", "--snapshots", "", "--no-quality"]),
          { cwd: join(work, side), stdio: ["ignore", "ignore", "pipe"] },
        );
        const [run] = JSON.parse(readFileSync(join(out, "results.json"), "utf8")).runs;
        console.error(
          `${variant} pair ${pair + 1} ${side}: ${run.fastest.frame_ms.toFixed(3)} ms at ${run.fastest.clock_ghz?.toFixed(2) ?? "-"} GHz ` +
            `(median ${run.frame_p50_ms.toFixed(3)} ms), ${run.instructions_m_per_frame?.toFixed(2) ?? "-"} M instructions, ` +
            `${run.p_core_pct?.toFixed(0) ?? "-"}% on performance cores, waited ${run.waited_ms_per_frame?.toFixed(2) ?? "-"} ms, ` +
            `heat ${run.thermal_before ?? "-"} to ${run.thermal_after ?? "-"}${disturbed(run) ? `, DISTURBED: ${run.disturbed.join(", ")}` : ""}`,
        );
        return run;
      }, Date.now, Number(args.minutes));
      return { variant, ...compare(runs), runs };
    });
    const out = resolve(args.out);
    mkdirSync(out, { recursive: true });
    writeFileSync(join(out, "ab.json"), `${JSON.stringify({ ...commits, results }, null, 2)}\n`);
    writeFileSync(join(out, "ab.md"), markdown(results));
    console.log(markdown(results));
  } finally {
    // A kept folder keeps its builds; only the last run's output goes.
    rmSync(args.work ? join(work, "out") : work, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
