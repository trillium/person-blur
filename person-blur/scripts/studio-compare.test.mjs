// node --test scripts/studio-compare.test.mjs
//
// Intent (the request for the Studio's pull request verdict): the comment says less work, more work or
// the same, faster, slower or unsettled, and whether heat or waiting disturbed any run; main against
// itself must read the same. Readings are the recorded rounds of scripts/fixtures/unpaced-rounds.tsv:
// before and before-again are two builds of main before pull request 19, after is that pull request.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { compare, playInPairs } from "./bench-ab.mjs";
import { comment, workVerdict } from "./studio-compare.mjs";

const rounds = {};
for (const line of readFileSync(new URL("fixtures/unpaced-rounds.tsv", import.meta.url), "utf8").split("\n")) {
  if (line === "" || line.startsWith("#")) continue;
  const [load, round, build, frameMs, clock, instructions] = line.split("\t");
  ((rounds[load] ??= [])[round - 1] ??= {})[build] = {
    fastest: { frame_ms: Number(frameMs), clock_ghz: Number(clock) },
    instructions_m_per_frame: Number(instructions),
  };
}
/** What bench-ab writes for one variant, from the first `count` recorded rounds of a load. */
const variantOf = (load, base, head, count = 20) => {
  const runs = rounds[load].slice(0, count).map((round) => ({ base: round[base], head: round[head] }));
  return { variant: "baseline", ...compare(runs), runs };
};

test("pull request 19 against main reads less work, whatever the load", () => {
  for (const load of Object.keys(rounds)) {
    const work = workVerdict(variantOf(load, "before", "after"));
    assert.equal(work.verdict, "less work", load);
    assert.ok(work.change_pct < -6 && work.change_pct > -8, `${load}: ${work.change_pct}`);
  }
});

test("the same change undone reads more work", () => {
  assert.equal(workVerdict(variantOf("idle", "after", "before")).verdict, "more work");
});

test("main against itself reads the same work and is never faster or slower", () => {
  for (const load of Object.keys(rounds)) {
    const variant = variantOf(load, "before", "before-again");
    assert.equal(workVerdict(variant).verdict, "the same work", load);
    assert.match(comment({ results: [variant] }), /the same work, (the same speed|speed unsettled)\./, load);
  }
});

test("a gain inside the spread of a side's own passes is not less work", () => {
  const noisy = { instructions: { base: 100, head: 99.2, change_pct: -0.8 }, runs: [{ base: { instructions_m_per_frame: 100 }, head: { instructions_m_per_frame: 99.2 } }, { base: { instructions_m_per_frame: 102 }, head: { instructions_m_per_frame: 101 } }] };
  assert.equal(workVerdict(noisy).verdict, "the same work");
});

test("one count that load raised does not hide a real gain", () => {
  const side = (counts) => counts.map((count) => ({ instructions_m_per_frame: count }));
  const base = side([48.0, 48.1, 60.0, 48.05]);
  const head = side([44.9, 45.0, 56.0, 44.95]);
  const runs = base.map((run, i) => ({ base: run, head: head[i] }));
  const work = workVerdict({ instructions: { base: 48.0, head: 44.9, change_pct: -6.46 }, runs });
  assert.equal(work.verdict, "less work");
  assert.ok(work.margin_pct < 1, `${work.margin_pct}`);
});

test("missing counts are not measured, never the same", () => {
  assert.equal(workVerdict({ instructions: null, runs: [] }).verdict, "not measured");
  assert.match(comment({ results: [{ variant: "baseline", verdict: "unsettled", pairs: 0, time: null, instructions: null, runs: [] }] }), /instruction counts are missing/);
});

test("the comment names disturbed runs and pairs left out", () => {
  const run = { fastest: { frame_ms: 5, clock_ghz: 3 }, instructions_m_per_frame: 45 };
  const hot = { ...run, disturbed: ["heat rose"], replays: 2 };
  const pairs = Array.from({ length: 4 }, () => ({ base: run, head: hot }));
  const text = comment({ results: [{ variant: "baseline", ...compare(pairs), runs: pairs }] });
  assert.match(text, /4 of 4 pairs still had a disturbed run after replays.*\(heat rose\)/);
  assert.match(text, /speed unsettled\./);
});

test("clean runs say that nothing disturbed them", () => {
  assert.match(comment({ results: [variantOf("idle", "before", "after")] }), /no run was disturbed by heat or waiting/);
});

test("a run replayed clean still tells what disturbed it, and the range counts only the pairs timed", () => {
  const clean = rounds.idle[0].before;
  const marked = { ...clean, disturbed: ["waited for a core", "heat rose"] };
  let calls = 0;
  const pairs = playInPairs((side) => (side === "base" && calls++ === 0 ? marked : clean));
  const variant = { variant: "baseline", ...compare(pairs), runs: pairs };
  const text = comment({ results: [variant] });
  assert.match(text, /1 runs were disturbed \(waited for a core, heat rose\) and played again clean/);
  assert.equal(variant.timed, pairs.length);
  const left = [{ base: marked, head: clean }, ...pairs.slice(1)];
  assert.equal(compare(left).timed, pairs.length - 1);
  const leftOut = comment({ results: [{ variant: "baseline", ...compare(left), runs: left }] });
  assert.ok(leftOut.includes(`across ${pairs.length - 1} timed of ${pairs.length} pairs`), leftOut);
});

test("work with no counts says so in the heading", () => {
  assert.match(comment({ results: [{ variant: "baseline", verdict: "unsettled", pairs: 0, time: null, instructions: null, runs: [] }] }), /\*\*baseline: work not measured, speed unsettled\.\*\*/);
});
