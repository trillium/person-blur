// node --test scripts/studio-compare.test.mjs
//
// Intent (the request for the Studio's pull request verdict): the comment says less work, more work or
// the same, faster, slower or unsettled, and whether heat or waiting disturbed any run; main against
// itself must read the same. Readings are the recorded rounds of scripts/fixtures/unpaced-rounds.tsv:
// before and before-again are two builds of main before pull request 19, after is that pull request.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { compare } from "./bench-ab.mjs";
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
    assert.match(comment({ results: [variant] }), /the same work, (the same speed|unsettled)\./, load);
  }
});

test("a gain inside the spread of a side's own passes is not less work", () => {
  const noisy = { instructions: { base: 100, head: 99.2, change_pct: -0.8 }, runs: [{ base: { instructions_m_per_frame: 100 }, head: { instructions_m_per_frame: 99.2 } }, { base: { instructions_m_per_frame: 102 }, head: { instructions_m_per_frame: 101 } }] };
  assert.equal(workVerdict(noisy).verdict, "the same work");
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
  assert.match(text, /unsettled\./);
});

test("clean runs say that nothing disturbed them", () => {
  assert.match(comment({ results: [variantOf("idle", "before", "after")] }), /no run was disturbed by heat or waiting/);
});
