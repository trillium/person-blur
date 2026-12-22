// node --test scripts/bench-ab.test.mjs
//
// The load-immunity request: "performance without having to deal with whether or not the computer is
// under load". So load must never name a winner: it may only make a comparison take more pairs or end
// unsettled, and a real change must still be told from none.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { MAX_MINUTES, MAX_PAIRS, MAX_REPLAYS, MIN_PAIRS, compare, playInPairs } from "./bench-ab.mjs";

/** `recorded[load][round][build]`, one line of the fixture each, as its header says. */
const recorded = {};
for (const line of readFileSync(new URL("fixtures/unpaced-rounds.tsv", import.meta.url), "utf8").split("\n")) {
  if (line === "" || line.startsWith("#")) continue;
  const [load, round, build, frameMs, clock, instructions] = line.split("\t");
  ((recorded[load] ??= [])[round - 1] ??= {})[build] = {
    fastest: { frame_ms: Number(frameMs), clock_ghz: Number(clock) },
    instructions_m_per_frame: Number(instructions),
  };
}
const LOADS = ["idle", "overload", "bursts", "benches"];
const pairsOf = (load, base, head) => recorded[load].map((round) => ({ base: round[base], head: round[head] }));
/** What the tool says when its runs read as recorded, starting at pair `first`. */
function replay(pairs, first = 0) {
  const played = playInPairs((side, n) => pairs[(first + n) % pairs.length][side]);
  return compare(played);
}
const eachStart = (pairs) => pairs.map((_, first) => replay(pairs, first).verdict);

for (const load of LOADS) {
  test(`${load}: a build with less work is faster, wherever in the recording the comparison starts`, () => {
    for (const base of ["before", "before-again"]) {
      assert.deepEqual(new Set(eachStart(pairsOf(load, base, "after"))), new Set(["faster"]), base);
      assert.deepEqual(new Set(eachStart(pairsOf(load, "after", base))), new Set(["slower"]), `${base}, undone`);
    }
    assert.equal(compare(pairsOf(load, "before", "after")).instructions.change_pct.toFixed(0), "-7");
  });

  test(`${load}: two builds of the same code are never faster or slower, and count the same`, () => {
    const pairs = pairsOf(load, "before", "before-again");
    for (const verdict of eachStart(pairs)) assert.match(verdict, /^(same|unsettled)$/);
    // The loop keeps a change for 0.5% fewer instructions.
    assert.ok(Math.abs(compare(pairs).instructions.change_pct) < 0.1);
  });
}

test("two builds of the same code are the same speed on an idle machine", () => {
  assert.deepEqual(new Set(eachStart(pairsOf("idle", "before", "before-again"))), new Set(["same"]));
});

test("a machine without counters, such as a Linux or macOS virtual machine, still times the pairs", () => {
  const uncounted = ({ fastest }) => ({ fastest: { ...fastest, clock_ghz: null }, instructions_m_per_frame: null });
  const pairs = pairsOf("benches", "before", "after").map(({ base, head }) => ({ base: uncounted(base), head: uncounted(head) }));
  const result = replay(pairs);
  assert.equal(result.verdict, "faster");
  assert.equal(result.instructions, null);
});

// Two runs of one build on the idle machine, of the rounds 1: the machine was at another clock in each.
const [HIGH_CLOCK, LOW_CLOCK] = [recorded.idle[0].before, recorded.idle[0]["before-again"]];

test("a higher clock on one side does not make it faster", () => {
  const result = compare(Array.from({ length: MAX_PAIRS }, () => ({ base: LOW_CLOCK, head: HIGH_CLOCK })));
  assert.equal(result.verdict, "unsettled");
  assert.equal(result.clock_differed, MAX_PAIRS);
});

test("pairs whose clock changed half way still compare the code in the others", () => {
  const mixed = Array.from({ length: MAX_PAIRS }, (_, n) =>
    n % 4 === 0 ? { base: LOW_CLOCK, head: HIGH_CLOCK } : n % 4 === 1 ? { base: HIGH_CLOCK, head: LOW_CLOCK } : { base: HIGH_CLOCK, head: HIGH_CLOCK },
  );
  assert.equal(compare(mixed).verdict, "same");
});

test("pairs that never agree end unsettled, after every pair was tried", () => {
  // One build's fastest and slowest runs of the overload, as if at one clock.
  const times = recorded.overload.map((round) => round.before.fastest.frame_ms);
  const [fast, slow] = [Math.min(...times), Math.max(...times)].map((frame_ms) => ({ ...HIGH_CLOCK, fastest: { ...HIGH_CLOCK.fastest, frame_ms } }));
  let n = 0;
  const played = playInPairs(() => (n++ % 3 === 0 ? slow : fast));
  assert.equal(compare(played).verdict, "unsettled");
  assert.equal(played.length, MAX_PAIRS);
});

test("load that makes every run slow ends the comparison unsettled, and not the job that asked for it", () => {
  // The CPU backend on the M1 Max under the overload: 45 seconds for a run that takes 5 idle.
  let minutes = 0;
  const played = playInPairs(
    (side, n) => {
      minutes += 45 / 60;
      return pairsOf("overload", "before", "before-again")[n % 24][side];
    },
    () => minutes * 60_000,
  );
  assert.equal(compare(played).verdict, "unsettled");
  assert.ok(minutes >= MAX_MINUTES && minutes < MAX_MINUTES + 1.5, `${minutes} minutes`);
});

test("fewer pairs than the least give no verdict, even when they all agree", () => {
  const pairs = pairsOf("idle", "before", "after").slice(4, 4 + MIN_PAIRS - 1);
  assert.ok(compare(pairs).time.range_pct[1] < 0);
  assert.equal(compare(pairs).verdict, "unsettled");
});

test("the two sides take turns at going first, and equal runs end at the first look", () => {
  const order = [];
  playInPairs((side) => {
    order.push(side);
    return HIGH_CLOCK;
  });
  assert.equal(order.length, 2 * MIN_PAIRS);
  assert.deepEqual(order.slice(0, 4), ["base", "head", "head", "base"]);
});

// The request for marks: "Mark a run disturbed when it waited, left the performance cores or the heat
// level rose ... Repeat a disturbed run a bounded number of times, then report it as unsettled. Never
// wait for a quiet machine and never fail on load." And: frame times are compared between unpaced runs only.
const DISTURBED = { ...HIGH_CLOCK, disturbed: ["waited for a core"] };
const CLEAN = { ...HIGH_CLOCK, disturbed: [] };

test("a disturbed run is played again at once, and the replay that is clean is the one that counts", () => {
  const plays = [];
  const played = playInPairs((side) => {
    plays.push(side);
    return plays.length <= 2 ? DISTURBED : CLEAN;
  });
  assert.equal(plays.length, 2 * MIN_PAIRS + 2);
  assert.equal(played[0].base.replays, 2);
  assert.equal(compare(played).disturbed, 0);
});

test("a run that stays disturbed is replayed MAX_REPLAYS times and no more, and its pair is left out", () => {
  let plays = 0;
  const played = playInPairs(() => (plays++, DISTURBED));
  assert.equal(plays, MAX_PAIRS * 2 * (1 + MAX_REPLAYS));
  const result = compare(played);
  assert.equal(result.verdict, "unsettled");
  assert.equal(result.disturbed, MAX_PAIRS);
  assert.equal(result.time, null);
});

test("disturbed pairs among clean ones are left out while the clean ones still decide", () => {
  const pairs = Array.from({ length: MAX_PAIRS }, (_, n) => (n % 3 === 0 ? { base: DISTURBED, head: CLEAN } : { base: CLEAN, head: CLEAN }));
  const result = compare(pairs);
  assert.equal(result.verdict, "same");
  assert.equal(result.disturbed, 20);
});

test("replaying does not wait: no time passes between a disturbed run and its replay", () => {
  const stamps = [];
  let clock = 0;
  playInPairs(() => (stamps.push(clock), DISTURBED), () => clock);
  assert.equal(new Set(stamps).size, 1);
});

test("a paced run is never timed, however its frames read", () => {
  // Paced frames read faster under load (11.0 to 8.8 ms for identical code on the Studio).
  const paced = (run) => ({ ...run, paced: true, fastest: { ...run.fastest, frame_ms: run.fastest.frame_ms * 0.8 } });
  const pairs = Array.from({ length: MAX_PAIRS }, () => ({ base: HIGH_CLOCK, head: paced(HIGH_CLOCK) }));
  const result = compare(pairs);
  assert.equal(result.verdict, "unsettled");
  assert.equal(result.paced, MAX_PAIRS);
  assert.equal(result.time, null);
  assert.equal(result.instructions.change_pct, 0);
});
