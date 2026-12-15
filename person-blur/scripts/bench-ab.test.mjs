// node --test scripts/bench-ab.test.mjs
//
// The load-immunity request: "performance without having to deal with whether or not the computer is
// under load". So load must never name a winner: it may only make a comparison take more pairs or end
// unsettled, and a real change must still be told from none.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { MAX_PAIRS, MIN_PAIRS, compare, playInPairs } from "./bench-ab.mjs";

// One line per run, as its header says.
const rounds = [];
for (const line of readFileSync(new URL("fixtures/unpaced-rounds.tsv", import.meta.url), "utf8").split("\n")) {
  if (line === "" || line.startsWith("#")) continue;
  const [round, build, instructions, cycles, cpuMs, p50] = line.split("\t");
  (rounds[round] ??= {})[build] = {
    frame_p50_ms: Number(p50),
    instructions_m_per_frame: Number(instructions),
    clock_ghz: Number(cycles) / Number(cpuMs),
  };
}
const session = { "after-8": [0, 60], "before-16": [60, 80] };
/** The recorded pairs of two builds, from the session that has both. */
function recorded(base, head) {
  const [from, to] = base === "before-8" || head === "before-16" ? session["after-8"] : session["before-16"];
  return rounds.slice(from, to).map((round) => ({ base: round[base], head: round[head] }));
}
/** What the tool says when its runs read as recorded, starting at pair `first`. */
function replay(pairs, first = 0) {
  const played = playInPairs((side, n) => pairs[(first + n) % pairs.length][side]);
  return compare(played);
}

test("a build with less work is faster, wherever in the recording the comparison starts", () => {
  for (const [base, head] of [["before-16", "after-16"], ["before-16", "after-18"]]) {
    const pairs = recorded(base, head);
    for (let first = 0; first < pairs.length; first++) assert.equal(replay(pairs, first).verdict, "faster", `${head} from pair ${first}`);
    const reversed = pairs.map(({ base, head }) => ({ base: head, head: base }));
    assert.equal(replay(reversed).verdict, "slower", `${head} undone`);
  }
});

test("the same library code is never faster or slower", () => {
  const pairs = recorded("after-8", "before-16");
  for (let first = 0; first < pairs.length; first++) {
    assert.match(replay(pairs, first).verdict, /^(same|unsettled)$/, `from pair ${first}`);
  }
  assert.equal(compare(pairs).verdict, "same");
});

test("a change that saves instructions but no time is not faster", () => {
  // Pull request 8, the loop's first keep: it was kept on its count alone.
  const result = compare(recorded("before-8", "after-8"));
  assert.equal(result.verdict, "same");
  assert.equal(result.instructions.change_pct.toFixed(1), "-1.4");
});

test("a machine without counters, such as a Linux or macOS virtual machine, still times the pairs", () => {
  const uncounted = (run) => ({ ...run, instructions_m_per_frame: null, clock_ghz: null });
  const pairs = recorded("before-16", "after-18").map(({ base, head }) => ({ base: uncounted(base), head: uncounted(head) }));
  const result = compare(pairs);
  assert.equal(result.verdict, "faster");
  assert.equal(result.instructions, null);
});

// Runs of one build on an M1 Max at 30 frames a second: median frame ms, and the clock its cycles and
// CPU time gave. Idle the clock falls between frames; beside 20 busy loops it stays up.
const IDLE = { frame_p50_ms: 11.04, clock_ghz: 1.55, instructions_m_per_frame: 48.02 };
const LOADED = { frame_p50_ms: 8.75, clock_ghz: 2.5, instructions_m_per_frame: 48.17 };

test("load that raises the clock of one side does not make it faster", () => {
  const result = compare(Array.from({ length: MAX_PAIRS }, () => ({ base: IDLE, head: LOADED })));
  assert.equal(result.verdict, "unsettled");
  assert.equal(result.clock_differed, MAX_PAIRS);
});

test("pairs that are half under load and half not still compare the code", () => {
  // The order alternates, so a load that comes and goes puts each side on the faster clock as often.
  const mixed = Array.from({ length: MAX_PAIRS }, (_, n) =>
    n % 4 === 0 ? { base: IDLE, head: LOADED } : n % 4 === 1 ? { base: LOADED, head: IDLE } : { base: LOADED, head: LOADED },
  );
  assert.equal(compare(mixed).verdict, "same");
});

test("pairs that never agree end unsettled, after every pair was tried", () => {
  // One build's fastest and slowest recorded runs, as if at one clock: its median frame took 4.97 ms in
  // one and 5.65 in the other.
  const times = recorded("before-8", "after-8").map(({ base }) => base.frame_p50_ms);
  const [fast, slow] = [Math.min(...times), Math.max(...times)].map((frame_p50_ms) => ({ ...LOADED, frame_p50_ms }));
  let n = 0;
  const played = playInPairs(() => (n++ % 3 === 0 ? slow : fast));
  assert.equal(compare(played).verdict, "unsettled");
  assert.equal(played.length, MAX_PAIRS);
});

test("the two sides take turns at going first, and equal runs end at the first look", () => {
  const order = [];
  playInPairs((side) => {
    order.push(side);
    return LOADED;
  });
  assert.equal(order.length, 2 * MIN_PAIRS);
  assert.deepEqual(order.slice(0, 4), ["base", "head", "head", "base"]);
});
