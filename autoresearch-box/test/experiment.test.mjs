// node --test autoresearch-box/test/experiment.test.mjs
// The box's experiment tool, which the agent session calls once per idea. The rules it must hold,
// as the box's README sets them ("The metric is the run's own", "The agent and the experiment tool"):
// - the run's metric is compared with a baseline measured on this machine, beside its CPU time,
//   peak memory and wall time;
// - a change is kept only when it measures at least 0.5% better and passes the project's checks;
//   anything else is reverted;
// - a run stops at its experiment cap and its deadline, and only the profile's files may change.
// The tool runs on a copy of the box's toy project, with its real bench and check.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { decide, experiments } from "../experiment.mjs";

const box = join(dirname(fileURLToPath(import.meta.url)), "..");
const toy = join(box, "examples", "toy");
const tool = join(box, "experiment.mjs");

// Changes an agent might make to the toy's count_primes, each a whole primes.py.
const original = readFileSync(join(toy, "primes.py"), "utf8");
const edits = {
  // Trial division only up to the square root: the same counts, much faster.
  sqrt: original.replace("range(2, n)", "range(2, int(n ** 0.5) + 1)"),
  // Every prime tested twice: the same counts, slower.
  twice: original.replace("if all(n % d for d in range(2, n)):", "if all(n % d for d in range(2, n)) and all(n % d for d in range(2, n)):"),
  // Trial division stops at 29: right below 961 = 31 * 31, so the project's check passes, and wrong
  // at the bench's limit of 1000, which counts 961 as a prime.
  stopAt29: original.replace("range(2, n)", "range(2, min(n, 30))"),
  // Skips even numbers but counts 2 up front: right at the bench's limits, wrong below 3, which
  // only the project's check reads.
  oddsOnly: original
    .replace("count = 0", "count = 1")
    .replace("range(2, limit)", "range(3, limit, 2)")
    .replace("range(2, n)", "range(2, int(n ** 0.5) + 1)"),
};
for (const [name, text] of Object.entries(edits)) assert.notEqual(text, original, `the ${name} edit changes primes.py`);

/** A repository holding the toy project in app/, set up as run.sh project leaves it. */
function project() {
  const top = mkdtempSync(join(tmpdir(), "experiment-test-"));
  const app = join(top, "app");
  cpSync(toy, app, { recursive: true, filter: (src) => !src.includes("__pycache__") });
  const profile = JSON.parse(readFileSync(join(app, "autoresearch-box.json"), "utf8"));
  rmSync(join(app, "autoresearch-box.json"));
  writeFileSync(join(top, "autoresearch-box.json"), JSON.stringify({ ...profile, workdir: "app" }));
  const git = (...args) => execFileSync("git", ["-C", top, ...args], { encoding: "utf8" }).trim();
  git("init", "-q", "-b", "main");
  git("config", "user.name", "experiment test");
  git("config", "user.email", "experiment-test@example.invalid");
  git("add", ".");
  git("commit", "-qm", "toy");
  execFileSync("node", [join(box, "profile.mjs"), "session", join(top, "autoresearch-box.json"), app, box]);
  writeFileSync(join(top, ".git", "info", "exclude"), ".auto/\n");
  const run = (description, env = {}) => {
    const r = spawnSync("node", [tool, join(top, "autoresearch-box.json"), app, "run", "--description", description], {
      encoding: "utf8",
      env: { ...process.env, AUTORESEARCH_MAX_EXPERIMENTS: "", AUTORESEARCH_DEADLINE: "", ...env },
    });
    return { status: r.status, out: r.stdout + r.stderr };
  };
  return {
    top,
    app,
    git,
    run,
    edit: (name) => writeFileSync(join(app, "primes.py"), edits[name]),
    primes: () => readFileSync(join(app, "primes.py"), "utf8"),
    log: () => experiments(join(app, ".auto", "log.jsonl")),
    done: () => rmSync(top, { recursive: true, force: true }),
  };
}

test("the keep rule makes the same call as every measured experiment of a real person-blur night", () => {
  // That night ran under person-blur's rule, which is the box's default: keep a change only when
  // it beats the best kept reading by 0.5%. Its baseline was 56.89; run 33 was kept at 56.35
  // (+0.96%), run 42 discarded at 56.17 against it (+0.32%), run 58 kept at 56.05 (+0.54%).
  const night = experiments(join(box, "..", "person-blur", "scripts", "fixtures", "runs", "night-log.jsonl"));
  const measured = night.filter((e) => e.status === "keep" || e.status === "discard");
  assert.equal(measured.length, 49);
  let best;
  for (const e of measured) {
    assert.equal(decide(e.metric, best, "lower", 0.5).status, e.status, `run ${e.run} at ${e.metric}, best kept ${best}`);
    if (e.status === "keep") best = e.metric;
  }
});

test("the first experiment measures the unchanged code, with the box's CPU, memory and wall readings", (t) => {
  const p = project();
  t.after(p.done);
  const head = p.git("rev-parse", "HEAD");
  p.edit("sqrt");
  const early = p.run("sqrt before any baseline");
  assert.equal(early.status, 3);
  assert.match(early.out, /REFUSED: The first experiment measures the unchanged code as the baseline.*primes\.py/);
  assert.deepEqual(p.log(), []);
  writeFileSync(join(p.app, "primes.py"), original);

  const first = p.run("baseline");
  assert.equal(first.status, 0);
  assert.match(first.out, /^BASELINE #1: primes_ms [0-9.]+/);
  const [baseline] = p.log();
  assert.equal(baseline.status, "keep");
  assert.ok(baseline.metric > 0);
  for (const reading of ["box_cpu_s", "box_peak_rss_mb", "box_wall_s"]) assert.ok(baseline.metrics[reading] > 0, reading);
  assert.equal(p.git("rev-parse", "HEAD"), head, "the baseline commits nothing");
});

test("a change that measures better by the margin is committed; one that measures worse is reverted", (t) => {
  const p = project();
  t.after(p.done);
  p.run("baseline");
  p.edit("sqrt");
  const kept = p.run("Test divisors only up to the square root of n");
  assert.match(kept.out, /^KEEP #2: primes_ms /);
  assert.equal(p.git("log", "-1", "--format=%s"), "autoresearch #2: Test divisors only up to the square root of n");
  assert.equal(p.git("status", "--porcelain"), "");

  p.edit("twice");
  const discarded = p.run("Test every divisor twice");
  assert.match(discarded.out, /^DISCARD #3: .*below the keep margin of 0\.5%\. The change was reverted\./);
  assert.equal(p.primes(), edits.sqrt);
  assert.equal(p.git("status", "--porcelain"), "");
  assert.deepEqual(p.log().map((e) => e.status), ["keep", "keep", "discard"]);
});

test("a change that breaks the bench's counts, or only the project's check, is reverted", (t) => {
  const p = project();
  t.after(p.done);
  p.run("baseline");
  p.edit("stopAt29");
  const crash = p.run("Stop trial division at 29");
  assert.match(crash.out, /^CRASH #2: the bench exited 1 without primes_ms\. The change was reverted\.\ncount_primes\(1000\) returned 169, expected 168/);
  assert.equal(p.primes(), original);

  p.edit("oddsOnly");
  const checked = p.run("Count 2, then test odd numbers only");
  assert.match(checked.out, /^CHECKS FAILED #3: check failed: python3 test_primes\.py\. The change was reverted\.\ncount_primes\(0\) returned 1, expected 0/);
  assert.equal(p.primes(), original);
  assert.deepEqual(p.log().map((e) => e.status), ["keep", "crash", "checks_failed"]);
});

test("files outside the profile's scope, or outside the project's folder, are refused unmeasured", (t) => {
  const p = project();
  t.after(p.done);
  p.run("baseline");
  writeFileSync(join(p.app, "bench.py"), "print('METRIC primes_ms=1')\n");
  writeFileSync(join(p.app, "notes.txt"), "an idea\n");
  const inside = p.run("A faster bench");
  assert.equal(inside.status, 3);
  assert.match(inside.out, /^REFUSED: These files may not change in this run: bench\.py, notes\.txt\. You may change only primes\.py\./);
  execFileSync("git", ["-C", p.app, "checkout", "--", "bench.py"]);
  rmSync(join(p.app, "notes.txt"));

  writeFileSync(join(p.top, "notes.txt"), "an idea\n");
  p.edit("sqrt");
  const outside = p.run("sqrt, with a note beside the project");
  assert.equal(outside.status, 3);
  assert.match(outside.out, /^REFUSED: These files outside the project's folder differ from the last commit: notes\.txt\./);
  assert.equal(p.log().length, 1);
});

test("a run stops at its experiment cap and at its deadline", (t) => {
  const p = project();
  t.after(p.done);
  const cap = { AUTORESEARCH_MAX_EXPERIMENTS: "2" };
  p.run("baseline", cap);
  p.edit("sqrt");
  assert.match(p.run("sqrt", cap).out, /^KEEP #2: .*\n0 experiments left in this run\./);
  p.edit("twice");
  const capped = p.run("twice", cap);
  assert.equal(capped.status, 3);
  assert.match(capped.out, /^REFUSED: This run has logged 2 experiments, its cap of 2\. Stop experimenting and deliver\./);
  assert.equal(p.log().length, 2);

  const late = p.run("twice", { AUTORESEARCH_DEADLINE: String(Math.floor(Date.now() / 1000) - 1) });
  assert.equal(late.status, 3);
  assert.match(late.out, /^REFUSED: The run's deadline has passed\. Stop experimenting and deliver\./);
  assert.equal(p.log().length, 2);
});
