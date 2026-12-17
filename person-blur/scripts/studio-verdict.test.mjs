// node --test scripts/studio-verdict.test.mjs
// The Studio bench's verdict on an autoresearch try. Readings are PR #26's on the M1 Studio: the unchanged
// code counted 42.37 M instructions per frame, the change 28.44 M (33% fewer). The keep margin is the
// session's 0.5% (autoresearch.md), which scripts/autoresearch-bench.sh and claude-experiment.ts hold too.
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { KEEP_RATIO, judge } from "./studio-verdict.mjs";

const base = "a".repeat(40);
const head = "b".repeat(40);
const ab = (baseM, headM, verdict = "faster") => ({
  results: [{ variant: "baseline", verdict, time: { change_pct: -33.1 }, instructions: { base: baseM, head: headM, change_pct: (headM / baseM - 1) * 100 } }],
});

test("a third fewer instructions is KEEP, with both commits and both counts", () => {
  assert.deepEqual(judge({ base, head, ab: ab(42.37, 28.44) }), {
    verdict: "KEEP",
    base,
    try: head,
    base_m: 42.37,
    try_m: 28.44,
    ratio: 1.4898,
    time: { verdict: "faster", change_pct: -33.1 },
  });
});

test("the margin is 0.5%: 1.005 keeps, a hair under it discards", () => {
  assert.equal(KEEP_RATIO, 1.005);
  assert.equal(judge({ base, head, ab: ab(56.0, 56.0 / 1.005) }).verdict, "KEEP");
  assert.equal(judge({ base, head, ab: ab(56.0, 55.9) }).verdict, "DISCARD");
  assert.equal(judge({ base, head, ab: ab(56.0, 57) }).verdict, "DISCARD");
});

test("unchanged code is DISCARD without counts", () => {
  const result = judge({ base, head: base, unchanged: true });
  assert.equal(result.verdict, "DISCARD");
  assert.equal(result.ratio, undefined);
});

test("a failed check is FAILED and names the check, whatever else was left", () => {
  const result = judge({ base, head, failed: "tests: cargo test --release failed: test mask FAILED\n", ab: ab(42.37, 28.44) });
  assert.equal(result.verdict, "FAILED");
  assert.equal(result.check, "tests");
  assert.equal(result.detail, "cargo test --release failed: test mask FAILED");
});

test("missing counts are NOT MEASURED, never DISCARD", () => {
  assert.equal(judge({ base, head }).verdict, "NOT MEASURED");
  assert.equal(judge({ base, head, ab: { results: [{ variant: "baseline", verdict: "unsettled", time: null, instructions: null }] } }).verdict, "NOT MEASURED");
  assert.equal(judge({ base, head, ab: ab(42.37, 0) }).verdict, "NOT MEASURED");
});

test("the script prints one notice annotation line the box tool can parse, and writes result.json", () => {
  const dir = mkdtempSync(join(tmpdir(), "studio-verdict-"));
  try {
    writeFileSync(join(dir, "ab.json"), JSON.stringify(ab(42.37, 28.44)));
    const script = join(dirname(fileURLToPath(import.meta.url)), "studio-verdict.mjs");
    const run = spawnSync("node", [script, dir], { encoding: "utf8", env: { ...process.env, TRY: head, BASE: base, GITHUB_STEP_SUMMARY: join(dir, "summary.md") } });
    assert.equal(run.status, 0, run.stderr);
    const prefix = "::notice title=Studio bench verdict::";
    assert.ok(run.stdout.startsWith(prefix));
    const line = JSON.parse(run.stdout.slice(prefix.length));
    assert.equal(line.studio_bench, 1);
    assert.equal(line.verdict, "KEEP");
    assert.equal(line.try, head);
    assert.equal(JSON.parse(readFileSync(join(dir, "result.json"), "utf8")).verdict, "KEEP");
    assert.match(readFileSync(join(dir, "summary.md"), "utf8"), /### Verdict: KEEP/);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
