// node --test autoresearch-box/test/summary.test.mjs
// The brief's metric rule: every reading is compared with the baseline this run measured on the
// same box, the first kept experiment of its fresh log. Fixtures are real pi-autoresearch logs
// from person-blur runs.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { experiments } from "../experiment.mjs";
import { markdown, summarize } from "../summary.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const fixtures = join(here, "..", "..", "person-blur", "scripts", "fixtures", "runs");
const profile = JSON.parse(readFileSync(join(here, "..", "..", "autoresearch-box.json"), "utf8"));

test("a night's log: counts, kept changes and the best, each against the night's own baseline", () => {
  const s = summarize(experiments(join(fixtures, "night-log.jsonl")), profile);
  assert.equal(s.experiments, 59);
  assert.deepEqual(s.counts, { keep: 3, discard: 46, crash: 10 });
  assert.equal(s.baseline.values.instructions_m_per_frame, 56.89);
  assert.deepEqual(
    s.kept.map((k) => [k.values.instructions_m_per_frame, k.vsBaseline.instructions_m_per_frame]),
    [
      [56.35, -0.9], // (56.35 - 56.89) / 56.89
      [56.05, -1.5], // (56.05 - 56.89) / 56.89
    ],
  );
  assert.equal(s.best.values.instructions_m_per_frame, 56.05);
  assert.match(markdown(s), /56\.05 \(-1\.5%\)/);
});

test("the baseline is the first kept experiment, not the first logged one, which may have crashed", () => {
  const s = summarize(experiments(join(fixtures, "day-log.jsonl")), profile);
  assert.deepEqual(s.counts, { crash: 3, keep: 1 });
  assert.equal(s.baseline.run, 4);
  assert.equal(s.baseline.values.cpu, 5.724);
  assert.equal(s.baseline.values.memory, null);
  assert.deepEqual(s.kept, []);
  assert.equal(s.best, null);
  assert.match(markdown(s), /No experiment beat the baseline/);
});

test("a kept change that measured worse than the baseline is not offered as the best", () => {
  // A project's own experiment tool may leave keep or discard to its agent, as pi-autoresearch does.
  // Run 14 of the real night measured 57.06 against the baseline's 56.89 and was discarded; here an
  // agent kept it.
  const night = experiments(join(fixtures, "night-log.jsonl"));
  const worse = night.find((e) => e.run === 14);
  const s = summarize([night.find((e) => e.run === 1), { ...worse, status: "keep" }], profile);
  assert.deepEqual(
    s.kept.map((k) => k.vsBaseline.instructions_m_per_frame),
    [0.3], // (57.06 - 56.89) / 56.89
  );
  assert.equal(s.best, null);
  assert.match(markdown(s), /No experiment beat the baseline/);
});

test("a run with no kept experiment says nothing can be compared", () => {
  const s = summarize([], profile);
  assert.match(markdown(s), /No baseline was measured/);
});
