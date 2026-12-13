// node --test .pi/extensions/autoresearch-session/session.test.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { SESSION_SETUP, changedFiles, experimentRefusal, experimentSetInput, hasBaseline } from "./session.ts";

// .auto/log.jsonl lines from a 15-minute night run on pi-autoresearch 2.4.0 (timing and notes cut).
// Each restarted pi run called experiment_set with a metric, which wrote a config line that starts
// a new baseline segment.
const FIRST_CONFIG =
  '{"type":"config","name":"Optimizing person-blur for lower instructions_m_per_frame","metricName":"instructions_m_per_frame","metricUnit":"M","bestDirection":"lower","selectionStrategy":"geomean","maxRegressionPercent":null,"maxIterations":100,"experimentTimeGoalSeconds":240}';
const BASELINE_RUN =
  '{"run":1,"commit":"d4d92e9","metric":57.03,"metrics":{},"status":"keep","description":"Baseline measurement","timestamp":1797137344979,"segment":0,"confidence":null,"metricName":"instructions_m_per_frame","metricUnit":"M","direction":"lower"}';
const RESTART_CONFIG =
  '{"type":"config","name":"Optimizing person-blur for lower instructions per frame","metricName":"instructions_m_per_frame","metricUnit":"M","bestDirection":"lower","selectionStrategy":"geomean","maxRegressionPercent":null,"maxIterations":100,"experimentTimeGoalSeconds":240}';
// The line experiment_set wrote in a restarted pi run of a later night run, once this project's
// setup named a mode: a settings line that keeps the segment.
const SETTINGS_CONFIG =
  '{"type":"config","name":"person-blur: fewer instructions per frame","metricName":"instructions_m_per_frame","metricUnit":"M","bestDirection":"lower","selectionStrategy":"geomean","maxRegressionPercent":null,"maxIterations":100,"experimentTimeGoalSeconds":240,"objectives":[{"name":"instructions_m_per_frame","unit":"M","direction":"lower","weight":1,"minDeltaPercent":0.5},{"name":"quality_loss","unit":"","direction":"lower","weight":0.000001}],"resetBaseline":false}';

// A later night run's first experiment_set call and the one its model then made 98 times in 27
// minutes: each was turned into the setup, whose mode "on" kept the loop going.
const FIRST_SET_CALL = {
  metric_name: "instructions_m_per_frame",
  metric_unit: "millions",
  direction: "lower",
  min_delta_percent: "0.5",
  objectives: [
    { name: "instructions_m_per_frame", direction: "lower", unit: "millions", weight: 1 },
    { name: "quality_loss", direction: "lower", unit: "", weight: 0.0001 },
  ],
  max_iterations: 100,
};
const STOP_CALL = { mode: "off" };

test("experiment_set runs with the session's setup, except a call that stops the loop", () => {
  assert.deepEqual(experimentSetInput(FIRST_SET_CALL), SESSION_SETUP);
  assert.deepEqual(experimentSetInput(STOP_CALL), { mode: "off" });
});

// The bug: in the 15-minute run the model called experiment 10 times without editing a file, so every
// logged experiment measured the unchanged code.
test("once a session has its baseline, an experiment with no change under src/ is refused", () => {
  const baseline = hasBaseline([FIRST_CONFIG, BASELINE_RUN].join("\n"));
  assert.equal(baseline, true);

  assert.match(experimentRefusal({ setUp: true, baseline, edited: [], added: [] }) ?? "", /No committed file under src\/ differs/);
  assert.match(experimentRefusal({ setUp: true, baseline, edited: ["README.md"], added: [] }) ?? "", /No committed file under src\/ differs/);
  assert.equal(experimentRefusal({ setUp: true, baseline, edited: ["src/segment.rs"], added: [] }), undefined);
});

// A later night run's experiment 3 was measured with only a new file, src/mask_optimized.rs, that no
// module declared, so it built the same code; its model also left notes in src/optimization_notes.md.
test("a new file under src/ that no committed file uses is not a code change", () => {
  const baseline = hasBaseline([FIRST_CONFIG, BASELINE_RUN].join("\n"));
  for (const added of [["src/mask_optimized.rs"], ["src/optimization_notes.md"]]) {
    assert.match(experimentRefusal({ setUp: true, baseline, edited: [], added }) ?? "", new RegExp(`New files \\(${added[0]}\\)`));
  }
  assert.equal(experimentRefusal({ setUp: true, baseline, edited: ["src/lib.rs"], added: ["src/mask_optimized.rs"] }), undefined);
});

// A restart must not measure a second baseline: the settings line experiment_set writes in a
// later pi process keeps the baseline, unlike the restart config line that started a new segment.
test("a settings line keeps the baseline and a new-segment config line drops it", () => {
  assert.equal(hasBaseline([FIRST_CONFIG, BASELINE_RUN, SETTINGS_CONFIG].join("\n")), true);
  assert.equal(hasBaseline([FIRST_CONFIG, BASELINE_RUN, RESTART_CONFIG].join("\n")), false);
  assert.equal(hasBaseline(FIRST_CONFIG), false);
});

// The baseline is what each change is measured against, so it measures the code as it was.
test("a session's first experiment runs only on the unchanged code", () => {
  assert.equal(experimentRefusal({ setUp: true, baseline: false, edited: [], added: [] }), undefined);
  assert.match(experimentRefusal({ setUp: true, baseline: false, edited: ["src/lib.rs"], added: [] }) ?? "", /src\/lib\.rs/);
  assert.match(experimentRefusal({ setUp: true, baseline: false, edited: [], added: ["src/frame_pool.rs"] }) ?? "", /src\/frame_pool\.rs/);
});

// The 0.5% margin lasts only for the pi process whose experiment_set set it (see session.ts).
test("an experiment waits for experiment_set in each pi process", () => {
  assert.match(experimentRefusal({ setUp: false, baseline: true, edited: ["src/lib.rs"], added: [] }) ?? "", /Call experiment_set first/);
});

// The project is a folder below the repository's top, as person-blur is.
test("edited and new files are listed relative to the project folder, .auto/ and ignored files left out", (t) => {
  const repo = mkdtempSync(join(tmpdir(), "autoresearch-session-"));
  t.after(() => rmSync(repo, { recursive: true, force: true }));
  const project = join(repo, "person-blur");
  mkdirSync(join(project, "src"), { recursive: true });
  writeFileSync(join(project, ".gitignore"), "/target\n.auto/\n");
  writeFileSync(join(project, "src", "lib.rs"), "pub fn run() {}\n");
  writeFileSync(join(project, "src", "mask.rs"), "pub fn smooth() {}\n");
  const git = (...args: string[]) => execFileSync("git", args, { cwd: repo, encoding: "utf8" });
  git("init", "-q");
  git("add", ".");
  git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "init");

  writeFileSync(join(project, "src", "lib.rs"), "pub fn run() { let _ = 1; }\n");
  writeFileSync(join(project, "src", "frame_pool.rs"), "pub struct Pool;\n");
  mkdirSync(join(project, ".auto"));
  writeFileSync(join(project, ".auto", "log.jsonl"), `${BASELINE_RUN}\n`);
  mkdirSync(join(project, "target"));
  writeFileSync(join(project, "target", "build.log"), "");
  writeFileSync(join(repo, "README.md"), "outside the project\n");

  assert.deepEqual(changedFiles(project), { edited: ["src/lib.rs"], added: ["src/frame_pool.rs"] });
});

// The session document's rule: keep a change only when it beats the best kept run by 0.5%. This
// runs pi-autoresearch's own keep decision, so it needs the pinned package, which pi installs in
// .pi/npm on its first trusted run in this folder.
const pareto = new URL("../../npm/node_modules/pi-autoresearch/extensions/pi-autoresearch/pareto.ts", import.meta.url);
test(
  "with this setup pi-autoresearch keeps a run only when it is 0.5% better than the best kept run",
  { skip: existsSync(pareto) ? false : "pi-autoresearch is not installed in .pi/npm: run pi --approve here once" },
  async () => {
    // Node strips types only outside node_modules; pareto.ts imports nothing, so it loads alone.
    const source = stripTypeScriptTypes(readFileSync(pareto, "utf8"));
    const { classifyGeoMeanCandidate } = await import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
    // As experiment_set turns its objectives argument into the session's objectives (index.ts):
    // with fewer than 2 of weight above 0 it keeps none, and experiment then uses its one-metric
    // rule, which has no margin.
    const active = SESSION_SETUP.objectives
      .map((o) => ({
        name: o.name,
        unit: o.unit,
        direction: o.direction,
        weight: "weight" in o ? o.weight : 1,
        ...("min_delta_percent" in o ? { minDeltaPercent: o.min_delta_percent } : {}),
      }))
      .filter((o) => o.weight > 0);
    const objectives = active.length >= 2 ? active : [];
    // The night run's third baseline and its floor quality reading.
    const kept = [{ run: 3, commit: "d4d92e9", description: "Baseline measurement", values: { instructions_m_per_frame: 56.81, quality_loss: 0.01 } }];
    const verdict = (instructions: number) =>
      classifyGeoMeanCandidate({ instructions_m_per_frame: instructions, quality_loss: 0.01 }, kept, objectives, null, false).status;

    // 56.77 is a reading that run kept, 0.07% better: noise.
    assert.equal(verdict(56.77), "discard");
    // 56.81 / 56.53 = 1.00495 and 56.81 / 56.52 = 1.00513.
    assert.equal(verdict(56.53), "discard");
    assert.equal(verdict(56.52), "keep");
  },
);
