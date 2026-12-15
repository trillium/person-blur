// node --test scripts/claude-experiment.test.ts
//
// PEB-21: a Claude Code runner beside pi's, logging to the same .auto/log.jsonl. The experiment tool
// runs here in a scratch git repository with a stand-in bench that replays readings and a cargo
// that succeeds: the build and the clip are not what these test. Its lines are read back with the
// pi extension's and the runs page's own readers, so a log either runner wrote reads the same.
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { chmodSync, cpSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { bestKept, configLine, currentSegment, decide, outsideRefusal, parseMetrics } from "./claude-experiment.ts";
import { refusal } from "./claude-guard.ts";
import { hasBaseline } from "../.pi/extensions/autoresearch-session/session.ts";
import { summarizeLog } from "./autoresearch-runs.mjs";

const project = join(dirname(fileURLToPath(import.meta.url)), "..");
const fixture = (name: string) => readFileSync(join(project, "scripts", "fixtures", name), "utf8");

test("the config line is pi-autoresearch's, as a pi night wrote it", () => {
  const piConfig = JSON.parse(fixture("runs/night-log.jsonl").split("\n")[0]);
  assert.deepEqual(configLine(100), piConfig);
});

test("segments, the best kept reading and the margin read pi's log as pi does", () => {
  const log = fixture("runs/night-log.jsonl");
  assert.equal(currentSegment(log), 0);
  assert.equal(bestKept(log), Math.min(...log.split("\n").filter(Boolean).map((l) => JSON.parse(l)).filter((e) => e.status === "keep").map((e) => e.metric)));
  assert.equal(currentSegment(`${log}{"type":"config"}\n`), 1);
  assert.equal(currentSegment(`${log}{"type":"config","resetBaseline":false}\n`), 0);
  assert.equal(bestKept(`${log}{"type":"config"}\n`), undefined);
  assert.deepEqual(decide(56.0, undefined), { status: "keep" });
  assert.equal(decide(56.0 / 1.005, 56.0).status, "keep");
  const small = decide(55.9, 56.0);
  assert.equal(small.status, "discard");
  assert.match(small.reason ?? "", /gain \+0\.18% below min_delta_percent \(0\.50%\)/);
  assert.equal(decide(57, 56).status, "discard");
});

test("METRIC lines are read; other output is not", () => {
  assert.deepEqual(parseMetrics("noise\nMETRIC instructions_m_per_frame=56.12\nMETRIC quality_loss=0.01\nMETRIC x=-1.5e-3\nMETRIC bad=abc\n"), {
    instructions_m_per_frame: 56.12,
    quality_loss: 0.01,
    x: -0.0015,
  });
});

test("a change outside the run's files is refused before anything is measured", () => {
  assert.equal(outsideRefusal({ edited: ["src/segment.rs"], added: [] }, ["src/segment.rs"]), undefined);
  assert.match(outsideRefusal({ edited: ["src/segment.rs", "tests/model.rs"], added: ["notes.md"] }, ["src/segment.rs"]) ?? "", /tests\/model\.rs, notes\.md/);
});

test("the hook lets the loop read, edit its target and run the experiment tool, and nothing else", () => {
  const files = ["src/segment.rs"];
  assert.equal(refusal("Read", { file_path: join(project, "tests/model.rs") }, files), undefined);
  assert.equal(refusal("Grep", { pattern: "x" }, files), undefined);
  assert.equal(refusal("Edit", { file_path: join(project, "src/segment.rs") }, files), undefined);
  assert.equal(refusal("Write", { file_path: "src/segment.rs" }, files), undefined);
  assert.match(refusal("Edit", { file_path: join(project, "scripts/autoresearch-bench.sh") }, files) ?? "", /not a file you may edit/);
  assert.match(refusal("MultiEdit", { file_path: join(project, "src/lib.rs") }, files) ?? "", /not a file you may edit/);
  assert.match(refusal("Write", { file_path: join(project, "../obs-person-blur/x.c") }, files) ?? "", /not a file you may edit/);
  assert.equal(refusal("Bash", { command: "node scripts/claude-experiment.ts check" }, files), undefined);
  assert.equal(refusal("Bash", { command: "node scripts/claude-experiment.ts status" }, files), undefined);
  assert.equal(refusal("Bash", { command: 'node scripts/claude-experiment.ts run --description "Reuse the input tensor"' }, files), undefined);
  for (const command of [
    "cargo test",
    "git commit -am x",
    "node scripts/claude-experiment.ts run --description x; git push",
    "node scripts/claude-experiment.ts run --description x && rm -rf src",
    'node scripts/claude-experiment.ts run --description "$(cat /etc/passwd)"',
    "node scripts/claude-experiment.ts run --description x > tuning/targets.json",
    "node scripts/claude-experiment.ts check\ncargo test",
    "MAX_EXPERIMENTS=1000 node scripts/claude-experiment.ts run --description x",
  ]) {
    assert.ok(refusal("Bash", { command }, files), command);
  }
  for (const tool of ["WebFetch", "WebSearch", "Agent", "Task", "NotebookEdit", "mcp__github__push"]) assert.ok(refusal(tool, {}, files), tool);
});

test("the hook answers Claude Code with a deny, and says nothing for an allowed call", () => {
  const hook = (event: unknown, env: Record<string, string> = {}) =>
    spawnSync("node", [join(project, "scripts/claude-guard.ts")], { input: JSON.stringify(event), encoding: "utf8", env: { ...process.env, ...env } });
  const denied = hook({ tool_name: "Edit", tool_input: { file_path: join(project, "src/gpu.rs") } }, { PERSON_BLUR_TARGET: "segment-input" });
  assert.equal(denied.status, 0);
  const out = JSON.parse(denied.stdout);
  assert.equal(out.hookSpecificOutput.permissionDecision, "deny");
  assert.match(out.hookSpecificOutput.permissionDecisionReason, /Edit only: src\/segment\.rs/);
  const allowed = hook({ tool_name: "Edit", tool_input: { file_path: join(project, "src/gpu.rs") } }, { PERSON_BLUR_TARGET: "gpu-upload" });
  assert.equal(allowed.status, 0);
  assert.equal(allowed.stdout, "");
  const unknown = hook({ tool_name: "Read", tool_input: {} }, { PERSON_BLUR_TARGET: "nope" });
  assert.equal(JSON.parse(unknown.stdout).hookSpecificOutput.permissionDecision, "deny");
  const garbage = spawnSync("node", [join(project, "scripts/claude-guard.ts")], { input: "not json", encoding: "utf8" });
  assert.equal(JSON.parse(garbage.stdout).hookSpecificOutput.permissionDecision, "deny");
});

// A scratch copy of what the experiment tool needs, as its own git repository.
function scratch() {
  const dir = mkdtempSync(join(tmpdir(), "claude-experiment-"));
  for (const file of [
    "scripts/claude-experiment.ts",
    "scripts/claude-guard.ts",
    ".pi/extensions/autoresearch-session/guard.ts",
    ".pi/extensions/autoresearch-session/session.ts",
    "tuning/targets.json",
  ]) {
    mkdirSync(join(dir, dirname(file)), { recursive: true });
    cpSync(join(project, file), join(dir, file));
  }
  mkdirSync(join(dir, "src"));
  mkdirSync(join(dir, "bin"));
  for (const file of ["segment.rs", "lib.rs", "mask.rs"]) writeFileSync(join(dir, "src", file), `// ${file}\n`);
  writeFileSync(join(dir, ".gitignore"), ".auto/\n/bin\n");
  // The bench stand-in prints the next line of readings, "metric quality", or does what it says: "fail",
  // or "full" for a machine without the memory to measure.
  writeFileSync(
    join(dir, "scripts/autoresearch-bench.sh"),
    `#!/bin/bash
cd "$(dirname "$0")/.."
n=$(cat calls 2>/dev/null || echo 0); echo $((n + 1)) > calls
line=$(sed -n "$((n + 1))p" readings)
[ "$line" != full ] || { echo "not measured: 900 MiB of memory free after 120s, the experiment needs 4096" >&2; exit 75; }
[ "$line" != fail ] || { echo "floor broken: tests failed" >&2; exit 1; }
read -r metric quality <<< "$line"
echo "METRIC instructions_m_per_frame=$metric"
echo "METRIC quality_loss=$quality"
echo "METRIC cpu_ms_per_frame=7.5"
`,
  );
  writeFileSync(join(dir, "bin/cargo"), "#!/bin/bash\nexit 0\n");
  chmodSync(join(dir, "scripts/autoresearch-bench.sh"), 0o755);
  chmodSync(join(dir, "bin/cargo"), 0o755);
  const git = (...args: string[]) => execFileSync("git", args, { cwd: dir, encoding: "utf8" }).trim();
  git("init", "-q", "-b", "main");
  git("-c", "user.name=t", "-c", "user.email=t@example.com", "add", "-A");
  git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "start");
  return { dir, git };
}

test("the experiment tool takes a baseline, keeps past the margin, reverts the rest, and stops at the cap", () => {
  const { dir, git } = scratch();
  try {
    writeFileSync(join(dir, "readings"), ["56.00 0.01", "full", "55.00 0.01", "54.95 0.01", "fail"].join("\n"));
    const env = {
      ...process.env,
      PATH: `${join(dir, "bin")}:${process.env.PATH}`,
      PERSON_BLUR_TARGET: "segment-input",
      MAX_EXPERIMENTS: "4",
      GIT_AUTHOR_NAME: "t",
      GIT_AUTHOR_EMAIL: "t@example.com",
      GIT_COMMITTER_NAME: "t",
      GIT_COMMITTER_EMAIL: "t@example.com",
    };
    const tool = (...args: string[]) => spawnSync("node", [join(dir, "scripts/claude-experiment.ts"), ...args], { cwd: dir, encoding: "utf8", env });
    const log = () => readFileSync(join(dir, ".auto/log.jsonl"), "utf8");
    const lines = () => log().split("\n").filter(Boolean).map((l) => JSON.parse(l));
    // git status lists the readings and calls files as new: keep them out of "what changed".
    writeFileSync(join(dir, ".git/info/exclude"), "readings\ncalls\n");

    let r = tool("run", "--description", "Baseline");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /has not passed cargo check/);

    assert.equal(tool("check").status, 0);
    r = tool("run", "--description", "Baseline");
    assert.equal(r.status, 0, r.stdout + r.stderr);
    assert.match(r.stdout, /^BASELINE #1: instructions_m_per_frame 56/);
    assert.equal(lines()[0].type, "config");
    assert.equal(lines()[1].status, "keep");
    assert.ok(hasBaseline(log()));

    r = tool("run", "--description", "Nothing changed");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /No committed file under src\/ differs/);

    writeFileSync(join(dir, "src/mask.rs"), "// changed outside the target\n");
    tool("check");
    r = tool("run", "--description", "Mask");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /not files you may edit in this run: src\/mask\.rs/);
    git("checkout", "--", "src/mask.rs");

    writeFileSync(join(dir, "src/segment.rs"), "// faster\n");
    r = tool("run", "--description", "Unchecked");
    assert.equal(r.status, 3, "an edit after check needs a new check");
    tool("check");
    // The load-immunity request: what the machine is doing is never held against a change. The
    // experiment that could not run leaves no line, and the same change is measured next.
    r = tool("run", "--description", "Reuse the input tensor");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /^REFUSED: This machine could not run the experiment \(not measured: 900 MiB of memory free/);
    assert.equal(readFileSync(join(dir, "src/segment.rs"), "utf8"), "// faster\n");
    assert.equal(lines().filter((l) => typeof l.run === "number").length, 1);

    r = tool("run", "--description", "Reuse the input tensor", "--hypothesis", "one allocation fewer");
    assert.match(r.stdout, /KEEP #2: instructions_m_per_frame 55, 1\.82% below the best kept 56\. Committed as /);
    assert.match(git("log", "-1", "--format=%s"), /^autoresearch #2: Reuse the input tensor$/);
    assert.equal(git("status", "--porcelain", "--", "src"), "");

    writeFileSync(join(dir, "src/segment.rs"), "// a little faster\n");
    tool("check");
    r = tool("run", "--description", "Tiny");
    assert.match(r.stdout, /DISCARD #3: .*gain \+0\.09% below min_delta_percent/);
    assert.equal(readFileSync(join(dir, "src/segment.rs"), "utf8"), "// faster\n");

    writeFileSync(join(dir, "src/segment.rs"), "// broken\n");
    tool("check");
    r = tool("run", "--description", "Breaks parity");
    assert.match(r.stdout, /CRASH #4: .*reverted\.\nfloor broken: tests failed/);
    assert.equal(readFileSync(join(dir, "src/segment.rs"), "utf8"), "// faster\n");

    writeFileSync(join(dir, "src/segment.rs"), "// again\n");
    tool("check");
    r = tool("run", "--description", "Over the cap");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /cap of 4/);

    const runs = lines().filter((l) => typeof l.run === "number");
    assert.deepEqual(runs.map((l) => [l.run, l.status, l.metric]), [
      [1, "keep", 56],
      [2, "keep", 55],
      [3, "discard", 54.95],
      [4, "crash", 0],
    ]);
    assert.deepEqual(runs[1].metrics, { quality_loss: 0.01, cpu_ms_per_frame: 7.5 });
    assert.equal(runs[1].asi.hypothesis, "one allocation fewer");
    assert.equal(runs[3].asi.rollback_reason, "benchmark failed (exit 1)");
    for (const l of runs) {
      assert.equal(l.metricName, "instructions_m_per_frame");
      assert.equal(l.segment, 0);
      assert.equal(typeof l.timing.runSeconds, "number");
    }
    // The runs page reads it as it reads a pi night's.
    const summary = summarizeLog(log());
    assert.equal(summary.baseline, 56);
    assert.equal(summary.best, 55);
    assert.equal(summary.discarded, 1);
    assert.equal(summary.failed, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

// A bug found running these tests on a Mac, where the temp folder /var/folders is a link into
// /private/var; tuning/claude-settings.json starts the hook by $CLAUDE_PROJECT_DIR, which can run
// through such a link too. Started through the link, the experiment tool did nothing and exited 0, the
// hook refused no call, and once it ran it refused every edit.
test("the experiment tool and the hook work when started through a link to the project", () => {
  const { dir } = scratch();
  const link = `${dir}-link`;
  symlinkSync(dir, link);
  try {
    const env = { ...process.env, PERSON_BLUR_TARGET: "segment-input" };
    const status = spawnSync("node", [join(link, "scripts/claude-experiment.ts"), "status"], { cwd: link, encoding: "utf8", env });
    assert.equal(status.status, 0, status.stderr);
    assert.match(status.stdout, /^target: segment-input; files you may edit: src\/segment\.rs$/m);
    assert.match(status.stdout, /^baseline: none yet/m);

    const edit = (file: string) =>
      spawnSync("node", [join(link, "scripts/claude-guard.ts")], {
        cwd: link,
        input: JSON.stringify({ tool_name: "Edit", tool_input: { file_path: file } }),
        encoding: "utf8",
        env,
      });
    const denied = edit(join(link, "tuning/targets.json"));
    assert.equal(denied.status, 0, denied.stderr);
    assert.match(JSON.parse(denied.stdout || "{}").hookSpecificOutput?.permissionDecisionReason ?? "(no deny)", /^tuning\/targets\.json is not a file you may edit now/);
    assert.equal(edit(join(link, "src/segment.rs")).stdout, "");
    assert.equal(edit(join(realpathSync(dir), "src/segment.rs")).stdout, "");
  } finally {
    rmSync(link, { force: true });
    rmSync(dir, { recursive: true, force: true });
  }
});
