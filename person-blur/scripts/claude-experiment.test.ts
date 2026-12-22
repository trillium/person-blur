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
import { bestKept, configLine, currentSegment, decide, outsideRefusal, parseMetrics, verdictOf, withBaselineReading } from "./claude-experiment.ts";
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

// Studio mode: the same tool, with a bare repository for origin and a `gh` that plays GitHub Actions
// (scripts/fixtures/gh-stand-in.mjs). Every verdict is one the workflow publishes (scripts/studio-verdict.mjs).
function studioScratch(scenario: object) {
  const { dir, git } = scratch();
  const remote = mkdtempSync(join(tmpdir(), "claude-experiment-origin-"));
  const ghDir = mkdtempSync(join(tmpdir(), "claude-experiment-gh-"));
  execFileSync("git", ["init", "-q", "--bare", remote]);
  git("remote", "add", "origin", remote);
  git("checkout", "-q", "-b", "autoresearch/test");
  writeFileSync(join(ghDir, "scenario.json"), JSON.stringify(scenario));
  cpSync(join(project, "scripts/fixtures/gh-stand-in.mjs"), join(dir, "bin/gh"));
  chmodSync(join(dir, "bin/gh"), 0o755);
  writeFileSync(join(dir, ".git/info/exclude"), "readings\ncalls\n");
  const env = {
    ...process.env,
    PATH: `${join(dir, "bin")}:${process.env.PATH}`,
    PERSON_BLUR_TARGET: "segment-input",
    PERSON_BLUR_REPO: "owner/name",
    PERSON_BLUR_STUDIO: "1",
    PERSON_BLUR_STUDIO_REF: "inf/the-branch",
    PERSON_BLUR_STUDIO_POLL_S: "0.01",
    PERSON_BLUR_STUDIO_STRETCH_S: "0.2",
    GH_DIR: ghDir,
    MAX_EXPERIMENTS: "6",
    GIT_AUTHOR_NAME: "t",
    GIT_AUTHOR_EMAIL: "t@example.com",
    GIT_COMMITTER_NAME: "t",
    GIT_COMMITTER_EMAIL: "t@example.com",
  };
  const tool = (...args: string[]) => spawnSync("node", [join(dir, "scripts/claude-experiment.ts"), ...args], { cwd: dir, encoding: "utf8", env });
  const edit = (text: string) => {
    writeFileSync(join(dir, "src/segment.rs"), `// ${text}\n`);
    tool("check");
  };
  const log = () => readFileSync(join(dir, ".auto/log.jsonl"), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
  const dispatches = () => JSON.parse(readFileSync(join(ghDir, "dispatches.json"), "utf8")) as { quick: string; base: string; try: string; ref: string; details: boolean }[];
  const cleanup = () => [dir, remote, ghDir].forEach((d) => rmSync(d, { recursive: true, force: true }));
  return { dir, git, remote, ghDir, tool, edit, log, dispatches, cleanup };
}

const done = (verdict: object | null, extra: object = {}) => ({ status: "completed", conclusion: "success", verdict, ...extra });

test("Studio mode: the unchanged first run, then KEEP pushes, DISCARD and FAILED return to the last kept commit", () => {
  const s = studioScratch({
    runs: [
      done({ verdict: "DISCARD", detail: "nothing the bench builds differs from base" }),
      done({ verdict: "KEEP", base_m: 42.37, try_m: 28.44, ratio: 1.4898 }),
      done({ verdict: "DISCARD", base_m: 28.44, try_m: 28.4, ratio: 1.0014 }),
      done({ verdict: "FAILED", check: "tests", detail: "cargo test --release failed: test parity FAILED" }),
    ],
  });
  try {
    const remoteRef = (ref: string) => execFileSync("git", ["--git-dir", s.remote, "rev-parse", "--verify", "-q", ref], { encoding: "utf8" }).trim();
    const start = s.git("rev-parse", "HEAD");

    let r = s.tool("studio", "run", "--description", "Baseline");
    assert.equal(r.status, 0, r.stdout + r.stderr);
    assert.match(r.stdout, /^Asked the Studio to judge .* against .* \(run 101\)\./);
    assert.match(r.stdout, /BASELINE #1: the Studio read the unchanged code as DISCARD/);
    assert.deepEqual(s.dispatches()[0], { quick: "true", base: start, try: start, ref: "inf/the-branch", details: true });
    assert.equal(remoteRef("autoresearch/test-try"), start, "the try branch holds the unchanged commit");

    s.edit("faster");
    r = s.tool("studio", "run", "--description", "Reuse the input tensor", "--hypothesis", "one allocation fewer");
    assert.match(r.stdout, /KEEP #2: 28\.44 M instructions per frame against 42\.37 M, 48\.98% fewer\. Committed as [0-9a-f]{7}\. Pushed to the run branch\./);
    const kept = s.git("rev-parse", "HEAD");
    assert.notEqual(kept, start);
    assert.deepEqual(s.dispatches()[1], { quick: "true", base: start, try: kept, ref: "inf/the-branch", details: true });
    assert.equal(remoteRef("autoresearch/test"), kept, "a KEEP advances the run branch");
    assert.match(s.git("log", "-1", "--format=%s"), /^autoresearch #2: Reuse the input tensor$/);

    s.edit("a little faster");
    r = s.tool("studio", "run", "--description", "Tiny");
    assert.match(r.stdout, /DISCARD #3: 28\.4 M instructions per frame against 28\.44 M: gain \+0\.14% below min_delta_percent/);
    assert.equal(s.git("rev-parse", "HEAD"), kept, "a DISCARD returns to the last kept commit");
    assert.equal(readFileSync(join(s.dir, "src/segment.rs"), "utf8"), "// faster\n");
    assert.equal(s.dispatches()[2].base, kept);

    s.edit("breaks parity");
    r = s.tool("studio", "run", "--description", "Breaks parity");
    assert.match(r.stdout, /CRASH #4: the Studio's tests check failed: cargo test --release failed: test parity FAILED\. The change was reverted to /);
    assert.equal(s.git("rev-parse", "HEAD"), kept);
    assert.equal(remoteRef("autoresearch/test"), kept, "only a KEEP pushes the run branch");

    const runs = s.log().filter((l) => typeof l.run === "number");
    assert.deepEqual(runs.map((l) => [l.run, l.status, l.metric]), [
      [1, "keep", 42.37],
      [2, "keep", 28.44],
      [3, "discard", 28.4],
      [4, "crash", 0],
    ]);
    assert.match(runs[0].asi.note, /as the base of the first counted try\.$/);
    assert.equal(runs[0].metric, 42.37, "the first KEEP counted the unchanged code, which is the baseline's reading");
    assert.equal(runs[1].asi.hypothesis, "one allocation fewer");
    assert.equal(runs[1].asi.studio_run, 102);
    assert.equal(runs[3].asi.rollback_reason, "tests: cargo test --release failed: test parity FAILED");
    assert.ok(hasBaseline(readFileSync(join(s.dir, ".auto/log.jsonl"), "utf8")));
    const summary = summarizeLog(readFileSync(join(s.dir, ".auto/log.jsonl"), "utf8"));
    assert.equal(summary.baseline, 42.37);
    assert.equal(summary.best, 28.44);
    assert.equal(summary.failed, 1);
  } finally {
    s.cleanup();
  }
});

test("Studio mode: an unchanged first run that is not DISCARD stops the session", () => {
  const s = studioScratch({ runs: [done({ verdict: "FAILED", check: "input", detail: "the try is on no autoresearch/ branch" })] });
  try {
    const r = s.tool("studio", "run", "--description", "Baseline");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /read FAILED \(input: the try is on no autoresearch\/ branch\) where DISCARD was expected/);
    const again = s.tool("studio", "wait");
    assert.equal(again.status, 3, again.stdout + again.stderr);
    assert.equal(s.log().filter((l) => typeof l.run === "number").length, 0);
  } finally {
    s.cleanup();
  }
});

test("Studio mode: a missing verdict, a cancelled run or NOT MEASURED is asked for once more and never logged as a discard", () => {
  const s = studioScratch({
    runs: [
      done({ verdict: "DISCARD" }),
      done(null),
      done({ verdict: "NOT MEASURED", detail: "the instruction counts are missing" }),
      { status: "completed", conclusion: "cancelled", verdict: null },
      done({ verdict: "KEEP", base_m: 42.37, try_m: 28.44, ratio: 1.4898 }),
      done({ verdict: "NOT MEASURED", detail: "the instruction counts are missing" }),
      done(null),
    ],
  });
  try {
    s.tool("studio", "run", "--description", "Baseline");
    s.edit("one");
    // The first answer has no verdict, the second is NOT MEASURED: stop, with the try kept on the branch and nothing logged.
    let r = s.tool("studio", "run", "--description", "First try");
    assert.equal(r.status, 3, r.stdout);
    assert.match(r.stdout, /Asked the Studio again \(the run published no verdict for these commits\); waiting for run 103\./);
    assert.match(r.stdout, /could not measure this try twice \(the Studio could not count it \(the instruction counts are missing\)\)\. It is not a discard/);
    assert.equal(s.dispatches().length, 3);
    assert.equal(s.dispatches()[1].try, s.dispatches()[2].try);
    assert.equal(s.git("rev-parse", "HEAD"), s.dispatches()[1].base, "the unjudged try is not left on the run branch");
    assert.equal(execFileSync("git", ["--git-dir", s.remote, "rev-parse", "autoresearch/test-try"], { encoding: "utf8" }).trim(), s.dispatches()[1].try);
    assert.equal(s.log().filter((l) => typeof l.run === "number").length, 1, JSON.stringify(s.log()));
    assert.equal(s.tool("studio", "run", "--description", "Another").status, 3, "a stopped session starts nothing");
    assert.match(s.tool("status").stdout, /could not measure this try twice/);
  } finally {
    s.cleanup();
  }

  const t = studioScratch({
    runs: [done({ verdict: "DISCARD" }), { status: "completed", conclusion: "cancelled", verdict: null }, done({ verdict: "KEEP", base_m: 42.37, try_m: 28.44, ratio: 1.4898 })],
  });
  try {
    t.tool("studio", "run", "--description", "Baseline");
    t.edit("one");
    const r = t.tool("studio", "run", "--description", "Cancelled once");
    assert.match(r.stdout, /Asked the Studio again \(the run ended cancelled\)/);
    assert.match(r.stdout, /KEEP #2:/);
  } finally {
    t.cleanup();
  }
});

test("Studio mode: a run queued past 20 minutes is cancelled and stops the session; one running past 45 is cancelled and not measured", () => {
  const queued = studioScratch({ runs: [done({ verdict: "DISCARD" }), { status: "queued", createdAgoS: 21 * 60 }] });
  try {
    queued.tool("studio", "run", "--description", "Baseline");
    queued.edit("one");
    const r = queued.tool("studio", "run", "--description", "Queued");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /still queued 20 minutes after it was dispatched and was cancelled: its runner is probably down/);
    assert.ok(readFileSync(join(queued.ghDir, "cancelled-102")).length === 0);
    assert.equal(queued.git("rev-parse", "HEAD"), queued.dispatches()[0].try, "the run branch is back at the last kept commit");
    assert.equal(queued.dispatches().length, 2, "no second dispatch into a dead queue");
  } finally {
    queued.cleanup();
  }

  const slow = studioScratch({
    runs: [done({ verdict: "DISCARD" }), { status: "in_progress", createdAgoS: 50 * 60, startedAgoS: 46 * 60 }, { status: "in_progress", createdAgoS: 50 * 60, startedAgoS: 46 * 60 }],
  });
  try {
    slow.tool("studio", "run", "--description", "Baseline");
    slow.edit("one");
    const r = slow.tool("studio", "run", "--description", "Slow");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /the run was cancelled after 45 minutes of running/);
    assert.match(r.stdout, /could not measure this try twice/);
    assert.equal(slow.git("rev-parse", "HEAD"), slow.dispatches()[0].try);
    assert.equal(slow.log().filter((l) => l.status === "discard").length, 0);
  } finally {
    slow.cleanup();
  }

  const young = studioScratch({ runs: [done({ verdict: "DISCARD" }), { status: "queued", createdAgoS: 10 * 60 }] });
  try {
    young.tool("studio", "run", "--description", "Baseline");
    young.edit("one");
    const r = young.tool("studio", "run", "--description", "Queued a while");
    assert.equal(r.status, 0);
    assert.match(r.stdout, /WAITING: Studio bench run 102 for try [0-9a-f]{7} has not finished\. Run `node scripts\/claude-experiment\.ts studio wait` again\./);
    young.edit("measured on the box");
    const local = young.tool("run", "--description", "x");
    assert.equal(local.status, 3);
    assert.match(local.stdout, /This box does not measure: the Studio does/);
    assert.equal(young.tool("studio", "run", "--description", "Second").status, 3, "one try at a time");
  } finally {
    young.cleanup();
  }
});

test("Studio mode: a refused dispatch undoes the try's commit and stops with the reason", () => {
  const s = studioScratch({ runs: [done({ verdict: "DISCARD" })] });
  try {
    s.tool("studio", "run", "--description", "Baseline");
    const kept = s.git("rev-parse", "HEAD");
    s.edit("one");
    writeFileSync(join(s.ghDir, "scenario.json"), JSON.stringify({ refuse: true, runs: [] }));
    const r = s.tool("studio", "run", "--description", "Refused");
    assert.equal(r.status, 3);
    assert.match(r.stdout, /GitHub refused to start Studio bench \(gh api -X POST: gh: Resource not accessible by integration/);
    assert.equal(s.git("rev-parse", "HEAD"), kept);
    assert.equal(readFileSync(join(s.dir, "src/segment.rs"), "utf8"), "// one\n", "the change is still on disk");
  } finally {
    s.cleanup();
  }
});

test("Studio mode: the first run takes only unchanged code, a run needs a src change that passed check, and the cap and the branch hold", () => {
  const s = studioScratch({ runs: [done({ verdict: "DISCARD" })] });
  try {
    writeFileSync(join(s.dir, "src/segment.rs"), "// early\n");
    let r = s.tool("studio", "run", "--description", "Baseline");
    assert.match(r.stdout, /its first run must send the unchanged code/);
    s.git("checkout", "--", "src/segment.rs");
    s.tool("studio", "run", "--description", "Baseline");
    r = s.tool("studio", "run", "--description", "Nothing");
    assert.match(r.stdout, /No file under src\/ differs/);
    writeFileSync(join(s.dir, "src/segment.rs"), "// unchecked\n");
    r = s.tool("studio", "run", "--description", "Unchecked");
    assert.match(r.stdout, /has not passed cargo check/);
    s.git("checkout", "--", "src/segment.rs");
    s.git("checkout", "-q", "-b", "other");
    r = s.tool("studio", "run", "--description", "Elsewhere");
    assert.match(r.stdout, /judges only commits on an autoresearch\/ branch/);
    assert.equal(s.dispatches().length, 1);
  } finally {
    s.cleanup();
  }
});

test("a verdict is read only when both commits are the ones dispatched", () => {
  const wanted = { try: "b".repeat(40), base: "a".repeat(40) };
  const message = (over: object) => JSON.stringify({ studio_bench: 1, verdict: "KEEP", ...wanted, ...over });
  assert.equal(verdictOf([{ message: message({}) }], wanted)?.verdict, "KEEP");
  assert.equal(verdictOf([{ message: message({ try: "c".repeat(40) }) }], wanted), undefined);
  assert.equal(verdictOf([{ message: message({ base: "c".repeat(40) }) }], wanted), undefined);
  assert.equal(verdictOf([{ message: "Process completed with exit code 1." }, { message: null }, { message: "{not json" }], wanted), undefined);
});

test("the baseline's reading is filled in once, from the first counted try, and never from a later commit", () => {
  const baseline = { run: 1, commit: "90b251d", metric: 0, status: "keep", asi: { note: "The unchanged code." } };
  const log = `${JSON.stringify({ type: "config" })}\n${JSON.stringify(baseline)}\n`;
  const filled = withBaselineReading(log, "90b251d6643ecf7adfe935d2917e02889bc029be", 42.37) ?? "";
  assert.equal(JSON.parse(filled.split("\n")[1]).metric, 42.37);
  assert.equal(withBaselineReading(log, "a358671c181b9ee74a09093fbeaefa75ae65f653", 28.44), undefined);
  assert.equal(withBaselineReading(filled, "90b251d6643ecf7adfe935d2917e02889bc029be", 40), undefined);
  const twice = withBaselineReading(`${JSON.stringify(baseline)}\n${JSON.stringify(baseline)}\n`, "90b251d6643ecf7adfe935d2917e02889bc029be", 42.37) ?? "";
  assert.deepEqual(twice.split("\n").filter(Boolean).map((l) => JSON.parse(l).metric), [42.37, 0], "only the first baseline line is filled");
});

test("Studio mode: a session whose tries all read DISCARD still reports the baseline's count", () => {
  const s = studioScratch({ runs: [done({ verdict: "DISCARD" }), done({ verdict: "DISCARD", base_m: 42.37, try_m: 42.3, ratio: 1.0017 })] });
  try {
    s.tool("studio", "run", "--description", "Baseline");
    s.edit("one");
    s.tool("studio", "run", "--description", "Tiny");
    const runs = s.log().filter((l) => typeof l.run === "number");
    assert.deepEqual(runs.map((l) => [l.status, l.metric]), [["keep", 42.37], ["discard", 42.3]]);
    assert.equal(summarizeLog(readFileSync(join(s.dir, ".auto/log.jsonl"), "utf8")).baseline, 42.37);
  } finally {
    s.cleanup();
  }
});
