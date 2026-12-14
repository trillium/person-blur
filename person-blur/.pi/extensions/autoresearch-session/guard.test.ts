// node --test .pi/extensions/autoresearch-session/guard.test.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { checkRefusal, editableFiles, parseTargets, srcFingerprint, toolRefusal } from "./guard.ts";

const targets = parseTargets(readFileSync(new URL("../../../tuning/targets.json", import.meta.url), "utf8"));
const cwd = "/work/person-blur";

// Task DOTF-122: one target per run. A night's model wandered across files and a run's change
// could not be told from the next one's.
test("a run on a target may edit only that target's files", () => {
  const editable = editableFiles(targets, "mask-smoothing");
  assert.deepEqual(editable, ["src/mask.rs", "src/cpu.rs", "src/lib.rs"]);
  assert.equal(toolRefusal("edit", { path: "src/mask.rs" }, cwd, editable!), undefined);
  assert.equal(toolRefusal("write", { path: `${cwd}/src/cpu.rs` }, cwd, editable!), undefined);
  assert.match(toolRefusal("edit", { path: "src/segment.rs" }, cwd, editable!) ?? "", /not a file you may edit/);
});

// The session document's off-limits list: these files define the measurement.
test("edit and write refuse the measurement, the tests and paths that climb out of the folder", () => {
  const editable = editableFiles(targets, undefined)!;
  for (const path of ["tests/backend_parity.rs", "scripts/autoresearch-bench.sh", "autoresearch.md", ".pi/extensions/autoresearch-session/guard.ts", "src/../tests/model.rs", "../obs-person-blur/x.rs", "/etc/hosts"]) {
    assert.match(toolRefusal("write", { path }, cwd, editable) ?? "", /not a file you may edit/, path);
  }
  assert.match(toolRefusal("edit", {}, cwd, editable) ?? "", /needs a path/);
});

test("bash is refused and read-only tools are not", () => {
  assert.match(toolRefusal("bash", { command: "git checkout ." }, cwd, []) ?? "", /bash is not available/);
  assert.equal(toolRefusal("read", { path: "tests/model.rs" }, cwd, []), undefined);
});

test("an unknown target edits nothing, and with none named every target's files are open", () => {
  assert.equal(editableFiles(targets, "no-such-target"), undefined);
  assert.ok(editableFiles(targets, undefined)!.includes("src/gpu.rs"));
});

test("targets must name files under src/", () => {
  assert.throws(() => parseTargets('[{"id":"a","idea":"x","files":["tests/model.rs"]}]'), /not under src/);
  assert.throws(() => parseTargets("[]"), /non-empty/);
});

// A night's experiments spent over a minute each to record a compile error.
test("experiment waits for a cargo_check pass of the exact code on disk", (t) => {
  const repo = mkdtempSync(join(tmpdir(), "guard-"));
  t.after(() => rmSync(repo, { recursive: true, force: true }));
  mkdirSync(join(repo, "src"));
  writeFileSync(join(repo, "src", "lib.rs"), "pub fn run() {}\n");
  const git = (...args: string[]) => execFileSync("git", args, { cwd: repo, encoding: "utf8" });
  git("init", "-q");
  git("add", ".");
  git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init");

  const clean = srcFingerprint(repo);
  assert.match(checkRefusal(undefined, clean) ?? "", /Call cargo_check first/);
  assert.equal(checkRefusal(clean, clean), undefined);

  writeFileSync(join(repo, "src", "lib.rs"), "pub fn run() { let _ = 1; }\n");
  const edited = srcFingerprint(repo);
  assert.notEqual(edited, clean);
  assert.match(checkRefusal(clean, edited) ?? "", /Call cargo_check first/);

  writeFileSync(join(repo, "src", "pool.rs"), "pub struct Pool;\n");
  assert.notEqual(srcFingerprint(repo), edited);
});
