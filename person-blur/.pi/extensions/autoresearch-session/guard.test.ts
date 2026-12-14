// node --test .pi/extensions/autoresearch-session/guard.test.ts
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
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

// A bug found running the Claude runner's tests on a Mac, where the temp folder /var/folders is a link
// into /private/var: the hook got its folder by the real path and the files by the linked one, and
// refused every edit, its target's own files included.
test("edit and write judge the file a path reaches, through a link or not", (t) => {
  const base = realpathSync(mkdtempSync(join(tmpdir(), "guard-link-")));
  t.after(() => rmSync(base, { recursive: true, force: true }));
  const real = join(base, "person-blur");
  mkdirSync(join(real, "src"), { recursive: true });
  mkdirSync(join(real, "tuning"));
  writeFileSync(join(real, "src", "segment.rs"), "// segment\n");
  writeFileSync(join(real, "tuning", "targets.json"), "[]\n");
  const link = join(base, "link");
  symlinkSync(real, link);
  const editable = ["src/segment.rs"];

  assert.equal(toolRefusal("edit", { path: join(link, "src/segment.rs") }, real, editable), undefined);
  assert.equal(toolRefusal("edit", { path: join(real, "src/segment.rs") }, link, editable), undefined);
  assert.equal(toolRefusal("write", { path: "src/segment.rs" }, link, editable), undefined);
  assert.match(toolRefusal("edit", { path: join(link, "tuning/targets.json") }, real, editable) ?? "", /^tuning\/targets\.json is not a file you may edit/);
  assert.match(toolRefusal("write", { path: join(link, "src/new.rs") }, real, editable) ?? "", /^src\/new\.rs is not a file you may edit/);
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
