// node --test .pi/extensions/autoresearch-session/index.test.ts
//
// The load-immunity request ("performance without having to deal with whether or not the computer is
// under load"): pi-autoresearch 2.4.0 logs an experiment that fails or passes its time limit as a
// crash and reverts the change, so this extension turns away a machine that cannot measure before the
// experiment starts, and lets one that is only slow take its time. The hooks run here as pi calls
// them, in a scratch project with the real guard script and a cargo that succeeds.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { chmodSync, cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import session from "./index.ts";

const project = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "..");

type Hook = (event: Record<string, unknown>, ctx: { cwd: string }) => unknown;

test("an experiment waits for memory, and then may take longer than pi-autoresearch's 10 minutes", async (t) => {
  const cwd = mkdtempSync(join(tmpdir(), "autoresearch-index-"));
  const before = { ...process.env };
  t.after(() => {
    process.env = before;
    rmSync(cwd, { recursive: true, force: true });
  });
  for (const file of ["scripts/resource-guard.sh", "tuning/targets.json"]) {
    mkdirSync(dirname(join(cwd, file)), { recursive: true });
    cpSync(join(project, file), join(cwd, file));
  }
  mkdirSync(join(cwd, "src"));
  mkdirSync(join(cwd, "bin"));
  writeFileSync(join(cwd, "src", "lib.rs"), "pub fn run() {}\n");
  writeFileSync(join(cwd, "bin", "cargo"), "#!/bin/bash\nexit 0\n");
  chmodSync(join(cwd, "bin", "cargo"), 0o755);
  const git = (...args: string[]) => execFileSync("git", args, { cwd });
  git("init", "-q");
  git("add", ".");
  git("-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "init");
  process.env.PATH = `${join(cwd, "bin")}:${process.env.PATH}`;
  delete process.env.PERSON_BLUR_TARGET;

  const hooks: Record<string, Hook> = {};
  let check: { execute: (...args: unknown[]) => Promise<unknown> } | undefined;
  session({ on: (name: string, hook: Hook) => (hooks[name] = hook), registerTool: (tool: typeof check) => (check = tool) } as never);
  const call = (toolName: string, input: Record<string, unknown>) => hooks.tool_call({ toolName, toolCallId: "c1", input }, { cwd });

  await call("experiment_set", {});
  hooks.tool_result({ toolName: "experiment_set", toolCallId: "c1", content: [{ type: "text", text: "✅ set" }] }, { cwd });
  await check?.execute("c2", {}, undefined, undefined, { cwd });

  Object.assign(process.env, { MIN_FREE_MEM_MIB: "999999999", MEMORY_WAIT_S: "0" });
  const refused = (await call("experiment", { description: "Baseline" })) as { block: boolean; reason: string };
  assert.equal(refused.block, true);
  assert.match(refused.reason, /not measured: \d+ MiB of memory free.*Your change is still on disk/s);

  process.env.MIN_FREE_MEM_MIB = "1";
  const input: Record<string, unknown> = { description: "Baseline" };
  assert.equal(await call("experiment", input), undefined);
  assert.equal(input.timeout_seconds, 1500);
});
