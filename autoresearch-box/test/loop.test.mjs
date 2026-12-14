// node --test autoresearch-box/test/loop.test.mjs
// The brief's spending rule: a nightly dollar budget the run cannot pass, with hosted models whose
// cost pi may not report, and an experiment cap. The worker and planner are the stand-in pi
// (stand-in-pi.mjs), which prints pi's JSON events and runs the toy project's real bench.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { experiments, messageCost, runLoop, scrubbedEnv, sessionSpend } from "../loop.mjs";
import { loopConfig } from "../profile.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const box = join(here, "..");
const prices = JSON.parse(readFileSync(join(box, "prices.json"), "utf8")).models;
const daySession = join(box, "..", "person-blur", "scripts", "fixtures", "runs", "day-session-1.jsonl");

test("a turn whose provider reports no cost is priced from its tokens", () => {
  // The first model turn of a real person-blur session: 4341 tokens in, 68 out, cost 0.
  const real = JSON.parse(readFileSync(daySession, "utf8").split("\n").find((l) => l.includes('"assistant"')));
  assert.equal(real.message.usage.cost.total, 0);
  const asSonnet = { ...real.message, model: "claude-sonnet-5-5" };
  // 4341 x $2 + 68 x $10 per million tokens
  assert.deepEqual(messageCost(asSonnet, prices), { usd: 0.009362, priced: true });
  assert.deepEqual(messageCost(real.message, prices), { usd: 0, priced: false });
});

test("the box's secrets never reach pi; the model's key does", () => {
  const env = scrubbedEnv({
    ANTHROPIC_API_KEY: "k",
    TS_AUTHKEY: "s",
    BEADS_PASSWORD: "s",
    AUTORESEARCH_GH_TOKEN: "s",
    GITHUB_TOKEN: "s",
    ACTIONS_RUNTIME_TOKEN: "s",
    MYSQL_PWD: "s",
    BEADS_HOST: "100.64.0.1",
    TS_CONTROL_URL: "https://control.example.invalid",
    PATH: "/bin",
  });
  assert.deepEqual(Object.keys(env).sort(), ["ANTHROPIC_API_KEY", "PATH"]);
});

function toyRun(t, overrides = {}) {
  const dir = mkdtempSync(join(tmpdir(), "box-loop-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const workdir = join(dir, "toy");
  cpSync(join(box, "examples", "toy"), workdir, { recursive: true, filter: (p) => !p.includes("__pycache__") });
  const git = (...a) => execFileSync("git", a, { cwd: workdir, stdio: "pipe" });
  git("init", "-q", "-b", "main");
  git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", ".");
  git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "toy");
  git("config", "user.name", "t");
  git("config", "user.email", "t@example.invalid");
  git("switch", "-q", "-c", "autoresearch/test-box");
  const runDir = join(dir, "run");
  execFileSync("mkdir", ["-p", join(runDir, "private"), join(workdir, ".auto")]);
  writeFileSync(join(runDir, "private", "brief.md"), "Make count_primes faster.\n");
  const profile = JSON.parse(readFileSync(join(workdir, "autoresearch-box.json"), "utf8"));
  execFileSync("node", [join(box, "profile.mjs"), "session", join(workdir, "autoresearch-box.json"), workdir, box]);
  const config = loopConfig(profile, workdir, runDir, box, {
    AUTORESEARCH_PI: join(here, "stand-in-pi.mjs"),
    AUTORESEARCH_DEADLINE: String(Math.floor(Date.now() / 1000) + 3600),
    ...overrides,
  });
  return { config, workdir, runDir, log: join(workdir, ".auto", "log.jsonl") };
}

test("the loop stops at the experiment cap and keeps the measured improvement as a commit", async (t) => {
  const { config, workdir, log } = toyRun(t, { AUTORESEARCH_MAX_EXPERIMENTS: "3", AUTORESEARCH_BUDGET_USD: "1" });
  const state = await runLoop(config, { log: () => {} });
  assert.equal(state.stopReason, "experiment cap of 3 reached");
  assert.deepEqual(experiments(log).map((e) => e.status), ["keep", "keep", "discard"]);
  const commits = execFileSync("git", ["log", "--format=%s", "main..HEAD"], { cwd: workdir, encoding: "utf8" }).trim();
  assert.equal(commits, "Test divisors only up to the square root of n");
});

test("a runaway worker is stopped at the budget, and the spend is counted from pi's session files too", async (t) => {
  process.env.STAND_IN_HANG = "1";
  process.env.STAND_IN_TURN_USD = "0.05";
  t.after(() => {
    delete process.env.STAND_IN_HANG;
    delete process.env.STAND_IN_TURN_USD;
  });
  const { config, runDir } = toyRun(t, { AUTORESEARCH_MAX_EXPERIMENTS: "30", AUTORESEARCH_BUDGET_USD: "1" });
  const state = await runLoop(config, { log: () => {} });
  assert.match(state.stopReason, /^budget of \$1 spent to within \$0.25$/);
  assert.equal(state.rounds[0].result, "budget of $1 reached");
  // Stopped on the turn that reached $1: no more than one $0.05 turn past it.
  assert.ok(state.spentUsd >= 1 && state.spentUsd <= 1.05 + 1e-9, `spent ${state.spentUsd}`);
  assert.ok(Math.abs(sessionSpend(join(runDir, "sessions"), prices) - state.spentUsd) < 0.051);
});

test("a model with no price anywhere is stopped at its first turn instead of spending unmetered", async (t) => {
  process.env.STAND_IN_TURN_USD = "0";
  process.env.STAND_IN_HANG = "1";
  t.after(() => {
    delete process.env.STAND_IN_TURN_USD;
    delete process.env.STAND_IN_HANG;
  });
  const { config } = toyRun(t, { AUTORESEARCH_WORKER_MODEL: "other/unpriced-model" });
  const state = await runLoop(config, { log: () => {} });
  assert.equal(state.stopReason, "no price for unpriced-model");
  assert.equal(state.rounds[0].result, "no price for unpriced-model, so the budget cannot be held; add it to prices.json");
});
