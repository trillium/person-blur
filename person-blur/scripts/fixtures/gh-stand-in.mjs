#!/usr/bin/env node
// A stand-in for `gh api` that plays GitHub Actions for scripts/claude-experiment.test.ts. $GH_DIR/scenario.json
// lists one scenario per dispatch, in order: { status, conclusion, createdAgoS, startedAgoS, verdict }. A verdict
// is published as the notice annotation of the dispatched commits, as scripts/studio-verdict.mjs prints it.
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const dir = process.env.GH_DIR;
const args = process.argv.slice(2);
appendFileSync(join(dir, "calls.log"), `${args.join(" ")}\n`);
const out = (value) => console.log(JSON.stringify(value));
const scenario = JSON.parse(readFileSync(join(dir, "scenario.json"), "utf8"));
const path = args.find((a) => a.startsWith("repos/"));
const method = args.includes("-X") ? args[args.indexOf("-X") + 1] : "GET";

if (method === "POST" && path.endsWith("/dispatches")) {
  if (scenario.refuse) {
    console.error("gh: Resource not accessible by integration (HTTP 403)");
    process.exit(1);
  }
  const field = (name) => args.find((a) => a.startsWith(`inputs[${name}]=`))?.split("=")[1];
  const file = join(dir, "dispatches.json");
  const all = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : [];
  all.push({ quick: field("quick"), base: field("base"), try: field("try"), ref: args.find((a) => a.startsWith("ref="))?.slice(4), details: args.includes("return_run_details=true") });
  writeFileSync(file, JSON.stringify(all));
  out({ workflow_run_id: 100 + all.length });
} else if (method === "POST" && path.endsWith("/cancel")) {
  writeFileSync(join(dir, `cancelled-${path.split("/").at(-2)}`), "");
  out({});
} else if (/actions\/runs\/\d+$/.test(path)) {
  const n = Number(path.split("/").at(-1)) - 100;
  const s = scenario.runs[n - 1];
  const ago = (seconds) => new Date(Date.now() - seconds * 1000).toISOString();
  out({ status: s.status, conclusion: s.conclusion ?? null, created_at: ago(s.createdAgoS ?? 5), run_started_at: ago(s.startedAgoS ?? s.createdAgoS ?? 5) });
} else if (path.endsWith("/jobs")) {
  writeFileSync(join(dir, "last-run"), path.split("/")[5]);
  out({ jobs: [{ id: 7, name: "bench" }] });
} else if (path.endsWith("/annotations")) {
  const all = JSON.parse(readFileSync(join(dir, "dispatches.json"), "utf8"));
  const runId = Number(readFileSync(join(dir, "last-run"), "utf8"));
  const s = scenario.runs[runId - 101];
  const sent = all[runId - 101];
  out(s.verdict ? [{ annotation_level: "notice", message: JSON.stringify({ studio_bench: 1, base: sent.base, try: sent.try, ...s.verdict }) }] : []);
} else {
  console.error(`unexpected: ${args.join(" ")}`);
  process.exit(1);
}
