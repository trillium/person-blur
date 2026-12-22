#!/usr/bin/env node
// The verdict of one autoresearch try on the Studio bench (.github/workflows/studio-bench.yml, "try"
// input), written from what scripts/studio-try.sh left in results/:
//
//   node scripts/studio-verdict.mjs results           prints the notice annotation and writes results/result.json
//
// Four verdicts, which the loop's box tool (scripts/claude-experiment.ts) reads back from the annotation:
//   KEEP          base / try instructions per frame is at least KEEP_RATIO
//   DISCARD       the gain is smaller, or nothing the bench builds differs from base
//   FAILED        a check on the try failed (failed.txt: "<check>: <detail>"); no timing was taken
//   NOT MEASURED  the counts are missing, so nothing is known of the try
// The tool trusts a verdict only when both commit ids in it are the ones it dispatched.
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/** The session's keep margin (autoresearch.md, scripts/autoresearch-bench.sh KEEP_RATIO). */
export const KEEP_RATIO = 1.005;

/**
 * `failed` is the text of failed.txt, `unchanged` whether nothing the bench builds differs (unchanged.txt
 * is there) and `ab` ab.json, parsed: what studio-try.sh left in results/.
 */
export function judge({ base, head, failed, unchanged, ab }) {
  const result = { verdict: "NOT MEASURED", base, try: head };
  if (failed) {
    const [check, ...detail] = failed.trim().split(": ");
    return { ...result, verdict: "FAILED", check, detail: detail.join(": ") };
  }
  if (unchanged) return { ...result, verdict: "DISCARD", detail: "nothing the bench builds differs from base" };
  const variant = ab?.results?.[0];
  const counts = variant?.instructions;
  if (!counts || !Number.isFinite(counts.base) || !Number.isFinite(counts.head) || counts.head <= 0) {
    return { ...result, detail: "the instruction counts are missing" };
  }
  const ratio = counts.base / counts.head;
  return {
    ...result,
    verdict: ratio >= KEEP_RATIO - 1e-12 ? "KEEP" : "DISCARD",
    base_m: round(counts.base),
    try_m: round(counts.head),
    ratio: round(ratio, 4),
    time: variant.time ? { verdict: variant.verdict, change_pct: round(variant.time.change_pct, 2) } : { verdict: variant.verdict },
  };
}

const round = (n, places = 3) => Math.round(n * 10 ** places) / 10 ** places;
const readIfThere = (file) => (existsSync(file) ? readFileSync(file, "utf8") : undefined);

/** A workflow command's message may hold no newline or percent sign unescaped. */
const escapeMessage = (text) => text.replaceAll("%", "%25").replaceAll("\r", "%0D").replaceAll("\n", "%0A");

function main() {
  const [dir, ...extra] = process.argv.slice(2);
  const { TRY, BASE } = process.env;
  if (!dir || extra.length > 0 || !TRY || !BASE) {
    console.error("usage: TRY=<commit> BASE=<commit> studio-verdict.mjs <results folder>");
    process.exit(2);
  }
  const abText = readIfThere(join(dir, "ab.json"));
  const result = judge({
    base: BASE,
    head: TRY,
    failed: readIfThere(join(dir, "failed.txt")),
    unchanged: existsSync(join(dir, "unchanged.txt")),
    ab: abText ? JSON.parse(abText) : undefined,
  });
  writeFileSync(join(dir, "result.json"), `${JSON.stringify(result, null, 2)}\n`);
  const line = JSON.stringify({ studio_bench: 1, ...result });
  console.log(`::notice title=Studio bench verdict::${escapeMessage(line)}`);
  const summary = process.env.GITHUB_STEP_SUMMARY;
  if (summary) appendFileSync(summary, `### Verdict: ${result.verdict}\n\n\`\`\`json\n${line}\n\`\`\`\n`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
