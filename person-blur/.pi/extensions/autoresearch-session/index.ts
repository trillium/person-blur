// Holds the overnight loop to its session document: every experiment_set applies the session's
// fixed setup (see session.ts for why pi-autoresearch 2.4.0 needs it in every pi process) unless
// it stops or pauses the loop, and an experiment runs only on a code change once the session has
// its baseline. Loads with the project's other pi settings, which need project trust
// (`pi --approve`).
//
// Files are read relative to pi's working directory, the project folder the night script starts
// pi in; .auto/config.json must not move pi-autoresearch elsewhere with `workingDir`.
import { execFile } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { checkRefusal, editableFiles, parseTargets, srcFingerprint, toolRefusal } from "./guard.ts";
import { EXPERIMENT_TIMEOUT_S, SESSION_SETUP, changedFiles, experimentRefusal, experimentSetInput, hasBaseline } from "./session.ts";

export default function (pi: ExtensionAPI) {
  // Per pi process on purpose: the margin experiment_set sets is lost on the next process's reload.
  let setUp = false;
  const setupCalls = new Set<string>();
  // The code cargo_check last passed, as srcFingerprint reads it.
  let checked: string | undefined;

  // -j 4 and a deadline keep a build the model broke from taking the machine, whose other heavy
  // runs are waiting on the night's load hold.
  pi.registerTool({
    name: "cargo_check",
    label: "Cargo check",
    description:
      "Compile the library and the benchmark without running anything, in seconds. Call it after every edit and fix what it reports before calling experiment, which refuses code that has not passed it.",
    parameters: { type: "object", properties: {}, additionalProperties: false } as never,
    async execute(_id, _params, signal, _onUpdate, ctx) {
      const before = srcFingerprint(ctx.cwd);
      const { code, output } = await new Promise<{ code: number; output: string }>((resolve) => {
        execFile(
          "cargo",
          ["check", "--release", "--lib", "--bin", "person-blur-bench", "-j", "4", "--message-format", "short", "-q"],
          { cwd: ctx.cwd, timeout: 300_000, maxBuffer: 1 << 24, signal },
          (error, stdout, stderr) =>
            resolve({ code: error ? ((error as { code?: number }).code ?? 1) : 0, output: `${stdout}${stderr}`.trim() }),
        );
      });
      if (code === 0) checked = before;
      const text = code === 0 ? "cargo check passed. Call experiment." : `cargo check failed:\n${output.split("\n").slice(0, 40).join("\n")}`;
      return { content: [{ type: "text" as const, text }], details: { ok: code === 0 } };
    },
  });

  pi.on("tool_call", async (event, ctx) => {
    const targets = readTargets(ctx.cwd);
    const editable = editableFiles(targets, process.env.PERSON_BLUR_TARGET);
    if (!editable) return { block: true, reason: `Unknown target ${process.env.PERSON_BLUR_TARGET}.` };
    const refusal = toolRefusal(event.toolName, event.input as Record<string, unknown>, ctx.cwd, editable);
    if (refusal) return { block: true, reason: refusal };
    if (event.toolName === "experiment_set") {
      const input = event.input as Record<string, unknown>;
      const replacement = experimentSetInput(input);
      for (const key of Object.keys(input)) delete input[key];
      Object.assign(input, replacement);
      if (replacement.mode === SESSION_SETUP.mode) setupCalls.add(event.toolCallId);
      return;
    }
    if (event.toolName !== "experiment") return;
    const reason = experimentRefusal({
      setUp,
      baseline: hasBaseline(readLog(ctx.cwd)),
      ...changedFiles(ctx.cwd),
    });
    if (reason) return { block: true, reason };
    const unchecked = checkRefusal(checked, srcFingerprint(ctx.cwd));
    if (unchecked) return { block: true, reason: unchecked };
    // pi-autoresearch records any failure of the bench as a crash and reverts the change, so a machine
    // with no memory to run it is turned away here, before the experiment starts.
    const short = await memoryRefusal(ctx.cwd);
    if (short) return { block: true, reason: short };
    (event.input as Record<string, unknown>).timeout_seconds = EXPERIMENT_TIMEOUT_S;
    return undefined;
  });

  pi.on("tool_result", (event) => {
    if (event.toolName !== "experiment_set" || !setupCalls.delete(event.toolCallId)) return;
    const text = event.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("");
    // pi-autoresearch reports its own failures as text starting with ❌ or ⚠️, not as isError.
    if (event.isError || !text.startsWith("✅")) return;
    setUp = true;
    const note =
      "\n\nThis project replaced the arguments with its fixed setup. instructions_m_per_frame decides: " +
      "a run is kept only when it is at least 0.5% better than the best kept run. quality_loss is listed " +
      "only so that margin applies. Next: change code in a file you may edit, then call experiment.";
    return { content: [...event.content, { type: "text" as const, text: note }] };
  });
}

/** Why the machine has no room for an experiment, once the guard's own wait for memory is over. */
export function memoryRefusal(cwd: string): Promise<string | undefined> {
  return new Promise((resolve) => {
    execFile("bash", ["-c", "source scripts/resource-guard.sh && wait_for_memory"], { cwd }, (error, _stdout, stderr) =>
      resolve(error ? `This machine cannot run the experiment now (${stderr.trim()}). Your change is still on disk: call experiment again.` : undefined),
    );
  });
}

function readTargets(cwd: string) {
  return parseTargets(readFileSync(join(cwd, "tuning", "targets.json"), "utf8"));
}

function readLog(cwd: string): string {
  try {
    return readFileSync(join(cwd, ".auto", "log.jsonl"), "utf8");
  } catch {
    return "";
  }
}
