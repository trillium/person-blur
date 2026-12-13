// Holds the overnight loop to its session document: every experiment_set applies the session's
// fixed setup (see session.ts for why pi-autoresearch 2.4.0 needs it in every pi process) unless
// it stops or pauses the loop, and an experiment runs only on a code change once the session has
// its baseline. Loads with the project's other pi settings, which need project trust
// (`pi --approve`).
//
// Files are read relative to pi's working directory, the project folder the night script starts
// pi in; .auto/config.json must not move pi-autoresearch elsewhere with `workingDir`.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { SESSION_SETUP, changedFiles, experimentRefusal, experimentSetInput, hasBaseline } from "./session.ts";

export default function (pi: ExtensionAPI) {
  // Per pi process on purpose: the margin experiment_set sets is lost on the next process's reload.
  let setUp = false;
  const setupCalls = new Set<string>();

  pi.on("tool_call", (event, ctx) => {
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
      changed: changedFiles(ctx.cwd),
    });
    return reason ? { block: true, reason } : undefined;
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

function readLog(cwd: string): string {
  try {
    return readFileSync(join(cwd, ".auto", "log.jsonl"), "utf8");
  } catch {
    return "";
  }
}
