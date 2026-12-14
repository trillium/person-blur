#!/usr/bin/env node
// The PreToolUse hook of the Claude Code autoresearch loop (tuning/claude-settings.json). Claude Code
// pipes each tool call to it as JSON; it answers with a deny, and the reason, for any call outside
// the loop:
// - Edit, MultiEdit and Write only on the files of this run's target (PERSON_BLUR_TARGET,
//   tuning/targets.json; every target's files when none is named), as the pi extension's tool_call
//   hook does for pi.
// - Bash only for the experiment tool, `node scripts/claude-experiment.ts check|status|run ...`,
//   with nothing chained, piped, redirected or substituted.
// - Read, Grep, Glob and TodoWrite as they are; every other tool is refused.
// The permission rules in tuning/claude-settings.json say the same, and scripts/claude-experiment.ts
// refuses to measure a tree with a change outside the target, so no one layer holds the line alone.
import { readFileSync, realpathSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { editableFiles, parseTargets, toolRefusal } from "../.pi/extensions/autoresearch-session/guard.ts";

const PROJECT = join(dirname(fileURLToPath(import.meta.url)), "..");

const READ_ONLY = new Set(["Read", "Grep", "Glob", "LS", "TodoWrite"]);
const EDITS = new Set(["Edit", "MultiEdit", "Write"]);
const EXPERIMENT = /^node scripts\/claude-experiment\.ts (check|status|run( .*)?)$/s;
// Anything a shell would treat as a second command, a redirect or a substitution.
const SHELL_META = /[;&|<>`$\n\r\\]/;

/** Why the loop may not make this tool call, or undefined. Written for the model. */
export function refusal(toolName: string, input: Record<string, unknown>, editable: readonly string[]): string | undefined {
  if (READ_ONLY.has(toolName)) return undefined;
  if (EDITS.has(toolName)) {
    const path = input.file_path ?? input.path;
    return toolRefusal("edit", { path }, PROJECT, editable);
  }
  if (toolName === "Bash") {
    const command = typeof input.command === "string" ? input.command.trim() : "";
    if (!EXPERIMENT.test(command)) {
      return "In this loop Bash runs only the experiment tool: `node scripts/claude-experiment.ts check`, `... status`, or `... run --description \"...\"`.";
    }
    if (SHELL_META.test(command)) {
      return "Run the experiment tool on its own, with no ; & | < > ` $ or backslash in the command; describe the change in plain words.";
    }
    return undefined;
  }
  return `${toolName} is not available in this loop: use Read, Grep, Glob, Edit, Write and the experiment tool.`;
}

function main(): void {
  let event: Record<string, unknown>;
  try {
    event = JSON.parse(readFileSync(0, "utf8"));
  } catch {
    deny("The loop's guard could not read this tool call.");
    return;
  }
  let reason: string | undefined;
  try {
    const targets = parseTargets(readFileSync(join(PROJECT, "tuning", "targets.json"), "utf8"));
    const editable = editableFiles(targets, process.env.PERSON_BLUR_TARGET);
    reason = editable
      ? refusal(String(event.tool_name ?? ""), (event.tool_input ?? {}) as Record<string, unknown>, editable)
      : `Unknown target ${process.env.PERSON_BLUR_TARGET}.`;
  } catch (error) {
    // Fail closed: a guard that cannot decide refuses.
    reason = `The loop's guard failed: ${(error as Error).message}`;
  }
  if (reason) deny(reason);
}

function deny(reason: string): void {
  process.stdout.write(
    `${JSON.stringify({ hookSpecificOutput: { hookEventName: "PreToolUse", permissionDecision: "deny", permissionDecisionReason: reason } })}\n`,
  );
}

// node loads the script it runs by its real path, while argv[1] keeps the path as typed. Started
// through a link, such as macOS's /var/folders temp folder, an unresolved comparison skips main():
// the hook then prints nothing and refuses no call, leaving only the permission rules, which allow
// Edit and Write on any file.
if (process.argv[1] && realpathSync(fileURLToPath(import.meta.url)) === realpathSync(process.argv[1])) main();
