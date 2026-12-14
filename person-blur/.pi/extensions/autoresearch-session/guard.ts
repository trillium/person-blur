// What the loop's model may touch and when it may measure. The pi wiring is in index.ts; the keep
// margin and baseline rules are in session.ts.

import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { readFileSync, realpathSync } from "node:fs";
import { basename, dirname, join, relative, resolve } from "node:path";

export interface Target {
  id: string;
  /** Files, relative to the project folder, that a run on this target may edit. */
  files: readonly string[];
  idea: string;
}

/** tuning/targets.json: one target per pi run, the night script rotates through them. */
export function parseTargets(json: string): Target[] {
  const list: unknown = JSON.parse(json);
  if (!Array.isArray(list) || list.length === 0) throw new Error("targets.json must be a non-empty list");
  return list.map((entry: Record<string, unknown>) => {
    const { id, files, idea } = entry;
    if (typeof id !== "string" || typeof idea !== "string" || !Array.isArray(files) || files.length === 0) {
      throw new Error(`target needs id, idea and files: ${JSON.stringify(entry)}`);
    }
    for (const file of files) {
      if (typeof file !== "string" || !file.startsWith("src/")) throw new Error(`target ${id}: ${String(file)} is not under src/`);
    }
    return { id, idea, files: files as string[] };
  });
}

/** The files a run may edit: its target's, or every target's when none is named. */
export function editableFiles(targets: readonly Target[], targetId: string | undefined): string[] | undefined {
  if (!targetId) return [...new Set(targets.flatMap((t) => t.files))];
  return targets.find((t) => t.id === targetId)?.files.slice();
}

const PATH_TOOLS = new Set(["edit", "write"]);

/**
 * `path` with its symbolic links resolved, so two spellings of one file compare equal. On macOS the
 * temp folder /var/folders is a link into /private/var: node gives a hook its own folder by the real
 * path, while the model names files by the folder its session started in, link and all. A path that
 * does not resolve, such as a file not written yet, resolves as far as it does and keeps the rest.
 */
function realPath(path: string): string {
  const rest: string[] = [];
  for (let at = resolve(path); ; at = dirname(at)) {
    try {
      return join(realpathSync(at), ...rest);
    } catch {
      if (dirname(at) === at) return resolve(path);
      rest.unshift(basename(at));
    }
  }
}

/** Why a tool call may not run, or undefined. Written for the model. */
export function toolRefusal(toolName: string, input: Readonly<Record<string, unknown>>, cwd: string, editable: readonly string[]): string | undefined {
  if (toolName === "bash") return "bash is not available in this loop: use read, edit, write, cargo_check and experiment.";
  if (!PATH_TOOLS.has(toolName)) return undefined;
  const raw = input.path ?? input.file_path;
  if (typeof raw !== "string") return `${toolName} needs a path.`;
  const rel = relative(realPath(cwd), realPath(resolve(cwd, raw)));
  if (editable.includes(rel)) return undefined;
  return `${rel} is not a file you may edit now. Edit only: ${editable.join(", ")}.`;
}

/** A fingerprint of the code under src/ that differs from HEAD, tracked or new. */
export function srcFingerprint(cwd: string): string {
  const git = (...args: string[]) => execFileSync("git", args, { cwd, encoding: "utf8", maxBuffer: 1 << 26 });
  const hash = createHash("sha256");
  hash.update(git("diff", "HEAD", "--relative", "--", "src"));
  for (const file of git("ls-files", "-z", "--others", "--exclude-standard", "--", "src").split("\0").filter(Boolean).sort()) {
    hash.update(file).update(readFileSync(join(cwd, file)));
  }
  return hash.digest("hex");
}

/** Why `experiment` may not run on code that cargo_check has not passed, or undefined. */
export function checkRefusal(checkedFingerprint: string | undefined, current: string): string | undefined {
  if (checkedFingerprint === current) return undefined;
  return (
    "The code on disk has not passed cargo_check. Call cargo_check first: it compiles in seconds, " +
    "while experiment spends over a minute and then records a compile error as a failed run."
  );
}
