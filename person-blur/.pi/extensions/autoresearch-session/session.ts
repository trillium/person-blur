// What the overnight loop's session is, and when an experiment may run in it. The pi wiring is in
// index.ts.
//
// pi-autoresearch 2.4.0 cannot hold the session document's 0.5% keep margin by itself:
// - With one metric it keeps any reading better than the best kept one, however small the gain;
//   `min_delta_percent` exists only on `objectives`, and is applied only with 2 or more of them.
// - A reload (every new pi process) reads the objectives back from .auto/log.jsonl without their
//   `min_delta_percent`, so the margin lasts only for the pi process whose experiment_set set it.
// - experiment_set with a metric or objectives, once runs are logged, starts a new baseline
//   segment, unless the call also names a `mode`.
// So the setup below has a second objective at a negligible weight, is applied by experiment_set
// in every pi process, and names `mode`.

import { execFileSync } from "node:child_process";

export const SESSION_SETUP = {
  name: "person-blur: fewer instructions per frame",
  objectives: [
    // Kept only when best / new is at least 1.005 (pi-autoresearch's geomean gain, here this one
    // metric's), i.e. about 0.5% fewer instructions than the best kept run. autoresearch.md
    // explains why 0.5: it is about three times the reading's spread.
    { name: "instructions_m_per_frame", unit: "M", direction: "lower", min_delta_percent: 0.5 },
    // Here only so that the margin above applies. Its weight leaves the decision to the metric
    // above, and the bench fails any run where it leaves its floor of 0.010.
    { name: "quality_loss", unit: "", direction: "lower", weight: 1e-6 },
  ],
  strategy: "geomean",
  mode: "on",
} as const;

/**
 * The arguments experiment_set runs with in place of the model's `input`: the setup above, or only
 * the mode when the call stops or pauses the loop.
 */
export function experimentSetInput(input: Readonly<Record<string, unknown>>): Record<string, unknown> {
  // The model stops its pi run this way when it has no idea left; the setup's mode "on" would
  // undo that, and the model would call again until the night's deadline. A call with only a mode
  // writes no config line, and the night script's next pi run resumes the session.
  if (input.mode === "off" || input.mode === "paused") return { mode: input.mode };
  return structuredClone(SESSION_SETUP) as Record<string, unknown>;
}

/**
 * Seconds pi-autoresearch lets one experiment take, in place of its default of 600. It counts by the
 * clock and records a longer experiment as a crash, so on a busy machine the default would reject a
 * change for the load. The bench stops a change that loops or hangs by itself, by the work it did
 * (scripts/resource-guard.sh); this, with the guard's 2 minute wait for memory before it, only has to
 * end within the 30 minutes without output after which ultra-night stops the night.
 */
export const EXPERIMENT_TIMEOUT_S = 1500;

/** Whether the session's current segment, as .auto/log.jsonl records it, has a kept run: its baseline. */
export function hasBaseline(logText: string): boolean {
  // Read the way pi-autoresearch 2.4.0 reads it (jsonl.ts, reconstructJsonlState): a config line
  // starts a new segment unless it says resetBaseline false or no run has been logged yet, and an
  // ignored run does not count.
  let anyRun = false;
  let segment = new Map<number, unknown>();
  const ignored = new Set<number>();
  for (const line of logText.split("\n")) {
    let entry: unknown;
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    if (entry === null || typeof entry !== "object") continue;
    const { type, run, status, resetBaseline } = entry as Record<string, unknown>;
    if (type === "config") {
      if (resetBaseline !== false && anyRun) segment = new Map();
    } else if (type === "ignore" && typeof run === "number") {
      ignored.add(run);
    } else if (type === "unignore" && typeof run === "number") {
      ignored.delete(run);
    } else if (typeof run === "number") {
      anyRun = true;
      segment.set(run, status);
    }
  }
  return [...segment].some(([run, status]) => status === "keep" && !ignored.has(run));
}

/** Files that differ from the last commit, relative to the project folder, .auto/ left out. */
export interface Changes {
  /** Committed files whose content differs. */
  edited: readonly string[];
  /** New files git does not ignore. */
  added: readonly string[];
}

export interface ExperimentState extends Changes {
  /** experiment_set has applied SESSION_SETUP in this pi process. */
  setUp: boolean;
  /** The current segment has a baseline (`hasBaseline`). */
  baseline: boolean;
}

/** Why `experiment` may not run now, or undefined when it may. Written for the model. */
export function experimentRefusal({ setUp, baseline, edited, added }: ExperimentState): string | undefined {
  if (!setUp) {
    return (
      "Call experiment_set first. In this project it applies the session's fixed setup, with its 0.5% keep " +
      "margin, and keeps the baseline and results already logged; the arguments you pass are replaced."
    );
  }
  if (!baseline) {
    const changed = [...edited, ...added];
    if (changed.length === 0) return undefined;
    return (
      "The session has no baseline yet, and its first experiment must measure the unchanged code. " +
      `These files differ from the last commit: ${changed.join(", ")}. ` +
      "Undo them (git checkout -- <file>, and delete new files), then call experiment again."
    );
  }
  // A new file changes the build only through a committed one that uses it (a mod line, an
  // include_str!), so a new file alone, such as notes or a module nothing declares, measures the
  // same code again.
  if (edited.some((file) => file.startsWith("src/"))) return undefined;
  const addedInSrc = added.filter((file) => file.startsWith("src/"));
  return (
    "No committed file under src/ differs from the last kept commit, so this experiment would measure the same code again. " +
    (addedInSrc.length > 0
      ? `New files (${addedInSrc.join(", ")}) change nothing until a file the build already uses refers to them, ` +
        "such as a mod line in src/lib.rs. "
      : "") +
    "The experiment tool only builds and measures what is on disk; it never changes code. " +
    "First change one file you may edit (see .auto/prompt.md) with the edit or write tool, " +
    "then call experiment with a description of that change."
  );
}

/**
 * What differs from HEAD in `cwd`, relative to it. git status would give paths relative to the
 * repository's top, which is above the project folder.
 */
export function changedFiles(cwd: string): Changes {
  const git = (...args: string[]) =>
    execFileSync("git", args, { cwd, encoding: "utf8" })
      .split("\0")
      .filter((path) => path !== "" && !path.startsWith(".auto/"));
  return {
    edited: git("diff", "--name-only", "-z", "--relative", "HEAD", "--"),
    added: git("ls-files", "-z", "--others", "--exclude-standard"),
  };
}
