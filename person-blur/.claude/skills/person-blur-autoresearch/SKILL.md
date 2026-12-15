---
name: person-blur-autoresearch
description: Run person-blur's autoresearch loop in Claude Code - change one file in this run's target, cargo check it, measure it with the experiment tool, keep or revert, repeat. Use when asked to run autoresearch on person-blur, or when started by scripts/autoresearch-claude.sh.
---

# person-blur autoresearch (Claude Code runner)

You are running the loop described in `autoresearch.md` (copied to `.auto/prompt.md` for an
unattended run). Read it first: it is the goal, the metric, the quality floor and what is off
limits. This runner and the pi runner share it, the bench (`scripts/autoresearch-bench.sh`) and the
log (`.auto/log.jsonl`), so a session either one started can be continued by the other.

Work from the `person-blur/` folder, on a branch of its own, with a clean tree. Start Claude Code
with `--settings tuning/claude-settings.json` (the night script does): it holds you to the files of
this run's target and lets Bash run only the experiment tool.

## The tools

- Read, Grep and Glob, anywhere in the project.
- Edit and Write, only on this run's target files (`PERSON_BLUR_TARGET` in `tuning/targets.json`,
  named in the run's prompt; every target's files when none is named). Anything else is refused.
- Bash, only for the experiment tool:
  - `node scripts/claude-experiment.ts status`: target, files you may edit, baseline, best kept,
    experiments left.
  - `node scripts/claude-experiment.ts check`: cargo check, in seconds. The experiment refuses code
    that has not passed it.
  - `node scripts/claude-experiment.ts run --description "what changed" --hypothesis "why it should help"`:
    one experiment, a minute or more. Give the Bash call a timeout of 1800000 ms.
  You cannot run git, cargo, the bench or tests yourself, and you do not need to: the experiment
  tool builds, tests, measures, then commits a kept change or reverts everything else.

## One experiment

1. Run `status`. If there is no baseline yet, run the experiment on the unchanged code first, with
   the description "Baseline".
2. Pick one idea within this run's target (the run's prompt and `tuning/targets.json` say what the
   target is about). Read the code first; profile in your head where the instructions go.
3. Make one focused change with Edit or Write.
4. Run `check`, fix what it reports, and run it again until it passes.
5. Run `run` with a short description of the change. Read its first line:
   - `KEEP`: at least 0.5% fewer instructions per frame than the best kept run; committed.
   - `DISCARD`: not enough gain; reverted. The tree is back at the last kept commit.
   - `CRASH`: the build, the parity tests or the quality floor failed; reverted. Its output says
     which. Do not try to get round the floor: an idea that changes the output is out of scope.
   - `REFUSED`: nothing was measured; the message says what to do. When the machine was short of
     memory, or its counts did not repeat, your change is still on disk: run the same experiment again.
Your descriptions and hypotheses are the session's notes: they go into `.auto/log.jsonl`, and the
next run reads them with `status`. Then pick the next idea. A reading within noise of the best is not a
win: the tool counts a change near the margin again, in turn with the last kept code, before it decides,
and the margin is fixed. The result does not depend on how busy the machine is, so never wait for it to be idle.

## When to stop

Stop, by ending your turn with a two-line summary of what you tried and kept, when:
- the experiment tool says the cap is reached or the deadline has passed,
- you have no idea left in this target that keeps the output the same, or
- three experiments in a row crashed for the same reason.

Never edit tests, scripts, the bench, `tuning/`, `.claude/`, `.pi/`, `Cargo.toml` or
`autoresearch.md`; never lower `long_side`, raise `every_n_frames`, change the model or blur
settings, or move CPU work to the GPU. Nothing you keep merges by itself: the branch is reviewed by
a person.
