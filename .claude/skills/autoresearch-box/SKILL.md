---
name: autoresearch-box
description: Run one autoresearch session on a project from a fresh Linux cloud box, such as a Claude cloud session - report the machine, take the brief from one bead, measure a baseline, try changes one at a time with the box's experiment tool, then open the best result as a pull request. Use when a bead or message asks for an autoresearch box run.
---

# One autoresearch box run

You are the agent of one autoresearch run, and the only one: start no helper agents and answer to no
manager. You choose and make each change. The box's scripts in `autoresearch-box/` measure it on this
machine, keep or revert it, and hold the run's limits. A project whose profile says the box does not
measure (Studio mode, below) has the tries measured on another machine instead.
Work from the top of this repository, the one that holds `autoresearch-box/`. Setup and a single
experiment can each take many minutes, so give every command a long timeout (30 minutes).

## 1. Read what you were handed

The bead or message that started you is the run's brief. Take from it:

- the project, as `owner/name` on GitHub (default: this repository);
- the experiment cap (default 30) and the hours experiments may start in (default 5);
- the bead's id, when it came from a bead.

Never shorten, reword or quote the brief anywhere public.

## 2. Set up and report the machine

```sh
bash autoresearch-box/setup.sh
AUTORESEARCH_MAX_EXPERIMENTS=<cap> AUTORESEARCH_HOURS=<hours> bash autoresearch-box/run.sh hello
```

Keep the report for the end. Add to it the model you are and the tools you have: the script cannot
see them.

## 3. The brief and the project

When the environment has `TS_AUTHKEY` and `BEADS_HOST` set, the box reads the bead itself, byte
for byte, over the tailnet:

```sh
AUTORESEARCH_BEAD=<bead id> AUTORESEARCH_REPO=<owner/name> bash autoresearch-box/run.sh prepare
```

Otherwise write the bead's whole description, unchanged, to a file outside this repository and
give the box that file:

```sh
AUTORESEARCH_BRIEF_FILE=<that file> AUTORESEARCH_REPO=<owner/name> bash autoresearch-box/run.sh prepare
```

Then set the project up. This installs its packages, runs its setup, and prints the project's
folder and what to read before the first experiment:

```sh
bash autoresearch-box/run.sh project
```

## 4. Experiments

Read `.auto/prompt.md` in the project's folder, and the brief. Edit files in that folder, the
clone `run.sh project` named, never in this repository. Then:

1. Run the baseline first, before you change anything:
   `bash autoresearch-box/run.sh experiment run --description "baseline"`. (In Studio mode, below,
   `run` refuses: the baseline is `experiment studio run --description "baseline"`.)
2. Change one thing, for one reason, in a file you may change.
3. `bash autoresearch-box/run.sh experiment run --description "what changed" --hypothesis "why it should help"`.
   The tool keeps and commits the change only when it measures better by the margin and passes
   the project's checks. Otherwise it reverts the change.
4. `bash autoresearch-box/run.sh experiment status` shows the baseline, the best kept reading and
   what is left. Repeat from step 2 until the tool refuses because the cap or the deadline is
   reached, or you have no idea left worth measuring.

If `run.sh project` says the project has its own experiment tool, follow the project's
instructions for its commands and arguments, but run each one as
`bash autoresearch-box/run.sh experiment <arguments>`, so it gets the run's cap and deadline.

**Studio mode.** When the profile's notes say the box does not measure, a try is judged by GitHub
Actions on the project's own Mac, not on this box, and the tool's `run` refuses. Run the project's `studio run` and `studio wait`
commands, each as `bash autoresearch-box/run.sh experiment studio run --description "..."`, and
`studio wait` while the answer is `WAITING` (each waits under 10 minutes: give the command a 600000 ms
timeout). The first run sends the unchanged code and must read DISCARD; it proves the dispatch before any
try is spent. The tool keeps a try only on `KEEP`, and pushes the run branch itself. A try that was never
measured is not a discard: the tool asks again once, then tells you to stop; do so and report its message.
Where the project's default backend on a Mac is Core ML, aim tries at the GPU and mask code.

Do not commit, revert or run the bench yourself. Never change the bench, the session document,
`.auto/` or the profile, and never weaken a test or check to make a change pass.

## 5. Deliver

```sh
bash autoresearch-box/run.sh deliver
```

It writes the summary. When it lists steps, do them with your GitHub access: push the branch, open
a pull request with the title and description it names, then run
`bash autoresearch-box/run.sh comment <the pull request's address>`. Open a pull request only when
a change was kept, and never merge it. A person reviews it.

## 6. Report

End with:

- the machine report, with your model and tools added;
- the summary (`public/summary.md` in the run folder);
- the pull request's address, or why there is none;
- the bead comment (`public/bead-comment.md`) when `run.sh comment` says it could not post it
  itself, so whoever started the run can put it on the bead.
