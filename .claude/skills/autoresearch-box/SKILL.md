---
name: autoresearch-box
description: Run one autoresearch session on a project from a fresh Linux cloud box, such as a Claude cloud session - report the machine, take the brief from one bead, measure a baseline, try changes one at a time with the box's experiment tool, then open the best result as a pull request. Use when a bead or message asks for an autoresearch box run.
---

# One autoresearch box run

You are the agent of one autoresearch run. You choose and make each change. The box's scripts in
`autoresearch-box/` measure it on this machine, keep or revert it, and hold the run's limits.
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
   `bash autoresearch-box/run.sh experiment run --description "baseline"`.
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

Do not commit, revert or run the bench yourself. Never change the bench, the session document,
`.auto/` or the profile, and never weaken a test or check to make a change pass.

## 5. Deliver

```sh
bash autoresearch-box/run.sh deliver
```

It writes the summary. When it lists steps, do them with your GitHub access: push the branch, open
a pull request with the title and description it names, then run
`bash autoresearch-box/run.sh comment <the pull request's address>`. Never merge the pull request.
A person reviews it.

## 6. Report

End with:

- the machine report, with your model and tools added;
- the summary (`public/summary.md` in the run folder);
- the pull request's address, or why there is none;
- the bead comment (`public/bead-comment.md`) when `run.sh comment` says it could not post it
  itself, so whoever started the run can put it on the bead.
