# Autoresearch box

Scripts that turn a fresh Linux machine, driven by an AI agent session, into one autoresearch run
on any project, and hand back the best change as a pull request. A Claude cloud session that
clones this repository is the intended machine: the session is the agent, so its usage comes out
of the subscription plan it runs on and the box needs no model API key. person-blur is the first
project; another repository plugs in with one profile file.

## A run

The session follows [`.claude/skills/autoresearch-box/SKILL.md`](../.claude/skills/autoresearch-box/SKILL.md),
which calls `setup.sh` and then the phases of `run.sh`:

1. **hello**: reports the machine before anything else: CPU, memory, disk, GPU or software
   Vulkan, time and resource limits, network reach, toolchains, which credential names exist
   (never their values), and whether the tailnet can use a TUN device or must run in userspace
   (`hello.sh`, also saved as `public/hello.json`). The session adds its own model and tools,
   which a script cannot see.
2. **prepare**: takes the run's whole brief from one bead, read byte for byte over the tailnet or
   handed over as a file; clones the project and starts a branch `autoresearch/<time>-box`.
3. **project**: installs the project's packages, runs its setup, writes the session files in
   `.auto/` and prints what the agent reads before its first experiment.
4. **experiment**, once per idea: the agent changes the project, then `run.sh experiment run
   --description "..."` measures it and keeps or reverts it. The first experiment measures the
   unchanged code as the baseline.
5. **deliver**: writes the summary and, when a change was kept, pushes the branch and opens a pull
   request, or lists the steps for the session to do with its own GitHub access. It never merges;
   a person reviews the pull request.
6. **comment**: posts the summary and the pull request's address on the bead.

## The metric is the run's own

Each run measures its own baseline first, on the same machine, and every figure in its summary
is a change from that baseline: the project's metric, CPU time, peak memory and wall-clock time.
Nothing is compared with another machine. Two machines of the same kind read the same build
differently (0.8% apart on two of GitHub's x86_64 runners for person-blur), so a run refuses to
start on an experiment log that came from elsewhere and always begins a fresh one.

A project whose bench prints its own CPU, memory and wall readings names them in its profile.
Otherwise the box wraps the bench in `meter.py`, which adds `box_cpu_s`, `box_peak_rss_mb` and
`box_wall_s` from the operating system's accounting of the bench's processes.

## The agent and the experiment tool

The agent chooses and makes each change. The experiment tool (`experiment.mjs`, through `run.sh
experiment`) decides what stays, whatever the agent does:

- It keeps a change, and commits it on the run's branch, only when the project's checks pass and
  its metric beats the best kept reading by `keep_margin_pct` (default 0.5%). Anything else is
  reverted to the last kept commit. A bench that fails or prints no metric is a crash.
- Only the profile's `scope` may differ from the last commit; never the bench, the session
  document, the profile, `.auto/` or anything outside the project's folder.
- It refuses to start an experiment past `AUTORESEARCH_MAX_EXPERIMENTS` (default 30) or after the
  run's hours (`AUTORESEARCH_HOURS`, default 5), both given to `run.sh hello`.
- It logs every experiment to `.auto/log.jsonl` in pi-autoresearch 2.4.0's format, which
  `summary.mjs` reads.

A project with an experiment tool of its own names it in its profile, and `run.sh experiment`
runs that tool instead, with the run's cap and deadline in `AUTORESEARCH_MAX_EXPERIMENTS`,
`MAX_EXPERIMENTS` and `AUTORESEARCH_DEADLINE`.

### Studio mode: the box thinks, another machine measures

person-blur's tool can also leave the measuring to the project's own Mac, so that a box with no
Apple GPU judges nothing (a change that read 71% fewer instructions on a box read 0% on the M1).
One agent in the box picks and makes each change; `run.sh experiment studio run --description "..."`
commits it as a try, pushes it to a try branch (`autoresearch/<run branch>-try`), asks GitHub Actions
for Studio bench on `main` with the try and the last kept commit (a self-hosted Mac runs it:
tests, the output floor, then both commits counted in turn), waits in stretches under 10 minutes
(`studio wait` goes on) and reads the verdict from the run's annotation. `KEEP` pushes the run
branch; `DISCARD` and `FAILED` return to the last kept commit. A run queued 20 minutes is cancelled and
the session stops; one running 45 minutes is cancelled and not measured; a try that was not measured, or a run
with no verdict, is never a discard and is asked for once more. The profile's experiment command sets `PERSON_BLUR_STUDIO=1`, which makes the tool's local `run` refuse. There is no manager above the agent,
no helper agent, and a pull request only for a winner, which a person reviews and merges. The session's own
`GH_TOKEN` or `GITHUB_TOKEN` does the dispatch, so the box holds no key for it: `run.sh` passes those two
to the tool's `studio` subcommands only, and every other command goes without them.

## Plugging in a project

Add `autoresearch-box.json` at the top of the repository. The fields are described at the top of
`profile.mjs`; `node autoresearch-box/profile.mjs check <file>` checks one. The smallest useful
profile names a folder, a bench that prints `METRIC <name>=<number>`, a goal and the metric:

```json
{
  "workdir": ".",
  "bench": "bench.sh",
  "goal": "Make count_primes in primes.py faster while it still returns the same counts.",
  "metric": { "name": "primes_ms", "direction": "lower" },
  "scope": ["primes.py"],
  "checks": ["python3 test_primes.py"]
}
```

That is `examples/toy/`, which the tests run. person-blur's profile (`../autoresearch-box.json`)
keeps its own session document, system packages and Rust toolchain, and names its own experiment
tool, `scripts/claude-experiment.ts`, with the skill that goes with it.

## Starting a run

A person starts every run; nothing in this repository starts an agent session. Open a Claude cloud
session on this repository and ask it to follow the `autoresearch-box` skill, naming the project
(`owner/name`), the experiment cap, the hours and the bead that holds the brief, or pasting the
brief itself. The session needs push access to the project to open the pull request.

The same commands run on any Ubuntu or Debian machine with an agent session in a clone of this
repository:

```sh
bash autoresearch-box/setup.sh
AUTORESEARCH_MAX_EXPERIMENTS=20 AUTORESEARCH_HOURS=3 bash autoresearch-box/run.sh hello
AUTORESEARCH_BRIEF_FILE=brief.md AUTORESEARCH_REPO=owner/name bash autoresearch-box/run.sh prepare
bash autoresearch-box/run.sh project
bash autoresearch-box/run.sh experiment run --description "Baseline"
# ...the agent's experiments...
bash autoresearch-box/run.sh deliver
```

`run.sh` lists every input. `setup.sh` installs the box's tools (node and tailscale, and with root
or passwordless sudo git, curl, jq, python3 and the mariadb client), checking each download against
its published SHA-256 sum.
The run's state lives in `~/.cache/autoresearch-run`, so each phase can be a separate command.

## Reading the brief from beads (optional)

With `TS_AUTHKEY` and the `BEADS_*` variables in the session's environment, `prepare` reads the
brief from its bead itself and `comment` posts the summary there. Without them the session hands
the brief over as a file, and the bead comment comes back in its final report.

**Tailnet.** Merge `tailnet-policy.hujson` into the tailnet's policy, with the beads server's
address in place of its placeholder: boxes join as `tag:autoresearch` and may open only the beads
server's SQL port. Then create an auth key that is **reusable, ephemeral and tagged
`tag:autoresearch`**, or an OAuth client allowed to create such keys (its secret, with
`?ephemeral=true&preauthorized=true` appended, works as the key and does not expire). Reusable
because a run joins twice, ephemeral so each node leaves the tailnet when the run ends.

`tailnet.sh` keeps tailscaled's state in memory, which also makes the node ephemeral, logs out as
soon as the beads work is done, runs with `--shields-up`, and refuses to stay on the tailnet if
the node came up without the tag. It uses the kernel's TUN device when there is one and the box
has root, and userspace networking otherwise, reaching the beads server through a local
forwarder (`forward.mjs`, port 13307).

**Beads.** The beads store is a Dolt SQL server. Give the box its own server user with only what
it needs, for example:

```sql
CREATE USER 'autoresearch'@'%' IDENTIFIED BY '...';
GRANT SELECT ON beads.issues TO 'autoresearch'@'%';
GRANT INSERT ON beads.comments TO 'autoresearch'@'%';
```

`bead.sh` reads the brief as the bead's description, byte for byte, and records its SHA-256; the
summary and pull request name the bead and that hash, never the brief's words. A comment is added
to the working set of the server's branch, where every reader sees it at once; the next commit
of the beads store takes it into history.

**Environment:** `TS_AUTHKEY`, `BEADS_HOST` (the beads server's tailnet address), `BEADS_USER`,
`BEADS_PASSWORD`, `BEADS_DATABASE`, and optionally `BEADS_PORT` (default 3307). With
`AUTORESEARCH_GH_TOKEN`, a fine-grained token with contents and pull-request write access to the
project, `deliver` pushes the branch and opens the pull request itself.

## What stays private

The scripts print no brief or secret. The brief stays in the run folder's `private/` part; its
`public/` part holds what may be shown: the machine report, the summary, the pull request's title
and address, and the bead comment. The project's setup, checks and bench, and its experiment tool except its `studio` subcommands, run with
the box's own secrets removed from their environment (the `studio` subcommands keep `GH_TOKEN` and
`GITHUB_TOKEN`, to dispatch and read a GitHub Actions run, and lose the rest): names starting `TS_`, `BEADS_` or `MYSQL_`,
and names ending in `TOKEN`, `PASSWORD`, `_PWD`, `SECRET`, `AUTHKEY`, `AUTH_KEY` or `_API_KEY`. The agent itself can read
whatever its session can, so give a session only the secrets above.

## Tests

```sh
node --test 'autoresearch-box/test/*.test.mjs'   # summaries of real person-blur logs; the experiment tool
bash autoresearch-box/test/run.test.sh          # a whole run on the toy project, the test as the agent
bash autoresearch-box/test/tailnet-bead.test.sh # Linux: a local headscale and Dolt server stand in
```

The first two run anywhere with node, python3 and git. The experiment tool's tests check its keep
rule against every decision of a real person-blur night, and its baseline, commits, reverts,
checks, scope, cap and deadline on the toy project. The third needs Linux and network access:
it downloads headscale and Dolt, starts both, and checks that a box joins with an ephemeral tagged
key in both tailnet modes, reads a brief byte for byte, posts a comment, cannot open another port,
leaves the tailnet and stops its tailscaled when done, can join again, and that a key without the
tag is refused.
