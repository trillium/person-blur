# Autoresearch box

A throwaway machine that runs one [pi-autoresearch](https://github.com/davebcn87/pi-autoresearch)
session on any project and hands back the best change as a pull request. person-blur is its
first project; another repository plugs in with one profile file. It runs on a fresh
GitHub-hosted runner (`.github/workflows/autoresearch-box.yml`) or any Ubuntu machine.

A run has four phases, each a step of the workflow (`run.sh <phase>`, or `run.sh all`):

1. **hello**: reports the machine before anything else: CPU, memory, disk, GPU or software
   Vulkan, time and resource limits, network reach, toolchains, which credential names exist
   (never their values), the agent's models and tools, and whether the tailnet can use a TUN
   device or must run in userspace (`hello.sh`, also saved as `public/hello.json`).
2. **prepare**: joins the tailnet, reads the run's whole brief from one bead, leaves the tailnet,
   clones the project and starts a branch `autoresearch/<time>-box`.
3. **loop**: installs the project's packages, runs its setup, writes pi-autoresearch's session
   files (`run.sh project` does only this, so a profile can be checked with no model), and runs
   rounds of a planner and a worker (`loop.mjs`) until the experiment cap, the deadline or the
   budget.
4. **deliver**: pushes the branch and opens a pull request when a change was kept, then joins the
   tailnet again to post the summary on the bead. It never merges.

## The metric is the run's own

Each run measures its own baseline first, on the same machine, and every figure in its summary
is a change from that baseline: the project's metric, CPU time, peak memory and wall-clock time.
Nothing is compared with another machine. Two machines of the same kind read the same build
differently (0.8% apart on two of GitHub's x86_64 runners for person-blur), so a run refuses to
start on a pi-autoresearch log that came from elsewhere and always begins a fresh one.

A project whose bench prints its own CPU, memory and wall readings names them in its profile.
Otherwise the box wraps the bench in `meter.py`, which adds `box_cpu_s`, `box_peak_rss_mb` and
`box_wall_s` from the operating system's accounting of the bench's processes.

## Models and money

The planner, a strong hosted model (default `anthropic/claude-opus-5-5`), reads the project and
the results so far with read-only tools and names up to three changes. The worker, a cheaper one
(default `anthropic/claude-sonnet-5-5`), makes them through pi-autoresearch's `experiment` tool,
which measures each and keeps or reverts it. Both run through pi with `--tools`, so each model
gets only the tools named for it.

`AUTORESEARCH_BUDGET_USD` (default 20, refused above `AUTORESEARCH_BUDGET_CEILING_USD`, default
70) is a hard limit: the loop adds up every model turn's cost as it arrives and stops pi the moment
the run would pass it. pi's own cost figure is used when its provider reports one; otherwise the
cost comes from the token counts and `prices.json`, and a model with no price stops the run
rather than spending unmetered. `AUTORESEARCH_MAX_EXPERIMENTS` (default 30) caps experiments.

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
  "scope": ["primes.py"]
}
```

That is `examples/toy/`, which the tests run. person-blur's profile (`../autoresearch-box.json`)
also keeps its own session document, tools (`cargo_check`), targets and system packages.

## Running it

On GitHub, run the workflow **Autoresearch box** with a bead id, or set the repository variable
`AUTORESEARCH_NIGHTLY_BEAD` for a nightly run. Locally, with no tailnet or bead:

```sh
AUTORESEARCH_BRIEF_FILE=brief.md AUTORESEARCH_REPO=owner/name AUTORESEARCH_NO_PUSH=1 \
  ANTHROPIC_API_KEY=... autoresearch-box/run.sh all
```

`run.sh` lists every input. `setup.sh` installs the box's tools on a fresh machine (node, a pinned
pi, tailscale, the mariadb client), checking each download against its published SHA-256 sum.

## One-time setup for the workflow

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

**Repository secrets:** `ANTHROPIC_API_KEY`, `TS_AUTHKEY`, `BEADS_HOST` (the beads server's
tailnet address), `BEADS_USER`, `BEADS_PASSWORD`, `BEADS_DATABASE`, and optionally
`AUTORESEARCH_GH_TOKEN`. **Variables:** optionally `BEADS_PORT` (default 3307),
`AUTORESEARCH_NIGHTLY_BEAD`, `AUTORESEARCH_NIGHTLY_REPO`, `AUTORESEARCH_BUDGET_USD`,
`AUTORESEARCH_MAX_EXPERIMENTS` and the two model names.

Without `AUTORESEARCH_GH_TOKEN` the job opens the pull request with its own token, which needs
**Allow GitHub Actions to create and approve pull requests** (Settings, Actions, General); a pull
request opened that way starts no workflow runs of its own. A fine-grained token with contents
and pull-request write access to the project does both, and is needed for a project in another
repository.

## What stays private

On a public repository the job's log and artifacts are public. The scripts print no brief, plan or
secret; pi's error output is shown with the brief's lines removed; only the run folder's `public/`
part (machine report, summary, loop record, pull request link) is uploaded. The brief, the
planner's plans and pi's session files stay on the runner and go with it.

Each workflow step receives only the secrets it uses: the model key only in the loop step, the
tailnet key and beads password only in the two beads steps. Within a step, pi and the project's
setup run with the box's own secrets removed from their environment. The model key has to stay,
and a model with a file-reading tool can read files the same user can read; keep the key's own
spending limit at the provider as a second cap.

## Tests

```sh
node --test 'autoresearch-box/test/*.test.mjs'  # summary on real person-blur logs, costs, budget and cap
bash autoresearch-box/test/run.test.sh         # all four phases on the toy project, with a stand-in pi
bash autoresearch-box/test/tailnet-bead.test.sh  # Linux: a local headscale and Dolt server stand in
```

The first two run anywhere with node, python3 and git. The third needs Linux and network access:
it downloads headscale and Dolt, starts both, and checks that a box joins with an ephemeral tagged
key in both tailnet modes, reads a brief byte for byte, posts a comment, cannot open another port,
leaves the tailnet and stops its tailscaled when done, can join again, and that a key without the
tag is refused.
