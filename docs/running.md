# Running a pass

Why the factory's defaults are what they are, and the decisions an operator
meets. Flags, stages and fields are stated by `bialy --help`, `config/` and
the code; this page links them rather than repeating them. Measurements come
from pass 1 (dataset v1: 3,024 tasks over 16 repositories on nine vLLM
servers), the pass-3 pilots (53 tasks driven end to end through a hosted
provider) and the student dry run on rented H200s.

## Budgets and shards

Pass 1 gave every prompt 60 minutes, and change work did not fit: 52–67% of
bugfix, refactor and multi-part sessions timed out, against 0–2% of questions.
A timed-out session keeps every turn it finished but loses exactly the late
ones: the fix, the verification, the worker legs. So each archetype carries its
own prompt budget, shards are cut per budget and sized to `shard_minutes`, and
the longest start first. A shard keeps what it drove when it is stopped, lists
the tasks it never reached as overdue, and is never driven again.

## Runners and the host contract

Runner containers permit the application's own user namespaces, mount
isolation and syscall supervision, and keep Docker's syscall allowlist and
AppArmor protection of system paths. The profile declares AppArmor policy ABI
4.0, so the runner machine needs AppArmor 4 (Ubuntu 24.04); an older parser
refuses the profile and no shard starts.

Everything the runner asks of the host's binaries (environment variables,
subcommands and flags, row schemas, workflow versions) is recorded in
`config/host-contract.json`. `bialy check --host-checkout DIR`, the `check`
stage and a campaign's source check hold that record to the checkout they
build from, so a name the host stopped declaring stops a run before any
container starts. Adopting a host commit that changes one of those names means
changing the record and the caller together.

What the record cannot state is proved by preflight against the real image: a
mock turn with no provider call, the scanner over a fixture, and for student
collection a capture rendered for the declared student and a real compaction.
Unattended approvals and fixed question answers are explicit collection
assumptions.

A run stops on its first fault by default (`run.fail_fast`), keeps its stores
and a typed `fault.json`, and refuses to spend again on restart; repair the
cause and start a fresh run. `bialy run-faults` reads what went wrong.

## Campaigns

A campaign is planned offline, then driven:

```bash
bialy campaign plan --config campaign.yaml --out /path/to/new-plan
bialy campaign run --plan /path/to/new-plan
bialy campaign report --run /path/to/new-plan/run
```

`plan` writes a new, read-only directory that freezes the configuration, the
profile from `config/campaign.yaml`, the source commits, the scenario bank and
its split, the fallback rate and the evaluation policy. A run refuses a plan
whose files changed: plan a new directory instead of editing one. The runner
image carries its source commit in the `pw.host_commit` label, and its
training contract must name the same commit.

Profiles: `dry-run` qualifies mechanics only, `pilot` measures a small
collection and qualifies nothing for promotion, and `full` runs the selector
segment, then the student segment.

**Scenarios.** Tasks come from the scenario bank (`config/campaign/`): eight
behavior focuses, each with groups whose variants differ only in parameters. A
group never leaves its partition, and planning a quota the bank cannot meet
reports each focus's exact deficit. Graders run outside the agent's workspace
against the delivered source, and mutation tests hold each grader to refusing
unchanged code, manufactured passes, tampered tests and missing verification.

**Reviewers and teachers.** A reviewer slot fills a role only after it passes
that role's versioned controls (`config/campaign/reviewer-controls.yaml`):
verified successes it must pass and false successes it must fail. The episode
role reviews a whole session against its receipt; the action role judges one
response from the request its model saw and the host's record of its own
calls, never anything a later turn produced. A role with no qualified slot
stops the campaign. Teachers are then ranked per focus by the lower bound of
their verified success rate on development tasks, written once and never after
a student result. Every provider call is recorded before it is sent, so a call
interrupted by a restart is recorded as unknown before it is retried.

## Heads: the selector and `P0`

A full campaign trains its heads before it collects student episodes, through
the selector (`src/bialy/campaign/selector.py`), the one way the factory
trains, gates and releases heads. It fits turn-load, unit-rank and code-rank on
the shared training split, each choosing its epoch on validation, and the
host's calibration sets their thresholds from validation. The result, `P0`,
binds the heads, backbone, option vocabulary, decision contract and every
threshold. It is whole or absent: one head short of its floor ends the stage
`selector_unqualified`, and no heads release can be cut.

Every floor is measured on development, which trained and selected nothing,
through the host's own engine build, never in Python. A head whose training
encoding differs from the engine's is therefore measured as it would be
served. The parity probe compares the trainer's forward with the engine on the
turn-load head, so a head short of its floor can be told apart as an encoding
mismatch or a weak head. The floors are in `config/campaign/selector.yaml`.
The code-rank floors are not targets measured from a campaign; they state only
the least that qualifies (enough pairs for a gain to mean something, and a
blended order better than text matching alone). Raise them when a campaign's
development numbers show what a good head reaches.

The run then waits in `awaiting_host_adoption`. Cut the heads release from
`run/selector` (`bialy release-heads --selector`), publish it, and have Painted
Wolf Code adopt `selector/p0.json` with `scripts/bialy/adopt_heads.py`. Then
build the adopted commit's runner image and resume:

```bash
bialy campaign resume --run /path/to/plan/run --host-commit FULL_COMMIT --host-image RUNNER_IMAGE
```

A commit whose pins, backbone, vocabulary or thresholds differ from `P0` is
refused, and the run keeps waiting with the differences listed. Under `P0`,
one training variant in ten is collected with the engine off as planned
fallback.

## Students

Three sizes train from the one student collection:

| Size | Student key | Base | Bundle | Template | Reasoning |
|---|---|---|---|---|---|
| Small | `e4b` | `google/gemma-4-E4B-it` | `gemma4-e4b-paintedwolf` | host's `gemma4-code-v1` | off |
| Medium | `12b` | `google/gemma-4-12B-it` | `gemma4-12b-paintedwolf` | host's `gemma4-code-v1` | off |
| Large | `glimmer-30b` | `meta-models/Muse-Glimmer-30B` | `glimmer-30b-paintedwolf` | Glimmer's native template | high |

`config/students.json` owns how a student is rendered, trained and sized. A
job plan binds all of it, and a result that differs is refused.

**Data.** Each row is measured with the student's tokenizer before any split
is written; a sequence over 65,536 tokens is refused whole, never truncated,
and so is a group that crosses a split.

**Rendering.** Each size trains, is evaluated and serves in one template,
pinned by SHA-256. Large runs with reasoning on because Glimmer's template has
no off switch: it always states a reasoning strength, `high` by default. The
bundle name leaves out `muse-glimmer`, which Painted Wolf Code's thinking rule
for the hosted model matches. Before an evaluation arm takes a request, the
host's `serving_check.py` proves its llama.cpp server renders the host's
fixtures into the prompts training rendered, because a server can quietly
serve something else: llama.cpp rewrites tool messages for a Gemma 4 template
lacking the current official marker.

**Recipe.** LoRA SFT, rank 16 on the language model's attention projections,
three epochs at a peak of 1e-4, eight rows an update. The rate is the one LoRA
is normally trained at; an order of magnitude lower, or single-row updates
with their noisy gradients, leaves the adapter undertrained. Accumulation gives
the batch a 65,536-token row cannot have in memory, warmup protects a
zero-initialized adapter, and decay and dropout are there because the data is
small. The trainer refuses to start unless the target pattern matches exactly
the module count declared for that size, so a layout change in a base
revision stops a job instead of training a different adapter.

**Export.** Each size is exported as a Q4_K_M GGUF for Vulkan, a 4-bit MLX
checkpoint and the LoRA adapter, bound by `export_receipt.json`. Each GGUF
must reproduce the merged checkpoint's greedy continuation of the served
fixtures, departing only at a step decided by a small margin. The MLX
checkpoint has no runtime on the export machine; its check is the load probe
on Apple silicon.

**Evaluation.** `config/campaign/evaluation-policy.yaml` is frozen into the
plan before any student result is read. Each size runs fresh base and trained
sessions on the locked development and held-out tasks at its own reasoning
setting, so the two arms differ in weights alone. Held-out results decide; one
size's failure never hides another's artifact.

## Human review

Human review is optional and fixed when a campaign starts
(`"human_review": true`). A person labels only the items whose label could
change an outcome: episodes the reviewers disagree on, then passed episodes by
training rows; and base and trained runs that differ on the same task. A
label never overrides a failed deterministic check, and a skipped item keeps
the automated verdict.

Each queue is a waited stage, and no wait falls while a training machine is
rented. The controller exits with status 3 at a review:

```bash
bialy campaign run --plan /path/to/plan            # exits 3 at a review
bialy review --run /path/to/plan/run               # label, skip, finish
bialy campaign resume --run /path/to/plan/run
```

Review state is plain files under `<campaign>/review/`, so a review can happen
from any shell, even while collection runs. A finished queue is final.

## Campaign rehearsal

Before money is spent on a campaign, the `dry-run` profile runs once per size,
with explicit authorization because it rents a GPU. It qualifies collection,
assembly, training with a pause and resume, all three exports, serving and
teardown. A size's rehearsal is the evidence that it fits at the declared
context on the rented machine; if it runs out of memory, treat that as a
finding to resolve before the campaign, not a run to retry.

Pin one host `main` commit and check that the checkout, the runner image label
and the plan all name it; the campaign refuses any other. Write one
configuration per size (`students: [e4b]`, then `[12b]`, then
`[glimmer-30b]`), plan and run it. A run passes when it ends
`mechanical_pipeline_complete` with a cleanup receipt and an export receipt
binding the GGUF, MLX directory and adapter.

**Recovery.** `bialy campaign resume --run DIR` reconciles a running stage
against its receipt, the provider and the replicated checkpoints; it never
sends a second provider request or rents a second machine. Running out of
memory ends that size's training as `student_out_of_memory` and is never
retried: change the hardware or recipe and plan a new directory. Cleanup that
the provider has not confirmed fails with `training_resources_unreleased`
until every lease is released.

## After a full campaign

The selector segment writes one held-out comparison (`selector/holdout.json`):
`P0` beside the engine-off fallback on the same rows. It is read once and
decides nothing.

Each size is then decided on its own, and a size that fails gets no pin while
the others still ship:

```bash
bialy campaign decide --run /path/to/plan/run --probes load-probes.json --by NAME
```

A size is published only when its `export_receipt.json` still binds every
exported file, its MLX and Vulkan bundles each have a `pw-load-probe/1` receipt
from the host's `scripts/generation/load_probe.py` on a device, and its
outcome under the frozen evaluation policy is a pass. A probe receipt counts by
what it binds (the export, the bundle, the reference, the host commit, the
device), not by its `passed` flag. The host's
`scripts/generation/native_tiers.json` states which sizes each backend loads;
`bialy campaign plan` reports a size the planned checkout cannot load as
`unpublishable`. `decision.json` records each decision, the conditions it
missed and who decided; a second decision must be the same one.

Sign each published size's bundles with `model-bundle prepare` and
`model-bundle sign`; the signing key stays with the operator and never goes on
a campaign host. Upload with the host's `scripts/generation/publish_bundle.py`
to Painted Wolf's download host, download each manifest again and verify it.
Its `--print-pin` output is the entry Painted Wolf Code adds to
`release-pins.json`. Then record the publications:

```bash
bialy campaign record --run /path/to/plan/run --campaign NAME --publications published.json
```

`releases/students-NAME.json` lists each published size's bundle revisions and
manifest digests, and each unpublished size with the conditions it missed.

## Models and labels

GLM-5.3-Flash drives and writes alone: in the pass-3 pilot, a driver that
reasoned for about twelve times as many tokens a call cost five to eight times
as much per task. DeepSeek-V4.1-Flash judges with reasoning off, which matched
its own low-effort scores on 99% of cards at about a fifth of the output. Judges agree poorly
on whether a card is likely or certain, because tools often do the same job,
so a sample is judged twice and agreement is reported, not assumed.

- **Full context.** Heads train at the checkpoint's full context; pass 1's
  first heads trained at 512 tokens, where tool options left about 1% of the
  request; the parity probe refuses a head whose encoding differs.
- **Unweighted tools.** Rare-tool weighting lowered calibrated preload F0.5.
  Compare candidates by calibrated result and per-tool AUC, never raw
  precision at a default threshold.
- **Code-rank** trains only on requests that describe a unit without naming it,
  since text matching already finds named ones. Candidate dumps exist only for
  train and validation repositories, so a held-out repository has nothing on
  disk a trainer could read.
- **Skills** need their own coverage: `skillreq` writes clear, near-miss,
  two-skill and no-skill requests for every skill.
- **Retention rows** are observational: later use is positive evidence, and
  missing use is not a negative label. The factory trains no retention head.

## Rented training machines

A student job rents its machine from Vast.ai or Scaleway. Two things can go
wrong: an instance nobody is watching bills until someone notices, and a lost
machine takes the run with it. The defaults follow from those.

**On demand only.** A run does not move to another machine (only LoRA
checkpoints are replicated), so one preemption late in a Large run costs more
than an interruptible discount saves. An interruptible instance is refused and
destroyed. An offer must download fast enough to pull the image and a base
checkpoint of tens of gigabytes, and a machine that never became reachable is
passed over for a week.

**One requirement per size.** `config/student-requirements.json` states the
GPU memory, system memory and disk each size needs; a job checks the machine
configuration before it rents and measures the machine before work starts.
Disk is what one job leaves behind (base and fp32 merged checkpoints, GGUFs,
MLX, environments). System memory covers the fp32 merge.

**GPU memory is measured, not estimated.** A size's GPU requirement is its
trainer's measured peak for one update on a full-length row (65,536 tokens,
bfloat16, gradient checkpointing) with 15% headroom. An estimate built from
weights, activations and masks came out 14 to 27% low against every measured
peak, so only a rented rehearsal sets or raises a figure. Measured on an H200
(allocated / reserved):

| Size | Peak GPU memory | Trains on |
|---|---|---|
| Small | 64.3 / 70.4 GB | an 80 GB card |
| Medium | 97.7 / 108.5 GB | an H200 (140 GiB) |

Large's requirement comes from its own rehearsal on the declared machine.

**Ledger and deadlines.** Every rental is a lease written with its ownership
token before the provider is asked for anything, so the ledger alone finds
whatever exists; one lease is at most one instance. The controller renews a
5-minute lease, and the reaper on the controller host destroys an instance
whose lease lapsed, so resume a stopped controller within 5 minutes. If the
controller host itself is gone, each instance's dead-man switch
(`train-host/student/deadman.sh`) ends it at a deadline no heartbeat can push
past `lifetime_hours`. Vast.ai instances destroy themselves with an
instance-scoped key. Scaleway has no such key, so its instance only powers
off: treat its server, volumes and address as billed until the reaper deletes
them. The account key never leaves the controller host.

## Shutting down a GPU host

Power-off erases `/scratch`, where a pass writes everything, so archive and
verify each host's data first: replica-only hosts after the last judge,
training hosts last. Scaleway bills an instance until it is powered off, and
its volumes and IPs until deleted.
