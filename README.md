# Bialy

The factory behind the two kinds of local model in Painted Wolf Code: Bialy,
the tuned decision engine, and the local models people can run instead of a
hosted provider. For Bialy it makes the open dataset and one selector policy:
three heads and their thresholds, qualified and released together. For the
local models it runs one student collection, then trains, exports and
evaluates up to three sizes from it (see [Local models](#local-models)).

For the dataset it writes realistic developer requests, both for work in
pinned public repositories and for new projects started from an empty
directory, drives
them through sandboxed Painted Wolf Code sidecars with open-weights models,
exports every turn decision as a training row, has an open-weights judge
score skill and tool cards, and splits the result into train, validation, and
held-out workspaces. Factory-authored material is Apache-2.0; repository
excerpts retain their upstream licenses. No proprietary model touches a label
and no private session contributes a row.

Training, calibration, and replay live beside the engine in the Painted Wolf
Code repository (`scripts/bialy/`), because a head must be encoded exactly
as the engine encodes it. This repository hands them rows in their format,
`pw-decide-row/2`. A published release keeps the row version, head format and
anchor it was written with, so archived data and checksum-pinned weights stay
readable.

## Built on Laya

Bialy builds on [Laya](https://github.com/NandhaKishorM/laya),
Convai Innovations' open decision model, using its multilingual checkpoint
and training implementation. We credit the Laya authors for that foundation.
Our tuned heads run over the frozen upstream backbone; releases preserve its
model identity, license, and attribution alongside credit for mmBERT-base.
The native runtime in Painted Wolf Code derives from
[laya-candle](https://github.com/Trystan-SA/laya-candle).

## How a dataset is made

1. **Pins and workspaces.** `config/models.yaml` names the open-weights
   models, each pinned by revision and recorded as reviewed for training use.
   Every task runs in a workspace, `train` or `holdout`: `config/repos.yaml`
   names the repositories, each pinned by commit and permissively licensed,
   and `config/stacks.yaml` names the greenfield stacks, toolchains whose
   sessions start in an empty directory to build something new.
2. **Serve.** `bialy serve start` runs one vLLM server per model on the
   GPU host, bound to a private Docker bridge. A model can have replicas on
   another host, reached through an SSH tunnel whose key can forward to that
   one server and nothing else.
3. **Tasks.** `bialy tasks` has the generator models write requests for
   each archetype (`config/archetypes.yaml`), in several languages, some
   starting a workflow that plans worker legs. For a repository they read
   facts about it, and requests naming files it lacks are dropped unless the
   archetype asks for new files in directories it has; for a stack they get
   the toolchain and a drawn project idea and scale, and write requests that
   start a project. Scenarios (`config/scenarios.yaml`) add requests written
   and reviewed ahead of the pass, several typed variants per situation, used
   as written. Near-duplicates share a prompt group, and so do a scenario's
   variants. Workflow tasks carry both `workflow` and
   `workflow_version`, taken from the exact manifest under `runner/workflows/`
   that the runner image installs. This pins replay to the same workflow
   definition; rebasing tasks changes their driving models and preserves that
   identity. Rebuild task files from their raw batches when adopting a new
   workflow version.
4. **Runners.** `bialy fleet run` drives the tasks through runner
   containers: the task's workspace (a fresh checkout at the pinned commit
   with its dependencies installed, or an empty directory with git
   initialised), one sidecar with approval prompts off, and
   `lycaon-debug decide generate` driving each task in its own session. A
   runner can reach the model servers and the public web on ports 80 and 443,
   nothing else: private ranges and the cloud metadata service are dropped,
   and it holds no credential. Each runner exports its sessions' rows with
   `lycaon-debug decide export`, and beside them the context retention rows
   (`pw-retention-row/1`: the earlier tool results each request still carried,
   labelled by which of them the session went on to need) and the request rows
   (`pw-request-row/1`: what each request cost in calls and provider-reported
   tokens), and keeps its store for later re-export. The host reconstructs both
   at export and records no retention decision while a session runs, so a
   comparison of retention between two passes is refused, not reported
   (`docs/running.md`, "Retention pilot").
5. **Judge.** `bialy judge` scores every skill card against each turn and
   every offered tool card against each `request_tools` need, 0..4, with a
   configured reviewer model, greedy
   decoding constrained to the reply schema, and a seeded candidate order per
   row. A sample uses a second reviewer slot to report agreement.
6. **Code-rank pairs.** `bialy coderank` harvests code units from each
   repository with the engine's own parsers, pairs each with requests (the
   unit's leading comment, and requests the generator models write), and
   builds the candidate sets the code-rank trainer reads.
7. **Split and release.** Before anything is driven, the run joins every task
   to its prompt group, its scenario and the repository it works in, and every
   skill-request family to its repository, and allocates each connected
   component to train, validation, development or system_test
   (`ancestry.json`); a held-out workspace is system_test. `bialy split` places
   every row by its task's partition; `bialy release` writes the splits, the
   ancestry, the code-rank pairs, the retention rows split the same way, a
   dataset card, provenance, and checksums. Nothing uploads.

A release lists every task its sessions were driven with (`tasks.jsonl`,
with each task's outcome), so a pass stopped early, restarted, or salvaged
still names exactly what a rebuild drives; the reason for stopping goes in
its provenance (`--stopping`).

A dataset is built in up to two passes, and its rows record which. The first
runs with the decision engine off, so every turn's tool labels are independent
of any head and every loadable tool a turn uses arrives through a
`request_tools` need. The second runs with the first pass's heads loaded
(`--pilot`): its needs are the tools a live head missed, which is exactly what
the rank head ranks in production.

## Local models

The factory trains three local model sizes, each a LoRA SFT student trained
from the same collection. Painted Wolf Code offers each size that passes its
own go/no-go:

| Size | Base model | Bundle |
|---|---|---|
| Small | Gemma 4 E4B | `gemma4-e4b-paintedwolf` |
| Medium | Gemma 4 12B | `gemma4-12b-paintedwolf` |
| Large | Meta Muse Glimmer 30B, reasoning on | `glimmer-30b-paintedwolf` |

A full campaign (`bialy campaign`) first qualifies and releases the selector
policy, waits for Painted Wolf Code to adopt it, and then collects student
episodes once on the adopted commit. Every size trains from those rows, is
exported for MLX on Apple silicon and for llama.cpp on Vulkan, and is evaluated
against its stock base. The operator decides each size on its own: a size
whose exports, load probes and evaluation all pass is signed and published to
Painted Wolf's download host, and Painted Wolf Code pins it. A size that fails
gets no pin, and the others still ship. Student bundles never go to the
Hugging Face Hub. [docs/running.md](docs/running.md) explains the recipe, the
machines and the go/no-go.

### Custom-model training rows

Custom-model training data comes from campaign episodes (`bialy campaign`): each graded, reviewed episode is exported by the pinned
host as a bundle, the host's `scripts/bialy/custom_model/collect.py` turns its
captures into candidates, and `src/bialy/training_rows.py` admits each candidate
as a `pw-training-row/1`. Admission records every turn: eligible as an ordinary
step, a diagnostic failure the task declared and its witness check confirmed, a
recovery after an earlier failure, or a grounded closeout; otherwise excluded
with its reason (unknown effects, an authorization refusal, an unoffered or
unrecorded call, a replay after unknown effects, an unwitnessed failure, an
uncommitted or uncited reply, a closeout the host wrote, stale verification, or
the host's own capture exclusion). A row never carries state from after its turn,
and its semantic outcome is the host's. A reviewer slot that passed the
row-judging controls then judges every eligible row from the request its model
saw, the response, and the host's record of that response's own calls; only rows
it passes reach a dataset, each carrying that reviewer's qualification.

A head run's `run.custom_model` turns on capture in its runners and qualifies
the capture path in preflight. Declare a unique `epoch` and the full
`host_commit` matching the clean checkout. The pinned runner image states its
training contract (`lycaon-debug eval training-contract`), whose digest binds
the run; bialy never reads host storage. Changed inputs require a new run name.
The decision heads come from the selector; student training runs the host
repository's implementations.

A consumer-GPU server launched outside the factory is a model with
`serve.external` in `models.yaml`: `model` (the alias the server advertises on
`/models`), `artifact` (the GGUF file name) and `artifact_sha256`. Its `port` is
the bridge port the runners call. The tunnel to it (`ssh`, `key`, `remote` as
loopback host:port) belongs in the uncommitted `replicas.local.yaml` under
`external`, keyed by model id. The factory manages only that SSH tunnel and checks
the alias from `/models`; it never starts or stops the server. Before collection,
verify the loaded artifact and server binary hashes on the serving host. The
large vLLM configuration is not a consumer-GPU preset.

## Running it

### One command

`bialy run` drives a whole pass on one machine and can be left alone: it
builds what it runs on, resumes where it stopped, uploads nothing unless asked,
and ends with a report. It needs Docker, a provider key for the hosted models
in `config/models.yaml`, `uv`, and a Painted Wolf Code checkout at the commit
to build; Go and Rust toolchains are used when present and otherwise run in
pinned images. Settings live in `factory.yaml`'s `run` section; the flags
override them for one run.

```bash
export FIREWORKS_API_KEY=…
bialy run --run pass3 --dry-run            # the stages this invocation would run
bialy run --run pass3                      # build → tasks → drive → judge → pilot policy → drive again → release → qualified heads → report
bialy run --run pass3 --until tasks --task-cap 2 --workspace cobra --workspace react-vite   # a small check of the generation stages
bialy run --run pass3 --task-cap 1 --workspace cobra --runners 1 --epochs 1                 # the whole chain, small
bialy run-status --run pass3
bialy run --run pass3 --from judge         # rerun from a stage after a fix, discarding later results
bialy run --run pass3 --redo image --rebuild-image   # rerun one stage, keeping the rest
bialy run --run pass3 --push               # the same pass, publishing at the end
```

Stages, in order: `check`, `repos`, `build`, `image`, `corpus`, `tasks`,
`ancestry`, `skillreq`, `warm`, `preflight`, `plan`, `drive`, `collect`,
`judge`, `judge_skillreq`, `coderank`, `engine`, `split_pilot`, `train_pilot`,
`pilot`, `preflight_on`, `plan_on`, `drive_on`, `collect_on`, `judge_on`,
`split`, `release`, `train`, `evaluate`, `release_heads`, `report`. Each writes
under `<root>/runs/<name>/` and its status to `run.json` there; a failed stage
stops the run with its error in
`REPORT.md`, and the next invocation starts from it.

- `build` cross-compiles `lycaon`, `lycaon-debug`, and `decide-rerank` for the
  runners, builds `pw-document-core` from the same checkout, and assembles the engine payload (schemas, the pinned git, the
  headless browser, Opengrep) from the checkout; `engine` builds the decision
  engine for this host with the checkout's own `scripts/build-decide.sh` (MLX
  on Apple silicon, Vulkan on Linux) and a CPU engine for the runners. The
  host contract `check` holds to the checkout also records every flag the
  factory passes the checkout's `scripts/bialy/` trainers, calibration, replay
  and probes, read from their argument parsers. The checkout pins Opengrep releases per
  platform, including linux/amd64, and stages the pinned one at
  `bundled/opengrep-<version>/`, where the sidecar finds it under
  `LYCAON_ENGINE_ROOT`. `run.scanner: candidate` with `run.scanner_candidate`
  pointing at a linux/amd64 artifact directory from the downstream Opengrep
  repository's `engine/build.py` carries a development build instead, and
  `run.scanner: none` runs without a scanner, which the sidecar then reports
  unavailable.
- `check` also holds `config/host-contract.json`, the record of every
  environment variable, subcommand, flag, row schema and workflow version the
  runner asks of the host, to the checkout: a name that checkout does not
  declare stops the run there. `ancestry` allocates every task and skill-request
  family to its partition before anything is driven. `preflight` and
  `preflight_on` qualify each pass's runner image with a mock turn, and for a
  custom-model collection a capture fixture, before its paid driving starts.
- Heads come from the selector (`src/bialy/campaign/selector.py`), the same
  code a campaign's selector segment runs. The first pass drives with the
  engine off. `train_pilot` fits a pilot policy on its rows: the three heads,
  thresholds the host's calibration sets on validation rows, and the option
  vocabulary the turn-load head was trained with. `pilot` mounts that policy
  with a linux engine and the checkpoint, and the `_on` stages drive the same
  tasks with it deciding. Turn `run.engine_on` off (or pass `--no-engine-on`)
  for a single pass.
- `skillreq` writes requests for every skill and `coderank` harvests units and
  writes request pairs, both through the writer model, so the unit-rank and
  code-rank recipes have their data. Code-rank candidate dumps are written only
  for the repositories the run's ancestry puts in train and validation.
- `train` fits the final policy over the rows of both passes under
  `run.train.max_hours` on this machine's accelerator (ROCm, CUDA, Apple
  silicon, or CPU, with the torch index chosen from what it finds).
  `run.train.recipes` names the policy's three recipes together, or none of
  them for a run that only collects rows.
- `evaluate` qualifies the policy on the development split, which trained and
  selected nothing: the host's parity probe, replay and rerank measure against
  the bars in `config/campaign/selector.yaml`. A policy short of one fails the
  stage. A qualified policy is then compared once on the held-out split, and
  `release_heads` packages it; it refuses a policy without that record, so a
  small check run (`--task-cap`) ends at `evaluate`.
- With `--push`, `report` commits the release anchors on `release/<version>`,
  tags that commit `dataset-<version>` and `heads-<version>`, pushes the branch
  and tags, opens a pull request with `gh`, and uploads both releases to the
  Hub. Without it, the report lists the commands. `docs/releases.md` explains
  how a release, its tag, its Hub revisions, and the Painted Wolf Code versions
  that ship it pin each other, and lists every release.
- `run.spend_ceiling_usd` stops the run between stages once priced hosted
  models (`hosted.price_per_million`) have used it. Calls the runners' own
  sidecars make while driving are not metered here; the provider's dashboard is
  the record for that part.

The fleet stages mount cache overlays and set bridge firewall rules, so
`bialy run` runs as root from the `warm` stage on; `check` says so when it is
not. To leave a pass running through logouts, sleep, and reboots, install
`deploy/bialy-run.service` (instructions in the file).

### By hand

On the GPU host (Ubuntu with NVIDIA drivers, Docker, and the CUDA toolkit
that vLLM's kernels compile against):

The runner binary directory must also contain `pw-document-core`. Build it from
the same Painted Wolf Code commit for Linux/amd64 using `./task build:document-core`
on that platform, then copy the printed artifact into the binary directory.
Preflight runs its confined edit, restore, and undo diagnostic before paid driving.

```bash
# The engine the runners carry: Painted Wolf Code built from a clean commit.
# BUILD.json names the commit; every stage records it with the binaries' digests.
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -o bin/lycaon ./cmd/lycaon
GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -trimpath -o bin/lycaon-debug ./cmd/lycaon-debug
# engine/: schemas/ (the repository's), gitengine/ (./task gitengine:fetch),
#   browser/ (lycaon browser ensure), and opengrep/ (a Linux Opengrep build)

bialy repos fetch
bialy serve start
bialy fleet image --lycaon-bin bin --engine engine
bialy fleet warm      # package caches, once, before any session; runners read them through an overlay
bialy tasks --out tasks
bialy fleet plan --run pass1 --tasks tasks
bialy fleet run --run pass1
bialy collect --run pass1 --pass engine-off --tasks tasks
bialy judge --corpus corpus.json --rows runs/pass1/rows.jsonl --out pass1.judged.jsonl
bialy split --ancestry ancestry.json --out split/ pass1.judged.jsonl   # ancestry.json: a run's ancestry stage writes it
bialy coderank harvest --decide-rerank bin/decide-rerank --out coderank/units
bialy coderank pairs --units coderank/units --out coderank/pairs
bialy coderank dumps --decide-rerank bin/decide-rerank --units coderank/units --pairs coderank/pairs --ancestry runs/pass1/ancestry.json --out coderank/dumps
bialy release --split split/ --version v1 --code-ref v1 --out dist/v1 --schema <lycaon>/scripts/bialy/row.schema.json \
  --ancestry ancestry.json --corpus corpus.json --agreement pass1.judged.jsonl.agreement.jsonl --driven runs/pass1/tasks-driven.jsonl \
  --coderank coderank/pairs --stage tasks/provenance.json --stage runs/pass1/provenance.json \
  --stage pass1.judged.jsonl.provenance.json --stage coderank/pairs/provenance.json --stage coderank/dumps/provenance.json
```

`corpus.json` comes from the same build (`lycaon-debug decide corpus`), so
option texts match the sidecars that produced the rows.

The engine-on pass runs a selector policy in every runner. A runner's
CPUs answer a turn in seconds where Apple silicon or a GPU answers in a
quarter of one, and past its deadline the engine abstains, so that pass's
image raises the turn decisions' deadlines (the deadline decides whether an
answer arrives, never what it is):

```bash
bialy fleet image --lycaon-bin bin --engine engine --tag bialy-runner-pilot --decide-deadline-ms 60000 \
  --config-dir <lycaon>/lycaon/config
# pilot/ is a selector's runner mount (runs/<name>/pilot-policy/pilot): bialy built for linux, model/,
# heads/, and overlay/config with the policy's thresholds and option vocabulary
bialy fleet plan --run pass2 --tasks tasks-pass2 --pilot pilot
bialy fleet run --run pass2 --pilot pilot --image bialy-runner-pilot
```

A run is resumable: task generation caches every batch, a shard with rows is
never driven again, a restarted fleet adopts its containers that are still
running, and every container the fleet starts is written to the run's ledger
first. `bialy fleet reap --run <name>` removes that run's containers,
found by exact name in its ledger, and nothing else.

Deploy the factory to the GPU host with its commit beside it, so a copy without
`.git` still records which commit it is (`git rev-parse HEAD > SOURCE_COMMIT`
before copying); each stage's provenance also records a digest of the source
that checks the copy matches that commit.

## Reproducing a release

A release names the tag of this repository it was made with, and its
`PROVENANCE.json` carries the recipe read from every stage: each model's
pinned revision and serving arguments, each repository's pinned commit and
license, the Painted Wolf Code commit and binary digests the sessions ran on,
the vLLM version, the configuration each stage read, the seeds, and the
judge's corpus. Where and when a stage ran is not part of it. Sessions are
sampled, so a rebuild reproduces the process rather than the bytes. Released
rows and trainer snapshots preserve the training inputs and recipe; identical
head bytes also depend on the runtime and numerical behavior.

## Checking a release

For the standard release format, use `bialy verify` for integrity,
`bialy audit dataset` to
recount every statistic, prove the splits do not leak, and recompute the
judge agreement from the shipped second-judge sample, `--rejudge` to score a
sample again with a pinned judge on one GPU, and `bialy audit heads` to
replay the heads on a CPU and compare with their model card. See
[docs/verify.md](docs/verify.md).

The `open1-b5-e4` releases (and their renamed `open1-b5-e4-bialy` revision)
keep their own per-head configurations and evaluation formats; their cards describe the checks that apply, and the generic audit
commands do not establish their validity. Checksum verification establishes
artifact identity, not model quality.

## Development

```bash
uv sync --group dev
uv run ruff check src tests
uv run pytest -q tests
uv run bialy check
shellcheck runner/*.sh && shellcheck -x train-host/student/*.sh
```

`bialy check --host-checkout DIR` also holds the recorded host contract
(`config/host-contract.json`) to a Painted Wolf Code checkout.

CI runs the same on every push and pull request. It never generates, judges,
or trains: those need GPUs and hours, and run on a GPU host by hand.

## Publishing

Dataset and heads releases go to Hugging Face, named in `config/hub.yaml`: the
dataset to a dataset repository and the heads to a model repository. Student
bundles go to Painted Wolf's download host instead
([Local models](#local-models)). Each card identifies the evidence it includes
and its acceptance limitations. This repository holds the factory code,
documentation, and checksum anchors in `releases/`. Release bundles and
private preparation inputs stay in ignored `dist/`.

The `open1-b5-e4` releases predate the standard format and are published as
prepared, not rebuilt with the commands below. The heads repository is
`paintedwolfcode/bialy` and the dataset repository
`paintedwolfcode/bialy-dataset`.

Commit the reviewed checksum anchors before uploading either release. Publish
the dataset and heads as separate Hub repositories, verify their tagged
contents, then make them public. Preparation uploads nothing.

```bash
bialy release-heads --selector runs/pass1/selector --version v1 --dataset-version v1 --engine-commit <sha> --out dist/heads-v1
bialy publish dataset --release dist/v1 --version v1          # lists what it would send
bialy publish dataset --release dist/v1 --version v1 --push   # uploads, tags v1
bialy publish heads --release dist/heads-v1 --version v1 --push
```

Publishing needs `uv sync --extra hub` and a Hugging Face token in
`HF_TOKEN`. It checks the release is complete and matches its `SHA256SUMS`,
creates a missing repository as private, uploads the folder as one commit,
and tags it with the version; making a repository public is a separate
choice on the Hub. Repository names come from `config/hub.yaml`, overridden by
`BIALY_HF_DATASET_REPO`, `BIALY_HF_MODEL_REPO`, and `BIALY_CODE_REPO`.

On GitHub, the repository variables `HF_DATASET_REPO` and `HF_MODEL_REPO`
name the Hub repositories, and the `release-publication` environment holds
the `HF_TOKEN` secret. The **Verify release** workflow, run by hand, fetches a
tagged release from the Hub and checks it as a consumer would receive it
(`bialy fetch`, then `bialy verify`).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and the
[code of conduct](CODE_OF_CONDUCT.md). If you use the dataset or heads, cite
them with [CITATION.cff](CITATION.cff).

## License

Factory code and authored release material are Apache-2.0. Code excerpts and
test fixtures in candidate inputs or conversation exports retain their seed
repositories' licenses and notices, included in the dataset bundle.
