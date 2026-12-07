# Bialy

The factory behind the two kinds of local model in Painted Wolf Code: Bialy,
the tuned decision engine, and the local models people can run instead of a
hosted provider. For Bialy it makes the open dataset and one selector policy:
three heads and their thresholds, qualified and released together. For the
local models it runs one student collection, then trains, exports and
evaluates up to three sizes from it.

No proprietary model touches a label and no private session contributes a
row. Factory-authored material is Apache-2.0; repository excerpts keep their
upstream licenses.

Training, calibration and replay live beside the engine in the Painted Wolf
Code repository (`scripts/bialy/`), because a head must be encoded exactly as
the engine encodes it. This repository hands them rows in their format,
`pw-decide-row/2`. A published release keeps the row version, head format and
anchor it was written with, so archived data and checksum-pinned weights stay
readable.

## Built on Laya

Bialy builds on [Laya](https://github.com/NandhaKishorM/laya), Convai
Innovations' open decision model, using its multilingual checkpoint and
training implementation. We credit the Laya authors for that foundation. Our
tuned heads run over the frozen upstream backbone; releases preserve its model
identity, license and attribution alongside credit for mmBERT-base. The native
runtime in Painted Wolf Code derives from
[laya-candle](https://github.com/Trystan-SA/laya-candle).

## How a dataset is made

**Everything is pinned.** Open-weights models are pinned by revision and
enter only after a person records that their outputs may train an Apache-2.0
model. Repositories are pinned by commit and permissively licensed;
greenfield stacks start a session in an empty directory to build something
new. Each sits in a `train` or `holdout` workspace.

**Requests read like people.** Generator models write requests per archetype
(`config/archetypes.yaml`), in several languages, from facts about the
repository or a drawn project idea. Scenarios add requests written and
reviewed ahead of time, several phrasings per situation. Near-duplicates and a
scenario's variants share a prompt group.

**Sessions run in a sandbox.** Runner containers drive each task through a
real Painted Wolf Code sidecar. A runner reaches the model servers and the
public web and nothing else, and holds no credential. Each exports its
sessions' decision rows, plus context retention and request-cost rows.

**Splits cannot leak.** Before anything is driven, every task is joined to its
prompt group, scenario and repository, and each connected component is
allocated to train, validation, development or system test (`ancestry.json`).
A row lands where its task was allocated, so validation and test measure
requests, codebases and toolchains the heads never saw.

**Labels are judged, then checked.** An open-weights judge scores every skill
and tool card against each turn, 0 to 4, with greedy decoding and a seeded
candidate order. A judge labels only after it scores versioned controls
correctly, and a second judge scores a sample to report agreement.

**Two passes.** The first runs with the decision engine off, so tool labels
are independent of any head. The second runs with the first pass's heads
loaded, so its tool requests are exactly what a live head missed, which is
what the rank head ranks in production.

**One policy, whole or absent.** The selector fits the turn-load, unit-rank
and code-rank heads, calibrates their thresholds on validation and measures
them on development through the host's own engine against the floors in
`config/campaign/selector.yaml`. One head short of its floor ends the run
with nothing to release.

## Local models

The factory trains three sizes, each a LoRA SFT student trained from the same
collection. Painted Wolf Code offers each size that passes its own go/no-go:

| Size | Base model | Bundle |
|---|---|---|
| Small | Gemma 4 E4B | `gemma4-e4b-paintedwolf` |
| Medium | Gemma 4 12B | `gemma4-12b-paintedwolf` |
| Large | Meta Muse Glimmer 30B, reasoning on | `glimmer-30b-paintedwolf` |

A full campaign (`bialy campaign`) first releases the selector policy, waits
for Painted Wolf Code to adopt it, then collects student episodes once on the
adopted commit. Each graded, reviewed episode becomes `pw-training-row/1` rows,
admitted turn by turn with a reason for every exclusion. Every size trains
from those rows, is exported for MLX on Apple silicon and llama.cpp on Vulkan,
and is evaluated against its stock base. A size whose exports, load probes and
evaluation pass is signed and published to Painted Wolf's download host, and
Painted Wolf Code pins it. A size that fails gets no pin, and the others still
ship. [docs/running.md](docs/running.md) explains the recipe, the machines
and the go/no-go.

## Running it

`bialy run` drives a whole pass on one machine and can be left alone: it
builds what it runs on, resumes where it stopped, uploads nothing unless
asked, and ends with a report. It needs Docker, `uv`, a provider key for the
hosted models in `config/models.yaml`, and a Painted Wolf Code checkout at the
commit to build. Settings live in `config/factory.yaml`'s `run` section;
`bialy run --help` lists the flags and stages.

```bash
bialy run --run pass3 --dry-run     # the stages this invocation would run
bialy run --run pass3               # build, drive, judge, release, qualified heads, report
bialy run-status --run pass3
bialy run --run pass3 --from judge  # rerun from a stage after a fix
bialy run --run pass3 --push        # the same pass, publishing at the end
```

A failed stage stops the run with its error in `REPORT.md`, and the next
invocation starts from it. The fleet stages set firewall rules, so `bialy run`
runs as root from the `warm` stage on. `deploy/bialy-run.service` keeps a pass
running through logouts and reboots. Campaigns, rehearsals and rented training
machines are in [docs/running.md](docs/running.md).

## Reproducing and checking a release

A release names the tag of this repository that made it, and its
`PROVENANCE.json` records the recipe: every model revision and serving
argument, repository commit and license, the Painted Wolf Code commit and
binary digests, the configuration, the seeds and the judge's corpus. Sessions
are sampled, so a rebuild reproduces the process, not the bytes.

`bialy verify` checks a release's files against its anchor, `bialy audit
dataset` recounts every statistic and proves the splits do not leak, and
`bialy audit heads` replays the heads on a CPU against their model card. See
[docs/verify.md](docs/verify.md). The `open1-b5-e4` releases keep their own
per-head formats; their cards describe the checks that apply.

## Publishing

Dataset and heads releases go to the Hugging Face Hub, named in
`config/hub.yaml` (`paintedwolfcode/bialy-dataset` and `paintedwolfcode/bialy`).
Student bundles go to Painted Wolf's download host. This repository holds the
factory code, documentation and checksum anchors in `releases/`; bundles stay
in ignored `dist/`.

```bash
bialy publish dataset --release dist/v1 --version v1          # lists what it would send
bialy publish dataset --release dist/v1 --version v1 --push   # uploads, tags v1
bialy publish heads --release dist/heads-v1 --version v1 --push
```

Publishing needs `uv sync --extra hub` and `HF_TOKEN`. It checks the release
against its `SHA256SUMS`, creates a missing repository as private, uploads one
commit and tags it; making it public is a separate choice. The **Verify
release** workflow fetches a tagged release from the Hub and checks it as a
consumer would. [docs/releases.md](docs/releases.md) explains how releases,
tags, Hub revisions, student bundles and Painted Wolf Code versions pin each
other.

## Development

```bash
uv sync --group dev
uv run ruff check src tests
uv run pytest -q tests
uv run bialy check
shellcheck runner/*.sh && shellcheck -x train-host/student/*.sh
```

`bialy check --host-checkout DIR` also holds the recorded host contract
(`config/host-contract.json`) to a Painted Wolf Code checkout. CI runs the
same on every push and pull request. It never generates, judges or trains;
those run on a GPU host by hand.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and the
[code of conduct](CODE_OF_CONDUCT.md). If you use the dataset or heads, cite
them with [CITATION.cff](CITATION.cff).

## License

Factory code and authored release material are Apache-2.0. Code excerpts and
test fixtures in candidate inputs or conversation exports retain their seed
repositories' licenses and notices, included in the dataset bundle.
