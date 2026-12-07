# Releases and the versions they tie together

Four things are versioned separately and pinned to each other: this
repository, the dataset and heads releases on the Hugging Face Hub, the signed
student bundles on Painted Wolf's download host, and Painted Wolf Code. Every
link is a pin a machine can check, written where the dependent thing lives.

| From | To | Where the pin lives |
|---|---|---|
| Painted Wolf Code | the heads it ships, and the dataset and factory behind them | `lycaon/config/packs/painted-wolf/platform/host/decision-release.json`: each head's sha256, and `source` naming the Hub revisions and this repository's tag and commit |
| A Bialy release | the code that built it | git tag `<kind>-<version>` here, on the commit that records the release's anchor; `PROVENANCE.json` and the card name the commit (`factory.git_commit`) |
| A Bialy release | its exact bytes | `releases/<kind>-<version>.json`, the anchor: the sha256 of the release's `SHA256SUMS` |
| A Bialy release | Painted Wolf Code | `engine_commit` (heads) and the recipe's `lycaon_commit` (dataset): the Painted Wolf Code commit the sessions ran on and the heads trained with |
| A Hub release | its version | a Hub tag named after the version, pushed by `bialy publish` |
| Painted Wolf Code | the student bundles it offers | `lycaon/internal/llm/providers/nativegen/release-pins.json`: per size and device, the revision and manifest sha256 |
| A campaign | the bundles it published | `releases/students-<campaign>.json` |
| A student bundle | its bytes | its signed `manifest.json` |

So a Painted Wolf Code build names the Hub revisions, Bialy tag and student
bundles it uses, and a Bialy tag's provenance names the Painted Wolf Code
commit it trained against.

## Making a release keeps the chain

1. `bialy run` (or the stage commands) builds the release; its provenance and
   card record this repository's commit.
2. `bialy run --push`, or `bialy publish`, commits the anchor on
   `release/<version>`, tags that commit `<kind>-<version>`, pushes the branch
   and the tags with a pull request, and uploads to the Hub, which tags the
   upload with the version. A tag that already names other code is refused:
   a released version is never re-made.
3. A heads release is one qualified selector policy: its `policy.json` binds the
   three heads' sha256s, the backbone, the turn-load option vocabulary and the
   thresholds. Painted Wolf Code adopts it whole with
   `scripts/bialy/adopt_heads.py`, which writes the pins, vocabulary and
   `source` into `decision-release.json` and the thresholds into
   `decisions.yaml`. Nothing is retuned.
4. Students are collected on the adopted commit, and each size is decided on
   its own (`docs/running.md`, "After a full campaign"). A published size is
   uploaded immutably with Painted Wolf Code's
   `scripts/generation/publish_bundle.py`, whose `--print-pin` output becomes
   its `release-pins.json` entry.
5. Add the release, and the Painted Wolf Code versions that ship it, to the
   ledger below.

## Reproducing a release

Check out the tag the release names, and Painted Wolf Code at its
`engine_commit` (heads) or recipe `lycaon_commit` (dataset). Fetch the dataset
at the revision `source.dataset` pins, or rebuild it from the tag; sessions are
sampled, so a rebuild reproduces the process rather than the bytes
([verify.md](verify.md)).

## Ledger

### Heads

| Version | Tag (commit) | Hub tag (revision) | Dataset | Trained with Painted Wolf Code | Shipped in Painted Wolf Code |
|---|---|---|---|---|---|
| open1-b5-b7g-e4 | `heads-open1-b5-b7g-e4` (de4b524) | `open1-b5-b7g-e4` (49119f9e) | open1-b7g-e4 | 68e19e34 | 1.0.0-rc.1, 1.0.0-rc.2, 1.0.0-rc.3, 1.0.0 |
| open1-b5-e4-bialy | `heads-open1-b5-e4-bialy` (71b7752) | `open1-b5-e4-bialy` (39012d07) | open1-b5-e4-bialy | not recorded | none |
| open1-b5-e4 | `heads-open1-b5-e4` (71b7752) | not on the `bialy` Hub repository; published before the rename | open1-b5-e4 | not recorded | none |

### Datasets

| Version | Tag (commit) | Hub tag (revision) | Derived from |
|---|---|---|---|
| open1-b7g-e4 | `dataset-open1-b7g-e4` (de4b524) | `open1-b7g-e4` (48f76bcf) | open1-b5-e4, guide labels relabelled from tool calls |
| open1-b5-e4-bialy | `dataset-open1-b5-e4-bialy` (71b7752) | `open1-b5-e4-bialy` (24918f78) | open1-b5-e4, renamed |
| open1-b5-e4 | `dataset-open1-b5-e4` (71b7752) | not on the `bialy-dataset` Hub repository; published before the rename | |

The open1 releases predate release tags. Their tags point at the first commit
on `main` that records their anchors, which is not necessarily the commit that
built them, and their provenance names no factory commit. Every later release
names the commit that built it.

### Students

List each campaign's `releases/students-<campaign>.json` here.

| Campaign | Record | Sizes published | Trained with Painted Wolf Code | Shipped in Painted Wolf Code |
|---|---|---|---|---|
