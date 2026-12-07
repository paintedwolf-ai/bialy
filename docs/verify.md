# Checking a release without a GPU fleet

A release says what it contains, how it was made, and how good the heads
trained on it are. None of that needs to be taken on trust: each claim can be
checked from the release itself, most of it on a laptop.

```bash
git clone https://github.com/paintedwolf-ai/bialy && cd bialy
uv sync --extra hub
uv run bialy fetch dataset --version v1 --out dataset-v1
```

## 1. The files are what the release says (seconds, offline)

```bash
uv run bialy verify dataset --release dataset-v1
```

Every file matches `SHA256SUMS`, and `SHA256SUMS` matches the release's
anchor, `releases/dataset-v1.json` in this repository. Anyone holding a copy
can rewrite and re-checksum a release, but not the anchor, so a changed mirror
fails here.

## 2. Every number is recounted from the rows (seconds, offline)

```bash
uv run bialy audit dataset --release dataset-v1
```

`audit` recomputes, from the rows alone:

- **Shape.** Every row matches the release's own `row.schema.json`.
- **Statistics.** Rows, hosts, languages, partial turns, prompt groups, and
  workspaces per split, compared with `PROVENANCE.json` and the card.
- **No leakage.** No prompt group (a request and its near-duplicates) appears
  in two splits, every held-out workspace (a repository, or a greenfield
  stack) appears only in the test split, and every row sits in the partition
  its task holds in the release's `ancestry.json`. The held-out workspaces come
  from the anchor. Releases cut before `ancestry.json` existed are checked
  without it.
- **Tasks.** Every row comes from a task `tasks.jsonl` lists, and the task
  outcomes match `PROVENANCE.json`; `tasks.jsonl` is what a rebuild drives.
- **Judge agreement.** The weighted kappa between the two judges, recomputed
  from the shipped second-judge sample.

It exits non-zero and names the first claim it cannot reproduce.

## 3. The judge's scores reproduce (one GPU, or a CPU with patience)

Serve one of the judges `PROVENANCE.json` pins, at its pinned revision, on
any OpenAI-compatible server (vLLM, SGLang, llama.cpp's server, and others),
then re-score a random sample of the rows that judge scored:

```bash
uv run bialy audit dataset --release dataset-v1 \
  --rejudge 50 --endpoint http://127.0.0.1:8000/v1 --model gemma-4-26b-a4b-it
```

The re-judge uses the release's card texts, the judge's exact prompt, the same
seeded candidate order and greedy decoding, and reports how often each score
is reproduced. Scores from a different server or quantization can differ
slightly; a large gap is worth a *Data problem* report.

## 4. The heads' results reproduce (CPU)

The heads release ships its selector policy (`policy.json`), the catalog with the
policy's thresholds (`corpus.json`), and in `eval/` the qualification record and
the replay reports behind its model card. Replay the heads over the dataset's
test split through the Painted Wolf Code engine and compare:

```bash
uv run bialy fetch heads --version v1 --out heads-v1
# In a Painted Wolf Code checkout at the heads' engine_commit (in their PROVENANCE.json),
# build the engine: scripts/build-decide.sh <dir>/bialy
uv run bialy audit heads --release heads-v1 --dataset dataset-v1 --lycaon <checkout> \
  --engine-bin <dir>/bialy --checkpoint <installed laya-multilingual checkpoint>
```

The audit replays with the release's three heads, head budget and thresholds,
so it measures what the release measured. Every headline metric must match the
shipped report within 0.01, which absorbs floating-point differences between
devices.

## 5. A student bundle is the one published (seconds, offline)

A local model bundle's signed `manifest.json` binds its files, sizes and
sha256s, and `releases/students-<campaign>.json` records each published
manifest's sha256. Compare a downloaded manifest with that record, then each
file with the manifest. Painted Wolf Code checks its compiled-in pin, then the
signature, before it loads any weights.

## What this cannot check

Sessions are sampled, so no one can regenerate the exact rows; a rebuild
reproduces the process that `PROVENANCE.json` records. Steps 1–5 establish
that the rows are consistent, the judge scores reproduce, the published
results follow from the released heads and rows, and a student bundle is the
one its campaign published.
