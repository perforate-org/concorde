# concorde-eval

Retrieval-quality and performance harness for full-text search built on `concorde-index`. It
answers two questions on a mixed suite of judged datasets: how good is the ranking (nDCG@10,
Recall@100, MRR@10) and what does it cost (build time, query latency p50/p95/p99, index bytes).

Gleaph and Oleaph are general-purpose databases with no assumed document distribution, so the
suite deliberately mixes short and long documents and queries, English and Japanese, and the
report keeps every dataset separate and adds each retriever's mean and **worst** nDCG@10 across
datasets. A change that helps long English articles and hurts short Japanese passages shows up
as such.

## Run

```sh
just fetch-datasets                 # once: downloads and subsets into target/eval-datasets
just eval                           # every scoring over every dataset, Markdown on stdout
just eval --scoring bm25,rank-bm25 --k1 0.9 --b 0.4 --passes 3
```

`just eval` also writes `target/eval-report.json`. The binary takes dataset directories
directly: `cargo run --release -p concorde-eval -- DIR...`.

### Datasets

`scripts/fetch_datasets.py` (Python standard library only) writes each dataset in the BEIR
layout (`corpus.jsonl`, `queries.jsonl`, `qrels/test.tsv`) plus a `meta.json` naming its source
and subsetting.

| name | language | documents | queries | source |
|---|---|---|---|---|
| scifact | en | abstracts | claims | BEIR |
| nfcorpus | en | abstracts | short topics | BEIR |
| fiqa | en | forum posts | questions | BEIR |
| arguana | en | arguments (long) | whole arguments (long) | BEIR |
| scidocs | en | abstracts | paper titles | BEIR |
| quora | en | questions (very short) | questions | BEIR, subset |
| miracl-ja | ja | Wikipedia passages (short) | questions | MIRACL dev, subset |
| mldr-ja | ja | Wikipedia articles (long) | questions | MLDR test, subset |
| mldr-en (opt-in) | en | Wikipedia articles (long) | questions | MLDR test, subset |

A subset keeps every document judged for the kept queries and a seeded uniform sample of the
rest (`--max-docs`, default 100,000; MLDR a fifth of that; `--max-queries`, default 1,000).
Judged documents are over-represented in a subset, so absolute scores read higher than
published ones: compare runs with each other, not with leaderboards. MIRACL-ja reads its whole
corpus (14 shards, about 1 GB) to find the judged passages; mldr-en downloads about 1 GB and is
opt-in (`just fetch-datasets --only mldr-en`).

## Extend

Three traits meet in `evaluate`:

- **`Retriever`**: the engine under test. It indexes the documents (named by ordinal) and
  answers a query with ordinals, best first, and reports a `Footprint`. `ConcordeIndex` is the
  reference engine: an in-memory index of `concorde-index` lists ranked by the block-max
  top-k driver. `RankIndex` ranks with `concorde-rank`'s BM25 instead: raw term frequencies, a
  `FieldNorm` byte per document and per-block impacts per term, normalized at query time. A
  store (Gleaph's text canister, Oleaph's KV) wraps itself in this trait to be measured end to
  end on the same datasets.
- **`Analyzer`**: text to units. `SimpleAnalyzer` (fullwidth fold, lowercase, words, CJK
  bigrams) is a dependency-free floor, not a production analyzer; a store plugs in its own.
  `MorphAnalyzer` is Gleaph's dictionary analysis (`morph-dict` over mecab-ipadic) with the
  emitted forms as a parameter: lemma, surface or both, optionally with the CJK bigrams as
  terms of their own.
- **`Scoring`**: the driver's additive integer model, split into a byte stored per posting at
  index time and a per-term weight plus byte→part table at query time. `TfSum` is the scoring
  Gleaph ships today (`1 + tf` per matched term); `Bm25` stores quantized BM25 tf components and
  scales them by IDF at query time.

`--analyzer` picks the analyzers (default `simple`); the `ipadic-*` ones need the compiled
dictionary (`just ipadic` fetches it into `target/ipadic`):

```sh
just ipadic
just eval --scoring bm25 --ipadic target/ipadic \
    --analyzer simple,ipadic-lemma,ipadic-surface,ipadic-lemma+surface,ipadic-lemma+bigram
```

By default the command line runs three scorings per dataset: `tf-sum` (Gleaph today), `bm25` (length
normalization baked into each posting's byte at index time) and `rank-bm25` (`concorde-rank`,
normalized at query time from per-document norms). The last two differ in where normalization
happens, so the report prices that choice in quality, latency and bytes.

The property test in `tests/harness.rs` checks that `ConcordeIndex` and `RankIndex` return
exactly the ranking their scoring defines (computed by brute force), so a quality difference between scorings is the
scoring's, not pruning's.
