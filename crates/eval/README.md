# concorde-eval

Retrieval-quality and performance harness for full-text search built on `concorde-index`. It
answers two questions on a mixed suite of judged datasets: how good is the ranking (nDCG@10,
Recall@100, MRR@10) and what does it cost (build time, query latency p50/p95/p99, index bytes).

Gleaph and Oleaph DB are general-purpose databases with no assumed document distribution, so the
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
| mldr-LANG (opt-in) | ar de en es fr hi it ko pt ru th zh | Wikipedia articles (long) | questions | MLDR test, subset |
| miracl-LANG (opt-in) | ar bn de en es fa fi fr hi id ko ru sw te th yo zh | Wikipedia passages (short) | questions | MIRACL dev, subset |
| webfaq-LANG (opt-in) | 49 languages (`WEBFAQ` in the script) | answers on web pages | FAQ questions | MTEB WebFAQRetrieval test, subset; needs pyarrow |

`scripts/fetch_extra.py` (needs pyarrow and huggingface_hub) adds sets for languages the table
above covers thinly, with the same subsetting: `scifact-he`, `nfcorpus-he`, `fiqa-he`,
`arguana-he` (BEIR translated to Hebrew, biunlp), `belebele-he`/`-vi`/`-zh` (questions over
FLORES passages), `mlqa-vi`/`-zh`, `viequad-vi`, `zaclegal-vi` (Vietnamese law), `mkqa-he`
(answers a few words long), and the Chinese C-MTEB sets `cmedqa-zh`, `mmarco-zh`, `t2-zh`.

A subset keeps every document judged for the kept queries and a seeded uniform sample of the
rest (`--max-docs`, default 100,000; MLDR a fifth of that; `--max-queries`, default 1,000).
Judged documents are over-represented in a subset, so absolute scores read higher than
published ones: compare runs with each other, not with leaderboards. MIRACL-ja reads its whole
corpus (14 shards, about 1 GB) to find the judged passages; mldr-en downloads about 1 GB and is
opt-in (`just fetch-datasets --only mldr-en`), like the other languages' sets
(`--only mldr-de,miracl-fi,...`; MIRACL reads each whole corpus, large for de, en, es, fr and ru).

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

`--analyzer` picks the analyzers (default `simple`). `WordAnalyzer` (`words`) is the
language-independent baseline for every script (UAX #29 words, numbers whole, CJK bigrams,
grapheme bigrams for Thai, Lao, Khmer and Myanmar) with modifiers for the knobs Lucene's language
analyzers turn: `+snowball` (stem only; `+dual` adds the surface as the same kind of term,
`+surface` as a term of its own), `+fold` (diacritics), `+stop` (the Snowball stop list, which
Gleaph's `WITHOUT STOP WORDS` drops) and `+hangul` (syllable bigrams). `+trunc4`, `+trunc5` and `+trunc6` cut every word to its first characters instead of
stemming it: not a production analyzer but a probe of what a stemmer could win in a language
that has none yet. Stemmers and stop words follow the dataset's language, taken from the
directory name's suffix (`mldr-de`), English otherwise, or `--language`:

```sh
just eval --scoring rank-bm25 --analyzer words,words+snowball,words+snowball+surface,words+hangul
```

The `ipadic-*` ones need the compiled
dictionary (`just ipadic` fetches it into `target/ipadic`):

```sh
just ipadic
just eval --scoring bm25 --ipadic target/ipadic \
    --analyzer simple,ipadic-lemma,ipadic-surface,ipadic-lemma+surface,ipadic-lemma+bigram
```

`+kodic` sends Hangul words through mecab-ko-dic under Gleaph's Korean profile (stems of
inflected words, particles and endings dropped); `+kodic+bigram` adds the syllable bigrams as
terms of their own. It needs the dictionary compiled with `mecab-dict-index` (mecab-ko-dic
2.1.1-20180720, Apache-2.0) in `--kodic DIR` or `MORPH_DICT_KODIC`:

```sh
just eval --scoring rank-bm25 --kodic path/to/mecab-ko-dic \
    --analyzer words+hangul,words+kodic,words+kodic+bigram target/eval-datasets/miracl-ko
```

`+thdic` segments Thai runs into words with morph-dict's Thai dictionary under its Thai profile,
the one Gleaph loads; `+thdic+bigram` adds the grapheme bigrams as terms of their own. morph-dict's
`just thai` builds the dictionary (PyThaiNLP 5.4.0 word lists, CC0); pass its directory as
`--thdic DIR` or `MORPH_DICT_THAI`:

```sh
just eval --scoring rank-bm25 --thdic path/to/dict-thai \
    --analyzer words,words+thdic,words+thdic+bigram target/eval-datasets/miracl-th
```

By default the command line runs three scorings per dataset: `tf-sum` (Gleaph today), `bm25` (length
normalization baked into each posting's byte at index time) and `rank-bm25` (`concorde-rank`,
normalized at query time from per-document norms). The last two differ in where normalization
happens, so the report prices that choice in quality, latency and bytes.

The property test in `tests/harness.rs` checks that `ConcordeIndex` and `RankIndex` return
exactly the ranking their scoring defines (computed by brute force), so a quality difference between scorings is the
scoring's, not pruning's.

### Prefix and fuzzy words

`--scoring segment` ranks with `concorde-segment`, the engine Gleaph runs, and `--expand`
chooses what the query words ask it for: `exact` (each word itself), `fuzzy` (each word's
nearest terms within the edits Gleaph's `word~` allows for its length) or `prefix` (the terms
starting with the last word, as `word*`). `--perturb` rewrites the queries first: `typo` puts
one edit into one word of four or more letters, and `truncate` cuts the last word, when it has
four or more letters, to its first half (at least three), as a search box sees it mid-typing.
Each perturbation reruns every scoring, so one run prices both the loss a typo costs and what
an expansion wins back:

```sh
just eval --scoring segment --expand exact,fuzzy,prefix --perturb none,typo,truncate
```
