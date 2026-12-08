#!/usr/bin/env python3
"""Download the evaluation datasets and write each in the BEIR layout concorde-eval reads.

    python3 fetch_datasets.py OUT_DIR [--only NAME,...] [--max-docs N] [--max-queries N] [--seed S]

The default suite mixes what a general-purpose database meets: short and long documents and
queries, English and Japanese.

    name        language  documents                  queries               source
    scifact     en        abstracts (medium)         claims                BEIR
    nfcorpus    en        abstracts (medium)         short topics          BEIR
    fiqa        en        forum posts (medium)       questions             BEIR
    arguana     en        arguments (long)           whole arguments       BEIR
    scidocs     en        abstracts (medium)         paper titles          BEIR
    quora       en        questions (very short)     questions             BEIR, subset
    miracl-ja   ja        Wikipedia passages (short) questions             MIRACL dev, subset
    mldr-ja     ja        Wikipedia articles (long)  generated questions   MLDR test, subset

Opt-in, for languages other than Japanese and English (MIRACL dev questions over short
Wikipedia passages, MLDR test questions over long Wikipedia articles; both subset):

    mldr-LANG     LANG in ar de en es fr hi it ko pt ru th zh (mldr-en: ~1 GB download)
    miracl-LANG   LANG in ar bn de en es fa fi fr hi id ko ru sw te th yo zh (reads the
                  whole corpus to find the judged passages: large for de, en, es, fr, ru)
    webfaq-LANG   LANG in the 49 languages of WEBFAQ below: FAQ questions over the answers
                  of web pages (MTEB WebFAQRetrieval test split), one judged answer per
                  question, the same shape in every language. Needs pyarrow (parquet):
                  `uv run --with pyarrow fetch_datasets.py ...`

A subset keeps every document judged for the kept queries plus a seeded uniform sample of the
rest, up to --max-docs. Judged documents make up a larger share of a subset than of the full
corpus, so absolute scores read higher than published ones: compare runs with each other, not
with leaderboards. Each dataset directory gets a meta.json recording its source and subsetting.

Standard library only. Downloads are cached in OUT_DIR/.cache and skipped when present.
"""

from __future__ import annotations

import argparse
import itertools
import json
import urllib.error
import zipfile
from pathlib import Path
from typing import Iterator

from beir_layout import Subset, download, jsonl

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
HF_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

# name -> whether it is subset by default (corpora too large to index whole in a quick run)
BEIR = {
    "scifact": False,
    "nfcorpus": False,
    "fiqa": False,
    "arguana": False,
    "scidocs": False,
    "quora": True,
}
MLDR = ["ar", "de", "en", "es", "fr", "hi", "it", "ja", "ko", "pt", "ru", "th", "zh"]
MIRACL = ["ar", "bn", "de", "en", "es", "fa", "fi", "fr", "hi", "id", "ja", "ko", "ru", "sw", "te", "th", "yo", "zh"]
# ISO 639-1 (the suffix concorde-eval reads the language from) -> WebFAQ's ISO 639-3 directory.
WEBFAQ = {
    "ar": "ara", "az": "aze", "bn": "ben", "bg": "bul", "ca": "cat", "cs": "ces", "da": "dan",
    "de": "deu", "el": "ell", "en": "eng", "et": "est", "fa": "fas", "fi": "fin", "fr": "fra",
    "he": "heb", "hi": "hin", "hr": "hrv", "hu": "hun", "id": "ind", "is": "isl", "it": "ita",
    "ja": "jpn", "ka": "kat", "kk": "kaz", "ko": "kor", "lv": "lav", "lt": "lit", "mr": "mar",
    "ms": "msa", "nl": "nld", "no": "nor", "pl": "pol", "pt": "por", "ro": "ron", "ru": "rus",
    "sk": "slk", "sl": "slv", "es": "spa", "sq": "sqi", "sr": "srp", "sv": "swe", "tl": "tgl",
    "th": "tha", "tr": "tur", "uk": "ukr", "ur": "urd", "uz": "uzb", "vi": "vie", "zh": "zho",
}
WEBFAQ_REPO = "mteb/WebFAQRetrieval"
DEFAULT = [*BEIR, "miracl-ja", "mldr-ja"]
OPT_IN = [f"mldr-{lang}" for lang in MLDR if lang != "ja"] + [f"miracl-{lang}" for lang in MIRACL if lang != "ja"] + [f"webfaq-{lang}" for lang in WEBFAQ]


def fetch_beir(name: str, out: Path, cache: Path, args: argparse.Namespace) -> None:
    archive = download(BEIR_URL.format(name=name), cache)
    extracted = cache / f"beir-{name}"
    if not extracted.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(extracted)
    root = extracted / name
    queries = {q["_id"]: q["text"] for q in jsonl(root / "queries.jsonl")}
    qrels: dict[str, dict[str, int]] = {}
    with (root / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        next(f)
        for line in f:
            q, d, g = line.rstrip("\n").split("\t")
            qrels.setdefault(q, {})[d] = int(g)
    subset = BEIR[name]
    max_docs = args.max_docs if subset else 0
    max_queries = args.max_queries if subset else 0
    s = Subset(queries, qrels, max_queries, args.seed)
    docs = s.select(jsonl(root / "corpus.jsonl"), max_docs, args.seed)
    s.write(out, docs, {"source": BEIR_URL.format(name=name), "split": "test", "max_docs": max_docs, "max_queries": max_queries, "seed": args.seed})


def tsv_rows(path: Path) -> Iterator[list[str]]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line.rstrip("\n").split("\t")


def miracl_shards(lang: str, cache: Path) -> Iterator[Path]:
    """The cached shards docs-0, docs-1, ... of a MIRACL corpus; the first missing one ends it."""
    for shard in itertools.count():
        url = HF_URL.format(repo="miracl/miracl-corpus", path=f"miracl-corpus-v1.0-{lang}/docs-{shard}.jsonl.gz")
        try:
            yield download(url, cache)
        except urllib.error.HTTPError as error:
            if error.code == 404 and shard > 0:
                return
            raise


def fetch_miracl(lang: str, out: Path, cache: Path, args: argparse.Namespace) -> None:
    base = f"miracl-v1.0-{lang}"
    topics = download(HF_URL.format(repo="miracl/miracl", path=f"{base}/topics/topics.{base}-dev.tsv"), cache)
    qrels_path = download(HF_URL.format(repo="miracl/miracl", path=f"{base}/qrels/qrels.{base}-dev.tsv"), cache)
    queries = {row[0]: row[1] for row in tsv_rows(topics)}
    qrels: dict[str, dict[str, int]] = {}
    for q, _, d, g in tsv_rows(qrels_path):
        qrels.setdefault(q, {})[d] = int(g)

    def corpus() -> Iterator[dict]:
        for path in miracl_shards(lang, cache):
            for doc in jsonl(path):
                yield {"_id": doc["docid"], "title": doc.get("title", ""), "text": doc["text"]}

    s = Subset(queries, qrels, args.max_queries, args.seed)
    docs = s.select(corpus(), args.max_docs, args.seed)
    s.write(out, docs, {"source": "miracl/miracl (dev) + miracl/miracl-corpus", "split": "dev", "max_docs": args.max_docs, "max_queries": args.max_queries, "seed": args.seed})


def fetch_mldr(lang: str, out: Path, cache: Path, args: argparse.Namespace) -> None:
    base = f"mldr-v1.0-{lang}"
    test = download(HF_URL.format(repo="Shitao/MLDR", path=f"{base}/test.jsonl.gz"), cache)
    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    for row in jsonl(test):
        queries[row["query_id"]] = row["query"]
        for p in row.get("positive_passages", []):
            qrels.setdefault(row["query_id"], {})[p["docid"]] = 1
    corpus_path = download(HF_URL.format(repo="Shitao/MLDR", path=f"{base}/corpus.jsonl.gz"), cache)

    def corpus() -> Iterator[dict]:
        for doc in jsonl(corpus_path):
            yield {"_id": doc["docid"], "title": "", "text": doc["text"]}

    # Long documents: a smaller default corpus keeps a run quick.
    max_docs = args.max_docs // 5 if args.max_docs else 0
    s = Subset(queries, qrels, args.max_queries, args.seed)
    docs = s.select(corpus(), max_docs, args.seed)
    s.write(out, docs, {"source": f"Shitao/MLDR {base}", "split": "test", "max_docs": max_docs, "max_queries": args.max_queries, "seed": args.seed})


def parquet_rows(config: str, cache: Path) -> Iterator[dict]:
    """The rows of every test parquet file of one WebFAQ config (`vie-corpus`, ...)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit("webfaq-* needs pyarrow: uv run --with pyarrow fetch_datasets.py ...") from error
    listing = download(f"https://huggingface.co/api/datasets/{WEBFAQ_REPO}/tree/main/{config}", cache)
    paths = sorted(entry["path"] for entry in json.loads(listing.read_text(encoding="utf-8")) if entry["path"].endswith(".parquet"))
    for path in paths:
        table = pq.read_table(download(HF_URL.format(repo=WEBFAQ_REPO, path=path), cache))
        yield from table.to_pylist()


def fetch_webfaq(lang: str, out: Path, cache: Path, args: argparse.Namespace) -> None:
    code = WEBFAQ[lang]
    queries = {str(row.get("_id", row.get("id"))): row["text"] for row in parquet_rows(f"{code}-queries", cache)}
    qrels: dict[str, dict[str, int]] = {}
    for row in parquet_rows(f"{code}-qrels", cache):
        qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])

    def corpus() -> Iterator[dict]:
        for row in parquet_rows(f"{code}-corpus", cache):
            yield {"_id": str(row.get("_id", row.get("id"))), "title": row.get("title") or "", "text": row["text"]}

    s = Subset(queries, qrels, args.max_queries, args.seed)
    docs = s.select(corpus(), args.max_docs, args.seed)
    s.write(out, docs, {"source": f"{WEBFAQ_REPO} {code}", "split": "test", "max_docs": args.max_docs, "max_queries": args.max_queries, "seed": args.seed})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", help=f"comma-separated subset of {', '.join(DEFAULT + OPT_IN)}")
    parser.add_argument("--max-docs", type=int, default=100_000, help="cap for subset corpora (0 = whole corpus); MLDR uses a fifth")
    parser.add_argument("--max-queries", type=int, default=1_000, help="cap for subset query sets (0 = all)")
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()

    names = args.only.split(",") if args.only else DEFAULT
    cache = args.out / ".cache"
    for name in names:
        out = args.out / name
        if name in BEIR:
            fetch_beir(name, out, cache, args)
        elif name.startswith("miracl-") and name.removeprefix("miracl-") in MIRACL:
            fetch_miracl(name.removeprefix("miracl-"), out, cache, args)
        elif name.startswith("webfaq-") and name.removeprefix("webfaq-") in WEBFAQ:
            fetch_webfaq(name.removeprefix("webfaq-"), out, cache, args)
        elif name.startswith("mldr-") and name.removeprefix("mldr-") in MLDR:
            fetch_mldr(name.removeprefix("mldr-"), out, cache, args)
        else:
            parser.error(f"unknown dataset {name}")


if __name__ == "__main__":
    main()
