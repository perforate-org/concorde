#!/usr/bin/env python3
"""Fetch extra Hebrew, Vietnamese and Chinese retrieval sets (Belebele, MLQA, C-MTEB, translated BEIR,
...) into the BEIR layout concorde-eval reads.

    uv run --with pyarrow --with huggingface_hub python -I crates/eval/scripts/fetch_extra.py \
        target/eval-datasets [--only NAME,...]

Subsetting is the same as fetch_datasets.py (beir_layout.Subset): at most
1000 judged queries (seed 20261201) and at most 100,000 docs, keeping every judged doc of the
kept queries. Parquet files are streamed batch by batch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beir_layout import Subset, log  # noqa: E402

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

MAX_DOCS = 100_000
MAX_QUERIES = 1_000
SEED = 20261201


def fetch(repo: str, path: str, cache: Path) -> Path:
    return Path(hf_hub_download(repo, path, repo_type="dataset", cache_dir=cache))


def files(repo: str, prefix: str, split: str) -> list[str]:
    """Parquet files of `repo` under `prefix` for `split` (any file there if none is named by split)."""
    all_files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet")]
    named = [f for f in all_files if f"/{split}-" in f or f.rsplit("/", 1)[-1].startswith(f"{split}-")]
    return sorted(named or all_files)


def rows(paths: list[Path], columns: list[str] | None = None) -> Iterator[dict]:
    for p in paths:
        pf = pq.ParquetFile(p)
        cols = [c for c in (columns or pf.schema_arrow.names) if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=4096, columns=cols):
            yield from batch.to_pylist()


def mteb_triple(repo: str, corpus: str, queries: str, qrels: str, split: str, cache: Path, qrels_repo: str | None = None):
    """Queries, qrels and a corpus stream from an MTEB-style parquet repo."""
    get = lambda r, prefix: [fetch(r, f, cache) for f in files(r, prefix, split)]  # noqa: E731
    qs = {str(r.get("id", r.get("_id"))): r["text"] for r in rows(get(repo, queries))}
    qrel: dict[str, dict[str, int]] = {}
    for r in rows(get(qrels_repo or repo, qrels)):
        q = str(r.get("query-id", r.get("qid")))
        d = str(r.get("corpus-id", r.get("pid")))
        qrel.setdefault(q, {})[d] = int(r.get("score", 1))
    corpus_paths = get(repo, corpus)

    def docs() -> Iterator[dict]:
        for r in rows(corpus_paths):
            yield {"_id": str(r.get("id", r.get("_id"))), "title": r.get("title") or "", "text": r["text"]}

    return qs, qrel, docs()


def write(name: str, out_root: Path, qs, qrel, docs, source: str, split: str) -> None:
    s = Subset(qs, qrel, MAX_QUERIES, SEED)
    kept = s.select(docs, MAX_DOCS, SEED)
    s.write(out_root / name, kept, {"source": source, "split": split, "max_docs": MAX_DOCS, "max_queries": MAX_QUERIES, "seed": SEED})


def belebele(lang: str, name: str, out_root: Path, cache: Path) -> None:
    """MTEB BelebeleRetrieval, monolingual: questions retrieve their FLORES passage."""
    path = fetch("mteb/belebele", f"data/{lang}.jsonl", cache)
    passages: dict[str, str] = {}
    qs: dict[str, str] = {}
    qrel: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            p = r["flores_passage"]
            pid = passages.setdefault(p, f"p{len(passages)}")
            qid = f"q{i}"
            qs[qid] = r["question"]
            qrel[qid] = {pid: 1}
    docs = ({"_id": pid, "title": "", "text": p} for p, pid in passages.items())
    write(name, out_root, qs, qrel, docs, f"mteb/belebele {lang}-{lang} (BelebeleRetrieval form: question -> flores_passage)", "test")


def mlqa(pair: str, name: str, out_root: Path, cache: Path) -> None:
    write(name, out_root, *mteb_triple("mteb/MLQARetrieval", f"{pair}-corpus/", f"{pair}-queries/", f"{pair}-qrels/", "test", cache), f"mteb/MLQARetrieval {pair}", "test")


def cmteb(task: str, name: str, out_root: Path, cache: Path) -> None:
    repo = f"C-MTEB/{task}"
    write(name, out_root, *mteb_triple(repo, "data/corpus", "data/queries", "data/", "dev", cache, qrels_repo=f"{repo}-qrels"), f"{repo} + {repo}-qrels", "dev")


def plain(repo: str, split: str, name: str, out_root: Path, cache: Path, prefix: str = "") -> None:
    write(name, out_root, *mteb_triple(repo, f"{prefix}corpus/", f"{prefix}queries/", f"{prefix}qrels/", split, cache), repo + (f" {prefix.rstrip('-')}" if prefix else ""), split)


def jsonl_rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def beir_he(task: str, name: str, out_root: Path, cache: Path) -> None:
    """biunlp/beir-he-TASK: BEIR translated to Hebrew (Hebrew fields only; *_en dropped)."""
    repo = f"biunlp/beir-he-{task}"
    qs = {str(r["_id"]): r["text"] for r in jsonl_rows(fetch(repo, "queries.jsonl", cache))}
    qrel: dict[str, dict[str, int]] = {}
    for r in jsonl_rows(fetch(repo, "qrels/test.jsonl", cache)):
        qrel.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    corpus = fetch(repo, "corpus.jsonl", cache)
    docs = ({"_id": str(r["_id"]), "title": r.get("title") or "", "text": r["text"]} for r in jsonl_rows(corpus))
    write(name, out_root, qs, qrel, docs, repo, "test")


JOBS = {
    "scifact-he": lambda o, c: beir_he("scifact", "scifact-he", o, c),
    "nfcorpus-he": lambda o, c: beir_he("nfcorpus", "nfcorpus-he", o, c),
    "fiqa-he": lambda o, c: beir_he("fiqa", "fiqa-he", o, c),
    "arguana-he": lambda o, c: beir_he("arguana", "arguana-he", o, c),
    "belebele-he": lambda o, c: belebele("heb_Hebr", "belebele-he", o, c),
    "belebele-vi": lambda o, c: belebele("vie_Latn", "belebele-vi", o, c),
    "belebele-zh": lambda o, c: belebele("zho_Hans", "belebele-zh", o, c),
    "mlqa-vi": lambda o, c: mlqa("vie-vie", "mlqa-vi", o, c),
    "mlqa-zh": lambda o, c: mlqa("zho-zho", "mlqa-zh", o, c),
    "mkqa-he": lambda o, c: plain("mteb/MKQARetrieval", "train", "mkqa-he", o, c, prefix="he-"),
    "cmedqa-zh": lambda o, c: cmteb("CmedqaRetrieval", "cmedqa-zh", o, c),
    "mmarco-zh": lambda o, c: cmteb("MMarcoRetrieval", "mmarco-zh", o, c),
    "t2-zh": lambda o, c: cmteb("T2Retrieval", "t2-zh", o, c),
    "zaclegal-vi": lambda o, c: plain("GreenNode/zalo-ai-legal-text-retrieval-vn", "test", "zaclegal-vi", o, c),
    "viequad-vi": lambda o, c: plain("mteb/VieQuADRetrieval", "validation", "viequad-vi", o, c),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--only")
    args = ap.parse_args()
    cache = args.out / ".cache" / "hf"
    for name in args.only.split(",") if args.only else JOBS:
        log(f"== {name}")
        JOBS[name](args.out, cache)


if __name__ == "__main__":
    main()
