#!/usr/bin/env python3
"""Fuse a concorde-eval BM25 run with a dense retriever by reciprocal rank fusion, and judge both.

    python3 hybrid_eval.py --trec RUN_DIR [--model NAME] [--windows 10,20,50,100]
                           [--bm25-weights 1] [--cache DIR] [--out results.tsv] DATASET_DIR...

For every dataset, RUN_DIR must hold the BM25 run `concorde-eval --trec RUN_DIR` wrote
(`<dataset>.<retriever>.trec`; with several retrievers, each is fused in turn). The script
embeds the corpus and the judged queries with a sentence-transformers model, ranks the top 100
documents per query by cosine similarity, and reports nDCG@10, Recall@100 and MRR@10 for:

- the BM25 run alone, the dense run alone;
- RRF of the two with rank constant 60 over each list's top `w`, for every `w` in --windows
  (Gleaph's hybrid SEARCH fuses each index's top `max(LIMIT, 100)`), and for every BM25 weight
  in --bm25-weights (weighted RRF: the BM25 list's `1 / (60 + r)` is multiplied by the weight,
  the dense list's by 1).

Metrics follow concorde-eval's (pytrec_eval definitions, macro averages over the judged
queries: those with a relevant document in the corpus), so the BM25 row reproduces its report.

The default model is intfloat/multilingual-e5-small, a small multilingual model that a database
user could plausibly serve; its `query: ` and `passage: ` prefixes are applied. Corpus
embeddings are cached in --cache (default DATASET_DIR/.embeddings) per model.

Needs: numpy, sentence-transformers (and torch).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

RRF_K = 60
TOP = 10
DEPTH = 100


def load_dataset(directory: Path, split: str):
    """Documents (id, text) in corpus order and judged queries {qid: (text, {doc_id: grade})}."""
    documents = []
    with open(directory / "corpus.jsonl", encoding="utf-8") as corpus:
        for line in corpus:
            row = json.loads(line)
            title = row.get("title") or ""
            text = row["text"] if not title else f"{title}\n{row['text']}"
            documents.append((row["_id"], text))
    known = {doc_id for doc_id, _ in documents}
    texts = {}
    with open(directory / "queries.jsonl", encoding="utf-8") as queries:
        for line in queries:
            row = json.loads(line)
            texts[row["_id"]] = row["text"]
    relevant: dict[str, dict[str, int]] = {}
    with open(directory / "qrels" / f"{split}.tsv", encoding="utf-8") as qrels:
        reader = csv.reader(qrels, delimiter="\t")
        next(reader, None)
        for row in reader:
            qid, doc_id, grade = row[0], row[1], int(row[2])
            if grade > 0 and doc_id in known:
                relevant.setdefault(qid, {})[doc_id] = grade
    judged = {qid: (texts[qid], grades) for qid, grades in relevant.items() if qid in texts}
    return documents, judged


def load_trec(path: Path) -> dict[str, list[str]]:
    run: dict[str, list[tuple[int, str]]] = {}
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            qid, _, doc_id, rank, _score, _tag = line.split()
            run.setdefault(qid, []).append((int(rank), doc_id))
    return {qid: [doc for _, doc in sorted(ranked)] for qid, ranked in run.items()}


def quality(ranked: list[str], grades: dict[str, int]) -> tuple[float, float, float]:
    dcg = sum(grades.get(doc, 0) / math.log2(rank + 1) for rank, doc in enumerate(ranked[:TOP], 1))
    ideal = sorted(grades.values(), reverse=True)[:TOP]
    idcg = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    found = sum(1 for doc in ranked[:DEPTH] if grades.get(doc, 0) > 0)
    first = next((1.0 / rank for rank, doc in enumerate(ranked[:TOP], 1) if grades.get(doc, 0) > 0), 0.0)
    return (dcg / idcg if idcg else 0.0, found / len(grades) if grades else 0.0, first)


def mean_quality(run: dict[str, list[str]], judged) -> tuple[float, float, float]:
    rows = [quality(run.get(qid, []), grades) for qid, (_, grades) in judged.items()]
    return tuple(sum(column) / len(rows) for column in zip(*rows))


def rrf(lists: list[list[str]], window: int, weights: list[float] | None = None) -> list[str]:
    """Gleaph's fusion: score by sum of weight / (60 + rank) over each list's top `window`, ties
    by key ascending."""
    scores: dict[str, float] = {}
    for ranked, weight in zip(lists, weights or [1.0] * len(lists)):
        for rank, doc in enumerate(ranked[:window], 1):
            scores[doc] = scores.get(doc, 0.0) + weight / (RRF_K + rank)
    return [doc for doc, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]


def prefixes(model: str) -> tuple[str, str]:
    return ("query: ", "passage: ") if "e5" in model.lower() else ("", "")


def dense_run(documents, judged, model_name: str, cache: Path) -> dict[str, list[str]]:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    query_prefix, passage_prefix = prefixes(model_name)
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / (model_name.replace("/", "__") + ".npy")
    if cached.exists():
        corpus = np.load(cached)
    else:
        corpus = model.encode(
            [passage_prefix + text for _, text in documents],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(cached, corpus)
    qids = list(judged)
    queries = model.encode(
        [query_prefix + judged[qid][0] for qid in qids],
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    run = {}
    for start in range(0, len(qids), 256):
        scores = queries[start : start + 256] @ corpus.T
        top = np.argpartition(-scores, min(DEPTH, scores.shape[1] - 1), axis=1)[:, :DEPTH]
        for row, qid in enumerate(qids[start : start + 256]):
            order = top[row][np.argsort(-scores[row, top[row]], kind="stable")]
            run[qid] = [documents[index][0] for index in order]
    return run


def fused_runs(dense, bm25, judged, windows, weights):
    """(BM25 weight, window, quality) for each RRF of the dense and BM25 runs."""
    for weight in weights:
        for window in windows:
            fused = {qid: rrf([dense.get(qid, []), bm25.get(qid, [])], window, [1.0, weight]) for qid in judged}
            yield weight, window, mean_quality(fused, judged)


def fusion_label(retriever: str, weight: float) -> str:
    return f"rrf({retriever}, dense)" if weight == 1 else f"rrf({retriever}*{weight:g}, dense)"


def dataset_rows(directory: Path, bm25_runs: list[Path], args, windows, weights):
    """Every row for one dataset: dense, then each BM25 run and its fusions."""
    name = directory.name
    documents, judged = load_dataset(directory, args.split)
    dense = dense_run(documents, judged, args.model, args.cache or directory / ".embeddings")
    rows = [(name, "dense", "-", *mean_quality(dense, judged))]
    for path in bm25_runs:
        bm25 = load_trec(path)
        retriever = path.name[len(name) + 1 : -len(".trec")]
        rows.append((name, retriever, "-", *mean_quality(bm25, judged)))
        rows.extend(
            (name, fusion_label(retriever, weight), window, *quality)
            for weight, window, quality in fused_runs(dense, bm25, judged, windows, weights)
        )
    return rows


def format_row(row) -> str:
    return "\t".join(str(round(v, 4)) if isinstance(v, float) else str(v) for v in row)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--trec", type=Path, required=True)
    parser.add_argument("--model", default="intfloat/multilingual-e5-small")
    parser.add_argument("--windows", default="10,20,50,100")
    parser.add_argument("--bm25-weights", default="1")
    parser.add_argument("--split", default="test")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    windows = [int(w) for w in args.windows.split(",")]
    weights = [float(w) for w in args.bm25_weights.split(",")]

    rows = []
    for directory in args.datasets:
        bm25_runs = sorted(args.trec.glob(f"{directory.name}.*.trec"))
        if not bm25_runs:
            print(f"{directory.name}: no BM25 run in {args.trec}", file=sys.stderr)
            return 1
        found = dataset_rows(directory, bm25_runs, args, windows, weights)
        print("\n".join(format_row(row) for row in found), flush=True)
        rows.extend(found)

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, delimiter="\t")
            writer.writerow(["dataset", "run", "window", "ndcg@10", "recall@100", "mrr@10"])
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
