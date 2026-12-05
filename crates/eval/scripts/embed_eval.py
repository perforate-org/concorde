#!/usr/bin/env python3
"""Compare embedding models for dense retrieval and for fusion with a BM25 run.

    python3 embed_eval.py --models e5-small,bekko-a8m,... [--trec RUN_DIR] [--dims 128]
                          [--cache DIR] [--out results.tsv] DATASET_DIR...

For every model and dataset, embeds the corpus and the judged queries with the model's own
prompts (MODELS below), ranks the top 100 documents by cosine similarity and reports nDCG@10,
Recall@100 and MRR@10, the corpus encoding rate (documents per second on this machine) and,
when --trec holds the dataset's BM25 run, equal-weight RRF of the two over each list's top 20
(Gleaph's hybrid SEARCH window floor). --dims truncates to the first N dimensions and
renormalizes (Matryoshka models). Metrics are hybrid_eval.py's, so rows compare with its report.

Needs: numpy, sentence-transformers (and torch).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from hybrid_eval import DEPTH, load_dataset, load_trec, mean_quality, rrf

# name -> (Hugging Face id, query prefix or prompt name, document prefix or prompt name).
# A value starting with "@" is a sentence-transformers prompt name configured by the model.
MODELS = {
    "static-mrl": ("sentence-transformers/static-similarity-mrl-multilingual-v1", "", ""),
    "bekko-a8m": ("hotchpotch/bekko-embedding-v1-a8m", "", ""),
    "bekko-a25m": ("hotchpotch/bekko-embedding-v1-a25m", "", ""),
    "e5-small": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "e5-base": ("intfloat/multilingual-e5-base", "query: ", "passage: "),
    "harrier-270m": ("microsoft/harrier-oss-v1-270m", "@web_search_query", ""),
    "harrier-0.6b": ("microsoft/harrier-oss-v1-0.6b", "@web_search_query", ""),
    "gemma2": ("google/embeddinggemma-2", "task: search result | query: ", "title: none | text: "),
    "qwen3-0.6b": ("Qwen/Qwen3-Embedding-0.6B", "@query", ""),
    "bge-m3": ("BAAI/bge-m3", "", ""),
}


def encode(model, texts: list[str], prefix: str, dims: int | None):
    import numpy as np

    kwargs = {"prompt_name": prefix[1:]} if prefix.startswith("@") else {}
    texts = texts if prefix.startswith("@") else [prefix + text for text in texts]
    vectors = model.encode(
        texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False, **kwargs
    ).astype(np.float32)
    if dims:
        vectors = vectors[:, :dims]
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def dense_run(documents, judged, model, spec, dims, cache: Path):
    """(run, documents per second; None when the corpus came from the cache)."""
    import numpy as np

    _, query_prefix, document_prefix = spec
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / f"{spec[0].replace('/', '__')}.npy"
    rate = None
    if cached.exists():
        corpus = np.load(cached)
    else:
        start = time.perf_counter()
        corpus = encode(model, [text for _, text in documents], document_prefix, None)
        rate = len(documents) / (time.perf_counter() - start)
        np.save(cached, corpus)
    if dims:
        corpus = corpus[:, :dims]
        corpus = corpus / np.maximum(np.linalg.norm(corpus, axis=1, keepdims=True), 1e-12)
    qids = list(judged)
    queries = encode(model, [judged[qid][0] for qid in qids], query_prefix, dims)
    run = {}
    for start in range(0, len(qids), 256):
        scores = queries[start : start + 256] @ corpus.T
        top = np.argpartition(-scores, min(DEPTH, scores.shape[1] - 1), axis=1)[:, :DEPTH]
        for row, qid in enumerate(qids[start : start + 256]):
            order = top[row][np.argsort(-scores[row, top[row]], kind="stable")]
            run[qid] = [documents[index][0] for index in order]
    return run, rate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--models", required=True)
    parser.add_argument("--trec", type=Path)
    parser.add_argument("--dims", type=int)
    parser.add_argument("--split", default="test")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    header = ["model", "dims", "dataset", "run", "ndcg@10", "recall@100", "mrr@10", "docs_per_s"]
    print("\t".join(header), flush=True)
    rows = []
    for name in args.models.split(","):
        spec = MODELS[name]
        model = SentenceTransformer(spec[0], trust_remote_code=True)
        dims = args.dims or model.get_sentence_embedding_dimension()
        for directory in args.datasets:
            documents, judged = load_dataset(directory, args.split)
            cache = (args.cache or directory / ".embeddings") / directory.name
            dense, rate = dense_run(documents, judged, model, spec, args.dims, cache)
            found = [("dense", mean_quality(dense, judged))]
            for path in sorted(args.trec.glob(f"{directory.name}.*.trec")) if args.trec else []:
                bm25 = load_trec(path)
                fused = {q: rrf([dense.get(q, []), bm25.get(q, [])], 20) for q in judged}
                retriever = path.name[len(directory.name) + 1 : -len(".trec")]
                found.append((f"rrf({retriever}, dense)", mean_quality(fused, judged)))
            for run, quality in found:
                row = [name, dims, directory.name, run, *(round(v, 4) for v in quality)]
                row.append(round(rate, 1) if rate and run == "dense" else "")
                print("\t".join(map(str, row)), flush=True)
                rows.append(row)
        del model
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, delimiter="\t")
            writer.writerow(header)
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
