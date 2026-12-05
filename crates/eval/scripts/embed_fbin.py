#!/usr/bin/env python3
"""Embed a corpus prefix and a query sample to .fbin files, for vector-index recall runs.

    python3 embed_fbin.py --model e5-small --corpus FILE.jsonl[.gz] --limit 1000000
                          --queries FILE.jsonl[.gz] --query-limit 1000 --out PREFIX

Reads rows with "text" (and an optional "title") from --corpus in file order, the first
--limit of them, and "text" (or "query") from --queries, a seeded sample of --query-limit.
Writes PREFIX.base.fbin and PREFIX.queries.fbin in the big-ann-benchmarks layout (u32 count,
u32 dims, row-major f32), normalized, with the model's prompts from embed_eval.MODELS.
gleaph's `cargo run -p gleaph-vector-core --example recall` reads them.

Needs: numpy, sentence-transformers (and torch).
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import random
import sys

from embed_eval import MODELS, encode


def rows(path: str):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def write_fbin(path: str, vectors) -> None:
    import numpy as np

    with open(path, "wb") as out:
        out.write(np.array(vectors.shape, dtype="<u4").tobytes())
        out.write(vectors.astype("<f4").tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--limit", type=int, default=1_000_000)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--query-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from sentence_transformers import SentenceTransformer

    hf_id, query_prefix, document_prefix = MODELS[args.model]
    model = SentenceTransformer(hf_id, trust_remote_code=True)
    texts = [
        f"{r['title']}\n{r['text']}" if r.get("title") else r["text"]
        for r in itertools.islice(rows(args.corpus), args.limit)
    ]
    write_fbin(f"{args.out}.base.fbin", encode(model, texts, document_prefix, None))
    queries = [r.get("text") or r["query"] for r in rows(args.queries)]
    random.Random(args.seed).shuffle(queries)
    queries = queries[: args.query_limit]
    write_fbin(f"{args.out}.queries.fbin", encode(model, queries, query_prefix, None))
    print(f"{len(texts)} documents, {len(queries)} queries", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
