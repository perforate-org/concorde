"""Shared pieces of fetch_datasets.py: cached downloads, JSON lines, and subsetting a judged
dataset into the BEIR layout concorde-eval reads."""

from __future__ import annotations

import gzip
import json
import random
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def download(url: str, cache: Path) -> Path:
    """Fetches `url` into `cache` once; returns the cached path."""
    target = cache / url.split("://", 1)[1].replace("/", "_")
    if target.exists():
        return target
    cache.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    log(f"downloading {url}")
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)
    partial.rename(target)
    return target


def jsonl(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


class Reservoir:
    """A uniform sample of at most `size` items from a stream (Algorithm R)."""

    def __init__(self, size: int | None, seed: int):
        self.size = size or 0
        self.rng = random.Random(seed)
        self.seen = 0
        self.items: list = []

    def offer(self, item) -> None:
        self.seen += 1
        if len(self.items) < self.size:
            self.items.append(item)
            return
        slot = self.rng.randrange(self.seen)
        if slot < self.size:
            self.items[slot] = item


class Subset:
    """Queries, their judgments, and the documents to keep."""

    def __init__(self, queries: dict[str, str], qrels: dict[str, dict[str, int]], max_queries: int, seed: int):
        judged = sorted(q for q in queries if any(g > 0 for g in qrels.get(q, {}).values()))
        if max_queries and len(judged) > max_queries:
            judged = sorted(random.Random(seed).sample(judged, max_queries))
        self.queries = {q: queries[q] for q in judged}
        self.qrels = {q: qrels[q] for q in judged}
        self.judged_docs = {d for q in judged for d in self.qrels[q]}

    def select(self, corpus: Iterable[dict], max_docs: int, seed: int) -> list[dict]:
        """Judged documents plus a reservoir sample of the others, in corpus order."""
        room = max(max_docs - len(self.judged_docs), 0) if max_docs else None
        sample = Reservoir(room, seed)
        kept: list[tuple[int, dict]] = []
        for position, doc in enumerate(corpus):
            if room is None or doc["_id"] in self.judged_docs:
                kept.append((position, doc))
            else:
                sample.offer((position, doc))
        return [doc for _, doc in sorted(kept + sample.items, key=lambda item: item[0])]

    def write(self, out: Path, docs: list[dict], meta: dict) -> None:
        if out.exists():
            shutil.rmtree(out)
        (out / "qrels").mkdir(parents=True)
        present = {d["_id"] for d in docs}
        with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"_id": d["_id"], "title": d.get("title", ""), "text": d["text"]}, ensure_ascii=False) + "\n")
        with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
            for q, text in self.queries.items():
                f.write(json.dumps({"_id": q, "text": text}, ensure_ascii=False) + "\n")
        with (out / "qrels" / "test.tsv").open("w", encoding="utf-8") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for q, judgments in self.qrels.items():
                for d, grade in sorted(judgments.items()):
                    if d in present:
                        f.write(f"{q}\t{d}\t{grade}\n")
        meta = {**meta, "documents": len(docs), "queries": len(self.queries)}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {out}: {len(docs)} documents, {len(self.queries)} queries")
