# concorde-rank

Ranking models for [`concorde-index`](../../README.md). BM25 is the default: Lucene's variant
(`idf = ln(1 + (N − df + 0.5) / (df + 0.5))`, never negative), computed in fixed point so the
crate stays `no_std` and free of floating point, and the top-k driver sums scores exactly.

## What the storage keeps

| Data | Granularity | Built with | Updated |
| --- | --- | --- | --- |
| `CollectionStats` | per field | `add_doc` / `remove_doc` | as documents come and go |
| norms | 1 byte per docid | `FieldNorm::from_len` | once, when the document is written |
| impacts | 2 bytes per 128 postings of the term | `ImpactsBuf::record` | as postings are appended |

A norm is the document's length on a log scale (exact below 24 tokens, within 1/8 above). An
impact is the largest tf and the smallest norm among one block of 128 postings of a term's
list. Blocks are positional, so the table costs two bytes per 128 postings whatever docids the
list spans; the top-k driver applies each bound up to the block's last docid, which the posting
list's skip index records.

## Why impacts, not stored score bounds

BM25 depends on the document count and the average length, which change with every write. A
stored score bound goes stale; the pair (max tf, min norm) does not. At query time `Bm25`
scores the pair with the current statistics, and since contributions rise with tf and fall with
length, the result bounds every posting in the block. Block-max pruning therefore stays exact:
`tests/bm25.rs` checks the driver against exhaustive scoring on random corpora and parameters.

## Use

```rust
use concorde_index::{FreqVarintReader, QueryList, encode_freq_varint, topk_disjunctive};
use concorde_rank::{Bm25, Bm25Params, CollectionStats, FieldNorm, ImpactsBuf, Norms};

let lens = [12, 3, 40, 7];
let mut stats = CollectionStats::default();
let norms: Vec<u8> = lens
    .iter()
    .map(|&len| {
        stats.add_doc(len);
        FieldNorm::from_len(len).to_byte()
    })
    .collect();
let (docids, tfs) = ([0, 1, 2], [2, 1, 5]);
let postings = encode_freq_varint(&docids, &tfs)?;
let mut impacts = ImpactsBuf::new();
for (position, (&docid, &tf)) in (0..).zip(docids.iter().zip(&tfs)) {
    impacts.record(position, u8::try_from(tf)?, FieldNorm::from_len(lens[docid as usize]));
}

let bm25 = Bm25::new(Bm25Params::default(), stats);
let term = bm25.term(3, Norms::new(&norms), impacts.impacts());
let mut lists = [QueryList::new(FreqVarintReader::new(&postings)?, term)];
let hits = topk_disjunctive(&mut lists, 2)?;
assert_eq!(hits[0].docid(), 1);
```

Scores are BM25 values times `SCORE_SCALE` (2^16), rounded down.

## Across segments and shards

Statistics merge (`CollectionStats::merge`) and document frequencies add, so a query over
several segments builds one `Bm25` from the merged statistics and every segment's lists score
on the same scale.
