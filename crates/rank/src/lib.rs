//! Ranking models over [`concorde_index`]: BM25 in fixed point, and the per-document and
//! per-block data that let it prune exactly.
//!
//! Ranking with BM25 needs three things beyond the postings, all kept by the caller's storage:
//!
//! - [`CollectionStats`] per field: the document count and total length, updated as documents
//!   are added and removed.
//! - [`Norms`]: each document's length as one [`FieldNorm`] byte, indexed by docid.
//! - [`Impacts`] per term: for each block of 128 postings the largest tf and smallest norm of
//!   the term's postings there, built with [`ImpactsBuf`] as postings are written.
//!
//! At query time [`Bm25`] turns the statistics into per-norm tables once, and [`Bm25::term`]
//! makes each term's [`Scorer`](concorde_index::Scorer) for
//! [`topk_disjunctive`](concorde_index::topk_disjunctive). Block bounds are computed from the
//! impacts with the query's own statistics, so they stay sound however the collection changes.
//!
//! ```
//! use concorde_index::{FreqVarintReader, QueryList, encode_freq_varint, topk_disjunctive};
//! use concorde_rank::{Bm25, Bm25Params, CollectionStats, FieldNorm, ImpactsBuf, Norms};
//!
//! // Index time: per document a norm and the field's statistics; per term postings and impacts.
//! let lens = [12, 3, 40, 7];
//! let mut stats = CollectionStats::default();
//! let norms: Vec<u8> = lens
//!     .iter()
//!     .map(|&len| {
//!         stats.add_doc(len);
//!         FieldNorm::from_len(len).to_byte()
//!     })
//!     .collect();
//! let (docids, tfs) = ([0, 1, 2], [2, 1, 5]);
//! let postings = encode_freq_varint(&docids, &tfs)?;
//! let mut impacts = ImpactsBuf::new();
//! for (position, (&docid, &tf)) in (0..).zip(docids.iter().zip(&tfs)) {
//!     impacts.record(position, u8::try_from(tf)?, FieldNorm::from_len(lens[docid as usize]));
//! }
//!
//! // Query time.
//! let bm25 = Bm25::new(Bm25Params::default(), stats);
//! let term = bm25.term(3, Norms::new(&norms), impacts.impacts());
//! let mut lists = [QueryList::new(FreqVarintReader::new(&postings)?, term)];
//! let hits = topk_disjunctive(&mut lists, 2)?;
//! // The short document with one occurrence outranks the long one with five.
//! assert_eq!(hits[0].docid(), 1);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```
//!
//! Library code never panics; arithmetic saturates, so absurd statistics bend scores instead of
//! failing. The crate is `no_std` + `alloc`.

#![no_std]

extern crate alloc;

// Layers, each using only those before it: `norm` and `stats`, then `impact`, then `bm25`.
mod bm25;
mod impact;
mod norm;
mod stats;

pub use bm25::{B, Bm25, Bm25Params, Bm25Term, K1, SCORE_SCALE, TermWeight};
pub use impact::{CorruptImpacts, Impact, Impacts, ImpactsBuf};
pub use norm::{FieldNorm, Norms};
pub use stats::CollectionStats;
