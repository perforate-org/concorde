//! Immutable segments of an inverted index, for any storage that can hold a byte string.
//!
//! A segment is one contiguous image: a term dictionary, each term's posting list and impact
//! table, the documents' keys, and each field's lengths and norms. Nothing in it changes once
//! written. An index is a list of segments, a set of deleted docids per segment, and documents
//! not yet written to one; where those live (a key-value store, a stable-memory cell) is the
//! caller's choice, and so is where the images live (a file, a run of pages).
//!
//! - [`SegmentWriter`] turns [`Document`]s (already analyzed: a key and units per field) into an
//!   image. Docids follow key order, so a key is found by binary search and merges renumber
//!   documents monotonically.
//! - [`Segment`] reads an image: field statistics, a term's postings (and their positions, for a
//!   field that keeps them), a docid's key and a key's docid.
//! - [`search()`] ranks the live documents of several segments together with BM25 from
//!   `concorde-rank`, summing statistics over the segments, deleted documents included;
//!   [`search_phrase()`] ranks those holding every [`Phrase`] of a [`PhraseQuery`], whose other
//!   terms add to the score without filtering.
//!   [`search_fields()`] ranks by several fields at once, for terms the caller chose and weighed
//!   (from [`terms_matching()`], say), and [`best_in_runs()`] finds the best document of each
//!   given run of docids.
//! - [`merge()`] writes the live documents of several segments as one, byte for byte the image the
//!   writer gives for them. [`Merge`] does it a step at a time into a [`Spool`], and saves where
//!   it stands between steps so a restart takes it up again.
//!
//! ```
//! use concorde_rank::Bm25Params;
//! use concorde_segment::{
//!     Analyzer, DeletedDocs, Document, FieldId, FieldSpec, Schema, Segment, SegmentWriter, View,
//!     merge, search,
//! };
//!
//! let body = FieldId::new(0);
//! let schema = Schema::new([FieldSpec::new(body, Analyzer::new(1, 1))])?;
//! let image = |docs: &[(&str, &str)]| {
//!     let mut writer = SegmentWriter::new(schema.clone());
//!     for (key, text) in docs {
//!         let mut doc = Document::new(key.as_bytes());
//!         doc.add(body, text.split(' '));
//!         writer.add(doc)?;
//!     }
//!     writer.finish()
//! };
//! let older = image(&[("a", "rust search engine"), ("b", "graph database")])?;
//! let newer = image(&[("c", "rust graph"), ("d", "search search search")])?;
//! let (older, newer) = (Segment::open(&older)?, Segment::open(&newer)?);
//!
//! // "b" was deleted after its segment was written.
//! let deleted = DeletedDocs::from_iter(older.docid(b"b")?);
//! let none = DeletedDocs::new();
//! let views = [View::new(&older, &deleted), View::new(&newer, &none)];
//!
//! let hits = search(&views, body, &[b"search"], Bm25Params::default(), 10)?;
//! let keys: Vec<&[u8]> = hits.iter().map(|hit| hit.key()).collect();
//! assert_eq!(keys, [&b"d"[..], b"a"]);
//!
//! // Merging drops "b"; the result ranks the same documents.
//! let merged = merge(&views)?;
//! let merged = Segment::open(&merged)?;
//! assert_eq!(merged.doc_count(), 3);
//! assert_eq!(merged.docid(b"b")?, None);
//! # Ok::<(), Box<dyn core::error::Error>>(())
//! ```
//!
//! Library code never panics: a damaged image is a [`CorruptSegment`] at the read that meets it.
//! The crate is `no_std` + `alloc`.

#![no_std]

extern crate alloc;

// Layers, each using only those before it: `field`; then `bytes`, `error` and `blocks::key`; then
// `blocks::front` and `source`; then `postings` (with `postings::positions`); then `layout`; then
// `write::build`; then `read`; then `search` (with `search::phrase`); then `write` and
// `write::merge`.
mod blocks;
mod bytes;
mod error;
mod field;
mod layout;
mod postings;
mod read;
mod search;
mod source;
mod write;

pub use blocks::Key;
pub use error::{BuildError, CorruptSegment, MergeError, SpoolError};
pub use field::{
    Analyzer, DuplicateField, FieldId, FieldSpec, Frequencies, LengthNorms, Positions, Schema,
};
pub use postings::{DeletedDocs, Deletions, ListReader, PositionLists};
pub use read::{FieldStats, Segment, TermPostings};
pub use search::{
    Edits, Expansions, FieldPart, Found, Fuzzy, LiveDocs, Matched, Phrase, PhraseError,
    PhraseQuery, Run, Share, Term, View, Word, WordQuery, best_in_runs, search, search_fields,
    search_phrase, search_words, terms_matching,
};
pub use source::{Source, Spool, Stream};
pub use write::merge::{Merge, Progress, merge};

pub use write::{Document, SegmentWriter};
