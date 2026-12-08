//! Retrieval-quality and performance harness for full-text search.
//!
//! The harness answers two questions about a search engine on a set of judged datasets: how good
//! is its ranking (nDCG@10, Recall@100, MRR@10) and what does it cost (build time, query latency
//! percentiles, index footprint). It assumes no document distribution: a run spans every dataset
//! it is given, short and long, English and Japanese, and reports each one separately so a
//! change that helps one kind of corpus and hurts another shows up as such.
//!
//! The pieces are independent and meet at three traits:
//!
//! - [`Retriever`]: an engine under test. It indexes a [`Dataset`]'s documents and answers a
//!   query with document ordinals, best first. [`ConcordeIndex`] is the reference engine; Gleaph
//!   and Oleaph wrap their own stores in the same trait. [`RankIndex`] ranks with
//!   `concorde-rank`'s BM25 (a norm byte per document, impacts per term).
//! - [`Analyzer`]: text to indexable units. [`SimpleAnalyzer`] is a dependency-free stand-in;
//!   [`MorphAnalyzer`] is Gleaph's dictionary analysis, emitting the forms an [`Emission`]
//!   names and optionally [`CjkBigrams`]; an engine with its own analyzer plugs it in instead.
//! - [`Scoring`]: how [`ConcordeIndex`] turns term statistics into the integer contributions the
//!   `concorde-index` top-k driver sums. [`TfSum`] is the scoring Gleaph ships today,
//!   [`Bm25`] quantized BM25 impacts.
//!
//! [`evaluate`] runs one retriever over one dataset and returns a [`RunReport`]; [`Report`]
//! collects runs and renders them as a Markdown table or JSON.
//!
//! ```
//! use concorde_eval::{ConcordeIndex, Dataset, RunConfig, SimpleAnalyzer, TfSum, evaluate};
//!
//! let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mini");
//! let dataset = Dataset::load_beir(dir, "test")?;
//! let mut engine = ConcordeIndex::new(SimpleAnalyzer::new(), TfSum::new());
//! let run = evaluate(&dataset, &mut engine, &RunConfig::default())?;
//! assert!(run.quality().ndcg_at_10() > 0.0);
//! # Ok::<(), concorde_eval::EvalError>(())
//! ```

// An evaluation harness runs on a host: it reads files, keeps clocks and averages ratios. The
// workspace's `no_std` and integer-only rules guard `concorde-index`, whose code ships into
// canisters; here they would only turn every metric into a lint exception.
#![expect(
    clippy::std_instead_of_core,
    clippy::std_instead_of_alloc,
    reason = "a host-side tool: std is the platform"
)]
#![expect(
    clippy::float_arithmetic,
    reason = "ranking metrics and BM25 are defined over reals"
)]

// Layers, each using only those before it: `error`; then `dataset`, `analyzer`, `metrics`;
// then `retriever` and `scoring`; then `inverted`; then `index` and `rank`; then `segment`;
// then `run` and `report`.
mod analyzer;
mod dataset;
mod error;
mod index;
mod inverted;
mod metrics;
mod rank;
mod report;
mod retriever;
mod run;
mod scoring;
mod segment;

pub use analyzer::{
    Analyzer, CjkBigrams, Diacritics, Elision, Forms, Han, Hangul, Language, Lemmas, MorphAnalyzer,
    ScriptDictionary, SimpleAnalyzer, Stemming, StopWords, SyllableBigrams, Thai, WordAnalyzer,
    WordOptions,
};
pub use dataset::{Dataset, Document, JudgedQuery, Perturbation};
pub use error::EvalError;
pub use index::ConcordeIndex;
pub use metrics::Quality;
pub use morph_dict::Emission;
pub use rank::RankIndex;
pub use report::Report;
pub use retriever::{Footprint, Retriever};
pub use run::{Latency, RunConfig, RunReport, evaluate};
pub use scoring::{Bm25, CollectionStats, Scoring, TermPlan, TfSum};
pub use segment::{Expansion, SegmentIndex};
