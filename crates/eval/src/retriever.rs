//! The engine under test.

use crate::dataset::Document;
use crate::error::EvalError;
use serde::Serialize;

/// A search engine the harness can evaluate.
///
/// The harness hands it a corpus once, then asks queries. Documents are named by ordinal (their
/// index in the slice given to [`index`](Self::index)), so an engine with its own key space maps
/// ordinals to keys and back. A retriever is indexed once; [`evaluate`](crate::evaluate) builds
/// a fresh one per dataset.
pub trait Retriever {
    /// A short name for reports, including whatever distinguishes this configuration (analyzer,
    /// scoring).
    fn name(&self) -> String;

    /// Indexes `documents`.
    ///
    /// # Errors
    ///
    /// [`EvalError::Engine`] when the engine fails.
    fn index(&mut self, documents: &[Document]) -> Result<(), EvalError>;

    /// Up to `k` document ordinals for `query`, best first.
    ///
    /// # Errors
    ///
    /// [`EvalError::Engine`] when the engine fails.
    fn search(&self, query: &str, k: usize) -> Result<Vec<u32>, EvalError>;

    /// What the index occupies, as far as the engine can tell.
    fn footprint(&self) -> Footprint;
}

/// The bytes an index occupies, split by what they hold. Engines report what they can measure
/// and leave the rest zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[non_exhaustive]
pub struct Footprint {
    terms: u64,
    postings: u64,
    postings_bytes: u64,
    dictionary_bytes: u64,
    other_bytes: u64,
}

impl Footprint {
    /// A footprint of `terms` distinct terms holding `postings` postings.
    #[must_use]
    pub const fn new(terms: u64, postings: u64) -> Self {
        Self {
            terms,
            postings,
            postings_bytes: 0,
            dictionary_bytes: 0,
            other_bytes: 0,
        }
    }

    /// With `bytes` of encoded posting lists.
    #[must_use]
    pub const fn with_postings_bytes(self, bytes: u64) -> Self {
        Self {
            postings_bytes: bytes,
            ..self
        }
    }

    /// With `bytes` of term dictionary.
    #[must_use]
    pub const fn with_dictionary_bytes(self, bytes: u64) -> Self {
        Self {
            dictionary_bytes: bytes,
            ..self
        }
    }

    /// With `bytes` of everything else (block-max tables, document maps, statistics).
    #[must_use]
    pub const fn with_other_bytes(self, bytes: u64) -> Self {
        Self {
            other_bytes: bytes,
            ..self
        }
    }

    /// Distinct terms.
    #[must_use]
    pub const fn terms(&self) -> u64 {
        self.terms
    }

    /// Postings over all terms.
    #[must_use]
    pub const fn postings(&self) -> u64 {
        self.postings
    }

    /// Bytes of encoded posting lists.
    #[must_use]
    pub const fn postings_bytes(&self) -> u64 {
        self.postings_bytes
    }

    /// Bytes of term dictionary.
    #[must_use]
    pub const fn dictionary_bytes(&self) -> u64 {
        self.dictionary_bytes
    }

    /// Bytes of everything else.
    #[must_use]
    pub const fn other_bytes(&self) -> u64 {
        self.other_bytes
    }

    /// Every byte counted.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.postings_bytes
            .saturating_add(self.dictionary_bytes)
            .saturating_add(self.other_bytes)
    }
}
