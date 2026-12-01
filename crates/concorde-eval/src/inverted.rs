//! What every in-memory engine here shares: inverting a corpus into per-term postings, and
//! adding up what the result occupies.

use crate::analyzer::Analyzer;
use crate::dataset::Document;
use crate::error::EvalError;
use crate::retriever::Footprint;
use std::collections::{BTreeSet, HashMap};

/// Postings of each unit: `(docid, tf)` with docids ascending.
pub(crate) type Postings = HashMap<String, Vec<(u32, u32)>>;

/// Analyzes and counts every document (docids are ordinals); returns each unit's postings and
/// each document's length in units. Documents are read in docid order, so every list ascends.
pub(crate) fn invert(
    analyzer: &impl Analyzer,
    documents: &[Document],
) -> Result<(Postings, Vec<u32>), EvalError> {
    let mut postings = Postings::new();
    let mut lengths = Vec::with_capacity(documents.len());
    for (document, docid) in documents.iter().zip(0_u32..) {
        let units = analyzer.analyze(document.text())?;
        lengths.push(u32::try_from(units.len()).map_err(|_| too_large("document"))?);
        let mut counts: HashMap<String, u32> = HashMap::new();
        for unit in units {
            let count = counts.entry(unit).or_insert(0);
            *count = count.saturating_add(1);
        }
        for (unit, tf) in counts {
            postings.entry(unit).or_default().push((docid, tf));
        }
    }
    Ok((postings, lengths))
}

/// One stored term as [`footprint`] counts it: `(unit, postings, encoded bytes, side-table
/// bytes)`.
pub(crate) type TermSize<'a> = (&'a str, u32, usize, usize);

/// The footprint of `terms` plus `document_bytes` of per-document data.
pub(crate) fn footprint<'a>(
    terms: impl ExactSizeIterator<Item = TermSize<'a>>,
    document_bytes: usize,
) -> Footprint {
    let count = bytes(terms.len());
    let (mut postings, mut postings_bytes, mut dictionary_bytes, mut other_bytes) =
        (0_u64, 0_u64, 0_u64, bytes(document_bytes));
    for (unit, count, encoded, side) in terms {
        postings = postings.saturating_add(u64::from(count));
        postings_bytes = postings_bytes.saturating_add(bytes(encoded));
        // The unit, plus a 4-byte document frequency an on-disk dictionary would keep.
        dictionary_bytes = dictionary_bytes.saturating_add(bytes(unit.len()).saturating_add(4));
        other_bytes = other_bytes.saturating_add(bytes(side));
    }
    Footprint::new(count, postings)
        .with_postings_bytes(postings_bytes)
        .with_dictionary_bytes(dictionary_bytes)
        .with_other_bytes(other_bytes)
}

pub(crate) fn too_large(what: &str) -> EvalError {
    EvalError::Engine(format!("{what} exceeds u32 units"))
}

pub(crate) fn engine(error: impl std::fmt::Display) -> EvalError {
    EvalError::Engine(error.to_string())
}

fn bytes(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// The distinct units of `query`, in first-occurrence order: a repeated query term counts once.
pub(crate) fn distinct_units(
    analyzer: &impl Analyzer,
    query: &str,
) -> Result<Vec<String>, EvalError> {
    let mut seen = BTreeSet::new();
    Ok(analyzer
        .analyze(query)?
        .into_iter()
        .filter(|unit| seen.insert(unit.clone()))
        .collect())
}

/// Documents with ordinal ids for unit tests.
#[cfg(test)]
pub(crate) fn docs(texts: &[&str]) -> Vec<Document> {
    texts
        .iter()
        .enumerate()
        .map(|(i, text)| Document::new(i.to_string(), (*text).to_owned()))
        .collect()
}
