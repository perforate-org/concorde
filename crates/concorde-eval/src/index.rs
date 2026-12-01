//! The reference engine: an in-memory inverted index over `concorde-index` posting lists,
//! ranked by its block-max top-k driver.
//!
//! It is what a store built on `concorde-index` does on its query path, minus storage: analyze
//! the query, look each distinct unit up, open its list, derive block bounds from the stored
//! per-block maxima and the term's plan, and run [`topk_disjunctive`]. Analysis and scoring are
//! parameters, so one corpus compares analyzers or scorings with everything else equal.

use crate::analyzer::Analyzer;
use crate::dataset::Document;
use crate::error::EvalError;
use crate::retriever::{Footprint, Retriever};
use crate::scoring::{CollectionStats, Scoring};
use concorde_index::{
    FreqVarintReader, QueryList, TfScorer, docid_block, encode_freq_varint, topk_disjunctive,
};
use std::collections::{BTreeSet, HashMap};

/// One term's stored list.
#[derive(Debug)]
struct TermList {
    /// Documents holding the term.
    document_frequency: u32,
    /// `encode_freq_varint` bytes; each posting's byte is the scoring's posting value.
    postings: Vec<u8>,
    /// The largest stored byte per docid block.
    block_max: Vec<u8>,
}

/// An in-memory index of `concorde-index` lists, analyzed by `A` and scored by `S`.
#[derive(Debug)]
pub struct ConcordeIndex<A, S> {
    analyzer: A,
    scoring: S,
    terms: HashMap<String, TermList>,
    stats: CollectionStats,
}

/// Postings of one term while the corpus is read: `(docid, tf)` ascending.
type Pending = HashMap<String, Vec<(u32, u32)>>;

/// Counts every document's units; returns the postings and each document's length.
fn invert(
    analyzer: &impl Analyzer,
    documents: &[Document],
) -> Result<(Pending, Vec<u32>), EvalError> {
    let mut pending: Pending = HashMap::new();
    let mut lengths = Vec::with_capacity(documents.len());
    for (document, docid) in documents.iter().zip(0_u32..) {
        let units = analyzer.analyze(document.text());
        lengths.push(u32::try_from(units.len()).map_err(|_| too_large("document"))?);
        let mut counts: HashMap<String, u32> = HashMap::new();
        for unit in units {
            let count = counts.entry(unit).or_insert(0);
            *count = count.saturating_add(1);
        }
        for (unit, tf) in counts {
            pending.entry(unit).or_default().push((docid, tf));
        }
    }
    Ok((pending, lengths))
}

fn too_large(what: &str) -> EvalError {
    EvalError::Engine(format!("{what} exceeds u32 units"))
}

impl<A: Analyzer, S: Scoring> Retriever for ConcordeIndex<A, S> {
    fn name(&self) -> String {
        format!("concorde/{}/{}", self.analyzer.name(), self.scoring.name())
    }

    fn index(&mut self, documents: &[Document]) -> Result<(), EvalError> {
        let (pending, lengths) = invert(&self.analyzer, documents)?;
        self.stats = CollectionStats::of_lengths(&lengths);
        self.terms = pending
            .into_iter()
            .map(|(unit, mut postings)| {
                postings.sort_unstable();
                let list = self.encode(&postings, &lengths)?;
                Ok((unit, list))
            })
            .collect::<Result<_, EvalError>>()?;
        Ok(())
    }

    fn search(&self, query: &str, k: usize) -> Result<Vec<u32>, EvalError> {
        let mut seen = BTreeSet::new();
        let mut opened = Vec::new();
        for unit in self.analyzer.analyze(query) {
            if !seen.insert(unit.clone()) {
                continue;
            }
            let Some(list) = self.terms.get(&unit) else {
                continue;
            };
            let plan = self.scoring.term_plan(list.document_frequency, &self.stats);
            let bounds: Vec<u32> = list.block_max.iter().map(|&max| plan.bound(max)).collect();
            opened.push((list, plan, bounds));
        }
        let mut lists = Vec::with_capacity(opened.len());
        for (list, plan, bounds) in &opened {
            let reader = FreqVarintReader::new(&list.postings).map_err(engine)?;
            lists.push(QueryList::new(
                reader,
                TfScorer::new(plan.weight(), plan.parts(), bounds),
            ));
        }
        Ok(topk_disjunctive(&mut lists, k)
            .map_err(engine)?
            .into_iter()
            .map(concorde_index::Hit::docid)
            .collect())
    }

    fn footprint(&self) -> Footprint {
        let (mut postings, mut postings_bytes, mut dictionary_bytes, mut other_bytes) =
            (0_u64, 0_u64, 0_u64, 0_u64);
        for (unit, list) in &self.terms {
            postings = postings.saturating_add(u64::from(list.document_frequency));
            postings_bytes = postings_bytes.saturating_add(bytes(list.postings.len()));
            // The unit, plus a 4-byte document frequency an on-disk dictionary would keep.
            dictionary_bytes = dictionary_bytes.saturating_add(bytes(unit.len()).saturating_add(4));
            other_bytes = other_bytes.saturating_add(bytes(list.block_max.len()));
        }
        Footprint::new(bytes(self.terms.len()), postings)
            .with_postings_bytes(postings_bytes)
            .with_dictionary_bytes(dictionary_bytes)
            .with_other_bytes(other_bytes)
    }
}

impl<A: Analyzer, S: Scoring> ConcordeIndex<A, S> {
    /// An empty index.
    #[must_use]
    pub fn new(analyzer: A, scoring: S) -> Self {
        Self {
            analyzer,
            scoring,
            terms: HashMap::new(),
            stats: CollectionStats::default(),
        }
    }

    /// Encodes one term's ascending `(docid, tf)` postings with the scoring's posting values.
    fn encode(&self, postings: &[(u32, u32)], lengths: &[u32]) -> Result<TermList, EvalError> {
        let mut docids = Vec::with_capacity(postings.len());
        let mut values = Vec::with_capacity(postings.len());
        let mut block_max: Vec<u8> = Vec::new();
        for &(docid, tf) in postings {
            let length = lengths
                .get(usize::try_from(docid).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0);
            let value = self.scoring.posting_value(tf, length, &self.stats);
            let block = docid_block(docid);
            if block_max.len() <= block {
                block_max.resize(block.saturating_add(1), 0);
            }
            if let Some(max) = block_max.get_mut(block) {
                *max = (*max).max(value);
            }
            docids.push(docid);
            values.push(u32::from(value));
        }
        Ok(TermList {
            document_frequency: u32::try_from(postings.len()).map_err(|_| too_large("term"))?,
            postings: encode_freq_varint(&docids, &values).map_err(engine)?,
            block_max,
        })
    }
}

fn engine(error: impl std::fmt::Display) -> EvalError {
    EvalError::Engine(error.to_string())
}

fn bytes(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::SimpleAnalyzer;
    use crate::scoring::{Bm25, TfSum};

    fn docs(texts: &[&str]) -> Vec<Document> {
        texts
            .iter()
            .enumerate()
            .map(|(i, text)| Document::new(i.to_string(), (*text).to_owned()))
            .collect()
    }

    #[test]
    fn tf_sum_ranks_by_matched_occurrences() {
        let mut index = ConcordeIndex::new(SimpleAnalyzer::new(), TfSum::new());
        index
            .index(&docs(&["rust rust db", "rust", "python", "db db db"]))
            .unwrap();
        // doc 0: (1+2)+(1+1) = 5, doc 3: 1+3 = 4, doc 1: 1+1 = 2.
        assert_eq!(index.search("rust db", 10).unwrap(), [0, 3, 1]);
        assert_eq!(index.search("haskell", 10).unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn bm25_prefers_the_rare_term() {
        let corpus = docs(&["common rare", "common", "common", "common common common"]);
        let mut index = ConcordeIndex::new(SimpleAnalyzer::new(), Bm25::default());
        index.index(&corpus).unwrap();
        assert_eq!(index.search("common rare", 1).unwrap(), [0]);
        assert_eq!(index.stats.documents(), 4);
        assert!((index.stats.mean_length() - 7.0 / 4.0).abs() < 1e-9);
    }

    #[test]
    fn footprint_counts_terms_and_postings() {
        let mut index = ConcordeIndex::new(SimpleAnalyzer::new(), TfSum::new());
        index.index(&docs(&["a b", "b c"])).unwrap();
        let footprint = index.footprint();
        assert_eq!((footprint.terms(), footprint.postings()), (3, 4));
        assert!(footprint.postings_bytes() > 0);
        assert_eq!(footprint.dictionary_bytes(), 3 + 3 * 4);
    }
}
