//! An engine ranked by `concorde-rank`'s BM25: what a store does when it keeps a length norm
//! per document and an impact table per term, as `concorde-rank` asks.
//!
//! Where [`ConcordeIndex`](crate::ConcordeIndex) with [`Bm25`](crate::Bm25) bakes each posting's
//! length normalization into its stored byte, this engine stores raw term frequencies, one
//! [`FieldNorm`] byte per document and per-block `(max tf, min norm)` impacts per term, and
//! normalizes at query time with the statistics of that moment. Running both on one corpus
//! prices the difference: quality, latency and bytes.

use crate::analyzer::Analyzer;
use crate::dataset::Document;
use crate::error::EvalError;
use crate::inverted::{distinct_units, engine, footprint, invert, too_large};
use crate::retriever::{Footprint, Retriever};
use crate::scoring::saturating_from_real;
use concorde_index::{FreqVarintReader, QueryList, encode_freq_varint, topk_disjunctive};
use concorde_rank::{B, Bm25, Bm25Params, CollectionStats, FieldNorm, ImpactsBuf, K1, Norms};
use std::collections::HashMap;

/// One term's stored list.
#[derive(Debug)]
struct RankList {
    /// Documents holding the term.
    document_frequency: u32,
    /// `encode_freq_varint` bytes with raw term frequencies.
    postings: Vec<u8>,
    /// Per-block `(max tf, min norm)`.
    impacts: ImpactsBuf,
}

/// An in-memory index ranked by `concorde-rank`'s BM25, analyzed by `A`.
#[derive(Debug)]
pub struct RankIndex<A> {
    analyzer: A,
    params: Bm25Params,
    /// `(k1, b)` as given, for the name.
    given: (f64, f64),
    terms: HashMap<String, RankList>,
    norms: Vec<u8>,
    stats: CollectionStats,
}

impl<A: Analyzer> RankIndex<A> {
    /// An empty index ranking with saturation `k1` and length normalization `b`, kept to
    /// thousandths as `concorde-rank` stores them.
    ///
    /// # Errors
    ///
    /// [`EvalError::Engine`] when `b` is outside `0..=1`.
    pub fn new(analyzer: A, k1: f64, b: f64) -> Result<Self, EvalError> {
        let b_param = B::from_thousandths(thousandths(b))
            .ok_or_else(|| EvalError::Engine(format!("b = {b} is outside 0..=1")))?;
        Ok(Self {
            analyzer,
            params: Bm25Params::new(K1::from_thousandths(thousandths(k1)), b_param),
            given: (k1, b),
            terms: HashMap::new(),
            norms: Vec::new(),
            stats: CollectionStats::default(),
        })
    }
}

/// Encodes one term's ascending `(docid, tf)` postings and their impacts; `lengths` are the
/// documents' lengths by docid.
fn encode(postings: &[(u32, u32)], lengths: &[u32]) -> Result<RankList, EvalError> {
    let mut impacts = ImpactsBuf::new();
    let (docids, tfs): (Vec<u32>, Vec<u32>) = postings.iter().copied().unzip();
    for (position, &(docid, tf)) in (0u32..).zip(postings) {
        let length = usize::try_from(docid)
            .ok()
            .and_then(|at| lengths.get(at))
            .copied()
            .unwrap_or(u32::MAX);
        impacts.record(
            position,
            u8::try_from(tf).unwrap_or(u8::MAX),
            FieldNorm::from_len(length),
        );
    }
    Ok(RankList {
        document_frequency: u32::try_from(postings.len()).map_err(|_| too_large("term"))?,
        postings: encode_freq_varint(&docids, &tfs).map_err(engine)?,
        impacts,
    })
}

impl<A: Analyzer> Retriever for RankIndex<A> {
    fn name(&self) -> String {
        format!(
            "concorde/{}/rank-bm25(k1={},b={})",
            self.analyzer.name(),
            self.given.0,
            self.given.1,
        )
    }

    fn index(&mut self, documents: &[Document]) -> Result<(), EvalError> {
        let (pending, lengths) = invert(&self.analyzer, documents)?;
        let mut stats = CollectionStats::default();
        self.norms = lengths
            .iter()
            .map(|&length| {
                stats.add_doc(length);
                FieldNorm::from_len(length).to_byte()
            })
            .collect();
        self.stats = stats;
        self.terms = pending
            .into_iter()
            .map(|(unit, postings)| Ok((unit, encode(&postings, &lengths)?)))
            .collect::<Result<_, EvalError>>()?;
        Ok(())
    }

    fn search(&self, query: &str, k: usize) -> Result<Vec<u32>, EvalError> {
        // Per query, as a live store would: the statistics may have moved since the last one.
        let bm25 = Bm25::new(self.params, self.stats);
        let mut lists = Vec::new();
        for unit in distinct_units(&self.analyzer, query)? {
            let Some(list) = self.terms.get(&unit) else {
                continue;
            };
            // As `concorde-segment` builds it: the weight, then the scorer of one list.
            let weight = bm25.weight(u64::from(list.document_frequency));
            let term = bm25.scorer(weight, Norms::new(&self.norms), list.impacts.impacts());
            let reader = FreqVarintReader::new(&list.postings).map_err(engine)?;
            lists.push(QueryList::new(reader, term));
        }
        Ok(topk_disjunctive(&mut lists, k)
            .map_err(engine)?
            .into_iter()
            .map(concorde_index::Hit::docid)
            .collect())
    }

    fn footprint(&self) -> Footprint {
        footprint(
            self.terms.iter().map(|(unit, list)| {
                (
                    unit.as_str(),
                    list.document_frequency,
                    list.postings.len(),
                    list.impacts.as_bytes().len(),
                )
            }),
            self.norms.len(),
        )
    }
}

/// A real parameter in thousandths, rounded; negative values and NaN are zero.
pub(crate) fn thousandths(x: f64) -> u32 {
    saturating_from_real((x * 1000.0).round())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::SimpleAnalyzer;
    use crate::inverted::docs;

    #[test]
    fn prefers_the_rare_term_and_the_short_document() {
        let corpus = docs(&[
            "common rare",
            "common",
            "common",
            "rare common filler filler filler filler filler filler",
        ]);
        let mut index = RankIndex::new(SimpleAnalyzer::new(), 1.2, 0.75).unwrap();
        index.index(&corpus).unwrap();
        assert_eq!(index.search("common rare", 2).unwrap(), [0, 3]);
        assert_eq!(index.search("absent", 2).unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn names_its_parameters_and_counts_norms() {
        let mut index = RankIndex::new(SimpleAnalyzer::new(), 1.2, 0.75).unwrap();
        assert_eq!(index.name(), "concorde/simple/rank-bm25(k1=1.2,b=0.75)");
        index.index(&docs(&["a b", "b"])).unwrap();
        let footprint = index.footprint();
        assert_eq!((footprint.terms(), footprint.postings()), (2, 3));
        assert!(footprint.other_bytes() >= 2);
    }
}
