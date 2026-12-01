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
use concorde_index::{FreqVarintReader, QueryList, encode_freq_varint, topk_disjunctive};
use concorde_rank::{Bm25, Bm25Params, CollectionStats, FieldNorm, Impacts, ImpactsBuf, Norms};
use std::collections::HashMap;

/// One term's stored list.
#[derive(Debug)]
struct RankList {
    /// Documents holding the term.
    document_frequency: u32,
    /// `encode_freq_varint` bytes with raw term frequencies.
    postings: Vec<u8>,
    /// The term's `ImpactsBuf` bytes.
    impacts: Vec<u8>,
}

/// An in-memory index ranked by `concorde-rank`'s BM25, analyzed by `A`.
#[derive(Debug)]
pub struct RankIndex<A> {
    analyzer: A,
    params: Bm25Params,
    terms: HashMap<String, RankList>,
    norms: Vec<u8>,
    stats: CollectionStats,
}

impl<A: Analyzer> RankIndex<A> {
    /// An empty index ranking with `params`.
    #[must_use]
    pub fn new(analyzer: A, params: Bm25Params) -> Self {
        Self {
            analyzer,
            params,
            terms: HashMap::new(),
            norms: Vec::new(),
            stats: CollectionStats::default(),
        }
    }

    /// Encodes one term's ascending `(docid, tf)` postings and their impacts.
    fn encode(&self, postings: &[(u32, u32)]) -> Result<RankList, EvalError> {
        let mut impacts = ImpactsBuf::new();
        let (docids, tfs): (Vec<u32>, Vec<u32>) = postings.iter().copied().unzip();
        for &(docid, tf) in postings {
            let norm = usize::try_from(docid)
                .ok()
                .and_then(|at| self.norms.get(at))
                .map_or(FieldNorm::LONGEST, |&byte| FieldNorm::from_byte(byte));
            impacts.record(docid, u8::try_from(tf).unwrap_or(u8::MAX), norm);
        }
        Ok(RankList {
            document_frequency: u32::try_from(postings.len()).map_err(|_| too_large("term"))?,
            postings: encode_freq_varint(&docids, &tfs).map_err(engine)?,
            impacts: impacts.as_bytes().to_vec(),
        })
    }
}

impl<A: Analyzer> Retriever for RankIndex<A> {
    fn name(&self) -> String {
        format!(
            "concorde/{}/rank-bm25(k1={},b={})",
            self.analyzer.name(),
            thousandths(self.params.k1().thousandths()),
            thousandths(self.params.b().thousandths()),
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
            .map(|(unit, postings)| Ok((unit, self.encode(&postings)?)))
            .collect::<Result<_, EvalError>>()?;
        Ok(())
    }

    fn search(&self, query: &str, k: usize) -> Result<Vec<u32>, EvalError> {
        // Per query, as a live store would: the statistics may have moved since the last one.
        let bm25 = Bm25::new(self.params, self.stats);
        let mut lists = Vec::new();
        for unit in distinct_units(&self.analyzer, query) {
            let Some(list) = self.terms.get(&unit) else {
                continue;
            };
            let impacts = Impacts::new(&list.impacts).map_err(engine)?;
            let term = bm25.term(
                u64::from(list.document_frequency),
                Norms::new(&self.norms),
                impacts,
            );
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
                    list.impacts.len(),
                )
            }),
            self.norms.len(),
        )
    }
}

/// A parameter in thousandths as a decimal, for names.
fn thousandths(value: u32) -> String {
    let (whole, fraction) = (
        value.checked_div(1000).unwrap_or(0),
        value.checked_rem(1000).unwrap_or(0),
    );
    format!("{whole}.{fraction:03}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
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
        let mut index = RankIndex::new(SimpleAnalyzer::new(), Bm25Params::default());
        index.index(&corpus).unwrap();
        assert_eq!(index.search("common rare", 2).unwrap(), [0, 3]);
        assert_eq!(index.search("absent", 2).unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn names_its_parameters_and_counts_norms() {
        let mut index = RankIndex::new(SimpleAnalyzer::new(), Bm25Params::default());
        assert_eq!(index.name(), "concorde/simple/rank-bm25(k1=1.2,b=0.75)");
        index.index(&docs(&["a b", "b"])).unwrap();
        let footprint = index.footprint();
        assert_eq!((footprint.terms(), footprint.postings()), (2, 3));
        assert!(footprint.other_bytes() >= 2);
    }
}
