//! `concorde-segment` itself: one segment image of the corpus, searched with `search_words`, so
//! that prefix and fuzzy words are evaluated as the store runs them.
//!
//! [`Expansion`] says what a query's words become: each as written, each within a few edits of
//! itself ([`Expansion::Fuzzy`], edits by length as Elasticsearch's `AUTO`: none up to two
//! letters, one up to five, two beyond), or the last one a prefix ([`Expansion::Prefix`]).

use crate::analyzer::Analyzer;
use crate::dataset::Document;
use crate::error::EvalError;
use crate::inverted::{distinct_units, engine};
use crate::retriever::{Footprint, Retriever};
use concorde_rank::{B, Bm25Params, K1};
use concorde_segment::{
    DeletedDocs, Edits, FieldId, FieldSpec, Fuzzy, Schema, Segment, SegmentWriter, Share, View,
    Word, WordQuery, search_words,
};

/// How common a query's stop word ([`Analyzer::stop_units`]) may be and still count: not at
/// all, so it counts only when nothing else remains.
const STOP_WORDS: Share = Share::percent(0);

/// The one field.
const BODY: FieldId = FieldId::new(0);

/// What a query's words become.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Expansion {
    /// Each word as written.
    Exact,
    /// Each word within its `AUTO` edits.
    Fuzzy,
    /// The last word a prefix, the others as written.
    Prefix,
}

impl Expansion {
    /// The name's suffix.
    const fn suffix(self) -> &'static str {
        match self {
            Self::Exact => "",
            Self::Fuzzy => "+fuzzy",
            Self::Prefix => "+prefix",
        }
    }
}

/// A corpus as one `concorde-segment` image, analyzed by `A`.
#[derive(Debug)]
pub struct SegmentIndex<A> {
    analyzer: A,
    params: Bm25Params,
    /// `(k1, b)` as given, for the name.
    given: (f64, f64),
    expansion: Expansion,
    segment: Option<Segment<Vec<u8>>>,
    /// Bytes of the image.
    image_bytes: u64,
}

impl<A: Analyzer> SegmentIndex<A> {
    /// An empty index ranking with saturation `k1` and length normalization `b`, its query
    /// words becoming what `expansion` says.
    ///
    /// # Errors
    ///
    /// [`EvalError::Engine`] when `b` is outside `0..=1`.
    pub fn new(analyzer: A, (k1, b): (f64, f64), expansion: Expansion) -> Result<Self, EvalError> {
        let b_param = B::from_thousandths(crate::rank::thousandths(b))
            .ok_or_else(|| EvalError::Engine(format!("b = {b} is outside 0..=1")))?;
        Ok(Self {
            analyzer,
            params: Bm25Params::new(K1::from_thousandths(crate::rank::thousandths(k1)), b_param),
            given: (k1, b),
            expansion,
            segment: None,
            image_bytes: 0,
        })
    }
}

/// The edits `AUTO` allows a word of `letters` letters, `None` for none.
const fn auto_edits(letters: usize) -> Option<Edits> {
    match letters {
        0..=2 => None,
        3..=5 => Some(Edits::One),
        _ => Some(Edits::Two),
    }
}

impl<A: Analyzer> Retriever for SegmentIndex<A> {
    fn name(&self) -> String {
        format!(
            "concorde/{}/segment{}(k1={},b={})",
            self.analyzer.name(),
            self.expansion.suffix(),
            self.given.0,
            self.given.1,
        )
    }

    fn index(&mut self, documents: &[Document]) -> Result<(), EvalError> {
        let schema = Schema::new([FieldSpec::new(BODY, concorde_segment::Analyzer::new(0, 0))])
            .map_err(engine)?;
        let mut writer = SegmentWriter::new(schema);
        for (ordinal, document) in (0u32..).zip(documents) {
            let mut doc = concorde_segment::Document::new(ordinal.to_be_bytes());
            doc.add(BODY, self.analyzer.analyze(document.text())?);
            writer.add(doc).map_err(engine)?;
        }
        let image = writer.finish().map_err(engine)?;
        self.image_bytes = u64::try_from(image.len()).unwrap_or(u64::MAX);
        self.segment = Some(Segment::open(image).map_err(engine)?);
        Ok(())
    }

    fn search(&self, query: &str, k: usize) -> Result<Vec<u32>, EvalError> {
        let Some(segment) = &self.segment else {
            return Ok(Vec::new());
        };
        let units = distinct_units(&self.analyzer, query)?;
        let last = self.analyzer.analyze(query)?.pop();
        let stops = self.analyzer.stop_units(query)?;
        let words = units.iter().map(|unit| match self.expansion {
            Expansion::Fuzzy => auto_edits(unit.chars().count())
                .map_or(Word::Exact(unit.as_bytes()), |edits| {
                    Word::Fuzzy(Fuzzy::new(unit, edits))
                }),
            Expansion::Prefix if last.as_ref() == Some(unit) => Word::Prefix(unit.as_bytes()),
            Expansion::Exact | Expansion::Prefix => stops
                .contains(unit)
                .then_some(STOP_WORDS)
                .or_else(|| self.analyzer.weakness(unit))
                .map_or(Word::Exact(unit.as_bytes()), |share| {
                    Word::Weak(unit.as_bytes(), share)
                }),
        });
        let none = DeletedDocs::new();
        let found = search_words(
            &[View::new(segment, &none)],
            BODY,
            &WordQuery::new(words),
            self.params,
            k,
        )
        .map_err(engine)?;
        Ok(found
            .iter()
            .filter_map(|hit| hit.key().try_into().ok().map(u32::from_be_bytes))
            .collect())
    }

    fn footprint(&self) -> Footprint {
        Footprint::new(0, 0).with_other_bytes(self.image_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyzer::SimpleAnalyzer;
    use crate::inverted::docs;

    fn index(expansion: Expansion) -> SegmentIndex<SimpleAnalyzer> {
        let mut index = SegmentIndex::new(SimpleAnalyzer::new(), (1.2, 0.75), expansion).unwrap();
        index
            .index(&docs(&[
                "graph database",
                "search engine",
                "databases of graphs",
            ]))
            .unwrap();
        index
    }

    #[test]
    fn words_expand_as_the_expansion_says() {
        assert_eq!(
            index(Expansion::Exact).search("grahp", 10).unwrap(),
            Vec::<u32>::new()
        );
        assert_eq!(index(Expansion::Fuzzy).search("grahp", 10).unwrap(), [0]);
        assert_eq!(index(Expansion::Fuzzy).search("serch", 10).unwrap(), [1]);
        assert_eq!(
            index(Expansion::Prefix).search("graph data", 10).unwrap(),
            [0, 2]
        );
        assert_eq!(
            index(Expansion::Prefix).search("data graph", 10).unwrap(),
            [0, 2]
        );
        assert_eq!(
            index(Expansion::Prefix).search("search eng", 10).unwrap(),
            [1]
        );
        assert_eq!(
            index(Expansion::Prefix).name(),
            "concorde/simple/segment+prefix(k1=1.2,b=0.75)"
        );
    }

    /// Weak stop words stay in the index: a query leaves them out beside other words, and
    /// counts them when nothing else remains.
    #[test]
    fn weak_stop_words_count_only_alone() {
        use crate::analyzer::{Language, StopWords, WordAnalyzer, WordOptions};
        let analyzer = WordAnalyzer::new(
            Language::new("en"),
            WordOptions::plain().with_stop_words(StopWords::Weak),
        );
        let mut index = SegmentIndex::new(analyzer, (1.2, 0.75), Expansion::Exact).unwrap();
        index
            .index(&docs(&["the who", "the graph", "a graph of the graphs"]))
            .unwrap();
        assert_eq!(index.search("the graph", 10).unwrap(), [1, 2]);
        assert_eq!(index.search("the who", 10).unwrap(), [0, 1, 2]);
    }
}
