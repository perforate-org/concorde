//! Phrase queries: the documents holding runs of terms at given distances from each other.
//!
//! A phrase is its units and the positions the analyzer gave them in the query; a document
//! holds it when the field holds every unit at those positions shifted by one same amount. Only
//! the differences between positions count, so a query analyzed like the documents matches
//! wherever it occurs. A [`PhraseQuery`] asks for every one of its phrases, and may carry other
//! terms that do not filter but add to the score: matches rank with BM25 over the query's
//! distinct terms that the document holds, as [`search`](super::search()) ranks a query of
//! those terms.
//!
//! Each segment is walked by intersecting the postings of the phrases' terms, rarest first; at
//! a document holding them all, the positions are read for that document alone, each phrase is
//! anchored on its unit with the fewest positions there, and the other terms' readers are moved
//! to the document to score it.

use super::{Ranked, View, collection, merged, params_for, term_postings, trim, with_keys};
use crate::error::CorruptSegment;
use crate::field::{FieldId, Positions};
use crate::postings::LiveReader;
use crate::postings::{ListReader, PositionLists};
use crate::read::{FieldStats, TermPostings};
use crate::search::{Found, Word, WordQuery};
use crate::source::Source;
use alloc::vec::Vec;
use concorde_index::{Posting, PostingReader, Scorer};
use concorde_rank::{Bm25, Bm25Params, Impacts, Norms, TermWeight};
use core::fmt;

/// A phrase: units, each at its position in the query.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Phrase {
    /// The distinct terms, in byte order.
    terms: Vec<Vec<u8>>,
    /// Each unit: its term (in `terms`) and its position from the phrase's first.
    units: Vec<(usize, u32)>,
}

impl Phrase {
    /// The phrase of `units`, each at its position: a query analyzed as
    /// [`Document::add_at`](crate::Document::add_at) analyzes documents. A unit repeated at one
    /// position counts once.
    pub fn new<T: AsRef<[u8]>>(units: impl IntoIterator<Item = (u32, T)>) -> Self {
        let mut raw: Vec<(u32, Vec<u8>)> = units
            .into_iter()
            .map(|(position, unit)| (position, unit.as_ref().to_vec()))
            .collect();
        let first = raw.iter().map(|(position, _)| *position).min().unwrap_or(0);
        let mut terms: Vec<Vec<u8>> = raw.iter().map(|(_, unit)| unit.clone()).collect();
        terms.sort_unstable();
        terms.dedup();
        raw.sort_unstable();
        raw.dedup();
        let units = raw
            .iter()
            .filter_map(|(position, unit)| {
                let term = terms.binary_search(unit).ok()?;
                Some((term, position.saturating_sub(first)))
            })
            .collect();
        Self { terms, units }
    }

    /// The phrase of `units` at consecutive positions.
    pub fn consecutive<T: AsRef<[u8]>>(units: impl IntoIterator<Item = T>) -> Self {
        Self::new((0u32..).zip(units))
    }

    /// Whether the phrase has no unit; an empty phrase matches nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.units.is_empty()
    }
}

/// What [`search_phrase`] looks for: phrases a match must hold, every one of them, and words
/// that add to a match's score without being required.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PhraseQuery {
    /// The distinct terms of the phrases, in byte order.
    terms: Vec<Vec<u8>>,
    /// The other words.
    others: WordQuery,
    /// Each phrase's units: its term (in `terms`) and its position from the phrase's first.
    phrases: Vec<Vec<(usize, u32)>>,
}

impl PhraseQuery {
    /// The query asking for every one of `phrases` (an empty one asks for nothing and is
    /// dropped), with `terms` adding to the score of the documents that hold them. A term of a
    /// phrase or listed twice counts once.
    pub fn new<T: AsRef<[u8]>>(
        phrases: impl IntoIterator<Item = Phrase>,
        terms: impl IntoIterator<Item = T>,
    ) -> Self {
        let terms: Vec<T> = terms.into_iter().collect();
        let words = WordQuery::new(terms.iter().map(|term| Word::Exact(term.as_ref())));
        Self::with_words(phrases, words)
    }

    /// [`Self::new`] with `words` adding to the score: a prefix or fuzzy word stands for the
    /// terms it expands to, as in [`search_words`](crate::search_words). An exact word that is
    /// a term of a phrase or listed twice counts once.
    #[must_use]
    pub fn with_words(phrases: impl IntoIterator<Item = Phrase>, words: WordQuery) -> Self {
        let phrases: Vec<Phrase> = phrases
            .into_iter()
            .filter(|phrase| !phrase.is_empty())
            .collect();
        let mut terms: Vec<Vec<u8>> = phrases
            .iter()
            .flat_map(|phrase| phrase.terms.iter().cloned())
            .collect();
        terms.sort_unstable();
        terms.dedup();
        let units = phrases
            .iter()
            .map(|phrase| {
                phrase
                    .units
                    .iter()
                    .filter_map(|&(term, offset)| {
                        let term = phrase.terms.get(term)?;
                        Some((terms.binary_search(term).ok()?, offset))
                    })
                    .collect()
            })
            .collect();
        Self {
            others: words.without_exact(&terms),
            terms,
            phrases: units,
        }
    }

    /// Whether the query asks for no phrase; such a query matches nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.phrases.is_empty()
    }
}

impl From<Phrase> for PhraseQuery {
    fn from(phrase: Phrase) -> Self {
        Self::new([phrase], core::iter::empty::<&[u8]>())
    }
}

/// Why a phrase query cannot run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PhraseError {
    /// A segment's field keeps no positions.
    NoPositions(FieldId),
    /// A segment is damaged.
    Corrupt(CorruptSegment),
}

impl fmt::Display for PhraseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPositions(field) => write!(f, "field {} keeps no positions", field.get()),
            Self::Corrupt(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for PhraseError {}

impl From<CorruptSegment> for PhraseError {
    fn from(error: CorruptSegment) -> Self {
        Self::Corrupt(error)
    }
}

impl From<concorde_index::CorruptPostings> for PhraseError {
    fn from(error: concorde_index::CorruptPostings) -> Self {
        Self::Corrupt(error.into())
    }
}

/// The `k` live documents of `views` holding every phrase of `query` in `field`, best first
/// (score descending, then key ascending), each scored with BM25 over the query's distinct
/// terms it holds.
///
/// # Errors
///
/// [`PhraseError::NoPositions`] when a segment has the field without positions, and
/// [`PhraseError::Corrupt`] when a dictionary block, posting list, positions or key block it
/// reads is damaged.
pub fn search_phrase<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    query: &PhraseQuery,
    params: Bm25Params,
    k: usize,
) -> Result<Vec<Found>, PhraseError> {
    let specs: Vec<_> = views
        .iter()
        .filter_map(|view| view.segment.field(field))
        .map(FieldStats::spec)
        .collect();
    if let Some(spec) = specs
        .iter()
        .find(|spec| spec.positions() == Positions::Omitted)
    {
        return Err(PhraseError::NoPositions(spec.id()));
    }
    let Some(&spec) = specs.first() else {
        return Ok(Vec::new());
    };
    if k == 0 {
        return Ok(Vec::new());
    }
    let stats = collection(views, field);
    let bm25 = Bm25::new(params_for(spec, params), stats);
    let terms: Vec<&[u8]> = query.terms.iter().map(Vec::as_slice).collect();
    let (mut found_terms, dfs) = term_postings(views, field, &terms)?;
    let mut weights: Vec<TermWeight> = dfs.into_iter().map(|df| bm25.weight(df)).collect();
    let (others, other_weights) =
        super::expand::resolve(views, field, &query.others, (&bm25, stats.docs()))?;
    for (found, other) in found_terms.iter_mut().zip(others) {
        found.extend(other);
    }
    weights.extend(other_weights);
    let mut ranked: Vec<Ranked> = Vec::new();
    for (at, (view, postings)) in views.iter().zip(&found_terms).enumerate() {
        let (required, optional) = postings.split_at(query.terms.len().min(postings.len()));
        // A segment lacking a phrase's term holds no match.
        let Some(required) = required
            .iter()
            .map(Option::as_ref)
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let scoring = Scoring {
            bm25: &bm25,
            weights: &weights,
        };
        let mut hits = Matcher::new(view, field, scoring, &required, optional)?.run(at, query)?;
        hits.sort_unstable_by_key(Ranked::order);
        ranked = merged(ranked, hits.into_iter());
        let _floor = trim(&mut ranked, k);
    }
    Ok(with_keys(views, &ranked, k)?)
}

/// One segment's walk: a reader, a scorer's table and the positions of each phrase term, and
/// a reader and a table for each other term the segment has.
struct Matcher<'q, 'p> {
    readers: Vec<LiveReader<'q, ListReader<'p>>>,
    positions: Vec<PositionLists<'p>>,
    tables: Vec<alloc::borrow::Cow<'p, [u8]>>,
    others: Vec<Other<'q, 'p>>,
    norms: &'q [u8],
    scoring: Scoring<'q>,
}

/// What scores a query's terms: BM25 and each term's weight, in query order.
#[derive(Clone, Copy)]
struct Scoring<'q> {
    bm25: &'q Bm25,
    weights: &'q [TermWeight],
}

/// A term outside the phrases: it scores the documents it is in, and filters nothing.
struct Other<'q, 'p> {
    /// `None` once the list has no docid left.
    reader: Option<LiveReader<'q, ListReader<'p>>>,
    table: alloc::borrow::Cow<'p, [u8]>,
    weight: TermWeight,
}

impl<'q, 'p> Matcher<'q, 'p> {
    /// `required` are the phrase terms' postings (in query order, all present), `optional`
    /// the other terms', `None` where the segment lacks one; `scoring` weighs both, in order.
    fn new<S: Source>(
        view: &'q View<'_, S>,
        field: FieldId,
        scoring: Scoring<'q>,
        required: &[&'p TermPostings<'p>],
        optional: &'p [Option<TermPostings<'p>>],
    ) -> Result<Self, PhraseError>
    where
        'q: 'p,
    {
        let norms = view.segment.norms(field);
        let mut readers = Vec::with_capacity(required.len());
        let mut positions = Vec::with_capacity(required.len());
        let mut tables = Vec::with_capacity(required.len());
        for term in required {
            readers.push(LiveReader::new(term.reader()?, view.deleted));
            positions.push(term.positions()?.ok_or(PhraseError::NoPositions(field))?);
            tables.push(term.impacts(norms)?);
        }
        let mut others = Vec::with_capacity(optional.len());
        let optional_weights = scoring.weights.get(required.len()..).unwrap_or(&[]);
        for (term, &weight) in optional.iter().zip(optional_weights) {
            let Some(term) = term else {
                continue;
            };
            others.push(Other {
                reader: Some(LiveReader::new(term.reader()?, view.deleted)),
                table: term.impacts(norms)?,
                weight,
            });
        }
        Ok(Self {
            readers,
            positions,
            tables,
            others,
            norms,
            scoring,
        })
    }

    /// Every live document holding each phrase of `query`, as hits of view `view`, in docid
    /// order.
    fn run(&mut self, view: usize, query: &PhraseQuery) -> Result<Vec<Ranked>, PhraseError> {
        // Rarest first: its docids lead the intersection.
        let mut order: Vec<usize> = (0..self.readers.len()).collect();
        order.sort_by_key(|&at| self.readers.get(at).map_or(0, PostingReader::len));
        let mut hits = Vec::new();
        let mut found: Vec<Vec<u32>> = alloc::vec![Vec::new(); self.readers.len()];
        let mut target = 0u32;
        while let Some(docid) = self.align(&order, target)? {
            self.read_positions(&mut found)?;
            if query.phrases.iter().all(|units| holds(units, &found)) {
                hits.push(Ranked {
                    score: self.score(docid)?,
                    view,
                    docid,
                });
            }
            let Some(next) = docid.checked_add(1) else {
                break;
            };
            target = next;
        }
        Ok(hits)
    }

    /// Moves every reader to the first docid from `target` on that all of them hold, taking
    /// them in `order`; `None` when one runs out first, or when there is no reader: a query
    /// without a phrase holds no docid.
    fn align(&mut self, order: &[usize], mut target: u32) -> Result<Option<u32>, PhraseError> {
        if order.is_empty() {
            return Ok(None);
        }
        // Readers known to stand at `target`, the last one moved included.
        let mut agreed = 0usize;
        for &at in order.iter().cycle() {
            if agreed >= order.len() {
                break;
            }
            let reader = self.readers.get_mut(at).ok_or(CorruptSegment::Order)?;
            let Some(docid) = reader.advance(target)? else {
                return Ok(None);
            };
            agreed = if docid > target {
                target = docid;
                1
            } else {
                agreed.saturating_add(1)
            };
        }
        Ok(Some(target))
    }

    /// Each term's positions in the document every reader stands at, into `found`.
    fn read_positions(&self, found: &mut [Vec<u32>]) -> Result<(), CorruptSegment> {
        for ((positions, reader), lists) in found.iter_mut().zip(&self.readers).zip(&self.positions)
        {
            lists.get(reader.pos(), positions)?;
        }
        Ok(())
    }

    /// The BM25 score of `docid`, where every phrase reader stands: each phrase term's, and
    /// each other term's that the document holds.
    fn score(&mut self, docid: u32) -> Result<u32, PhraseError> {
        let norms = Norms::new(self.norms);
        let mut score = 0u32;
        for ((reader, table), &weight) in self
            .readers
            .iter_mut()
            .zip(&self.tables)
            .zip(self.scoring.weights)
        {
            let tf = reader.tf()?.unwrap_or(1);
            let scorer = self.scoring.bm25.scorer(
                weight,
                norms,
                Impacts::new(table).map_err(CorruptSegment::from)?,
            );
            score = score.saturating_add(scorer.score(Posting::new(docid, tf)));
        }
        for other in &mut self.others {
            let Some(reader) = other.reader.as_mut() else {
                continue;
            };
            match reader.advance(docid)? {
                None => other.reader = None,
                Some(at) if at == docid => {
                    let tf = reader.tf()?.unwrap_or(1);
                    let scorer = self.scoring.bm25.scorer(
                        other.weight,
                        norms,
                        Impacts::new(&other.table).map_err(CorruptSegment::from)?,
                    );
                    score = score.saturating_add(scorer.score(Posting::new(docid, tf)));
                }
                Some(_) => {}
            }
        }
        Ok(score)
    }
}

/// Whether `positions` (by term, ascending) hold every unit of a phrase (each its term and
/// offset) shifted by one amount.
fn holds(units: &[(usize, u32)], positions: &[Vec<u32>]) -> bool {
    let at = |term: usize| positions.get(term).map_or(&[][..], Vec::as_slice);
    let Some(&(anchor, offset)) = units.iter().min_by_key(|(term, _)| at(*term).len()) else {
        return false;
    };
    at(anchor).iter().any(|&position| {
        position.checked_sub(offset).is_some_and(|start| {
            units.iter().all(|&(term, offset)| {
                start
                    .checked_add(offset)
                    .is_some_and(|wanted| at(term).binary_search(&wanted).is_ok())
            })
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phrases_keep_offsets_from_their_first_unit() {
        let phrase = Phrase::new([(5, "b"), (4, "a"), (6, "a"), (6, "a")]);
        assert_eq!(phrase.terms, [b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(phrase.units, [(0, 0), (1, 1), (0, 2)]);
        assert_eq!(Phrase::consecutive(["a", "b", "a"]), phrase);
        assert!(Phrase::consecutive::<&str>([]).is_empty());
    }

    #[test]
    fn queries_keep_phrase_terms_apart_and_drop_empty_phrases() {
        let query = PhraseQuery::new(
            [
                Phrase::consecutive(["c", "a"]),
                Phrase::consecutive::<&str>([]),
                Phrase::consecutive(["a", "b"]),
            ],
            ["z", "a", "y", "z"],
        );
        let terms: Vec<&[u8]> = query.terms.iter().map(Vec::as_slice).collect();
        assert_eq!(terms, [&b"a"[..], b"b", b"c"]);
        assert_eq!(
            query.others,
            WordQuery::new([Word::Exact(b"z"), Word::Exact(b"y")])
        );
        assert_eq!(
            query.phrases,
            [alloc::vec![(2, 0), (0, 1)], alloc::vec![(0, 0), (1, 1)]]
        );
        assert!(!query.is_empty());
        assert!(PhraseQuery::new([Phrase::consecutive::<&str>([])], ["a"]).is_empty());
        assert_eq!(
            PhraseQuery::from(Phrase::consecutive(["b", "a"])),
            PhraseQuery::new([Phrase::consecutive(["b", "a"])], [b"a"])
        );
    }

    #[test]
    fn a_phrase_holds_where_every_unit_is_shifted_alike() {
        let phrase = Phrase::consecutive(["a", "b", "a"]);
        assert!(holds(
            &phrase.units,
            &[alloc::vec![3, 7, 9], alloc::vec![8]]
        ));
        assert!(!holds(&phrase.units, &[alloc::vec![3, 9], alloc::vec![8]]));
        assert!(!holds(&phrase.units, &[alloc::vec![7, 9], alloc::vec![]]));
        let empty = Phrase::consecutive::<&str>([]);
        assert!(!holds(&empty.units, &[]));
    }
}
