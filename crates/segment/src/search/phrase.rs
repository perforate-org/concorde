//! Phrase queries: the documents holding a run of terms at given distances from each other.
//!
//! A phrase is its units and the positions the analyzer gave them in the query; a document
//! matches when the field holds every unit at those positions shifted by one same amount. Only
//! the differences between positions count, so a query analyzed like the documents matches
//! wherever it occurs. Matches rank with BM25 over the phrase's distinct terms, as [`search`](super::search())
//! ranks a query of those terms.
//!
//! Each segment is walked by intersecting its terms' postings, rarest first; at a document
//! holding them all, the positions are read for that document alone, and the phrase is
//! anchored on the unit with the fewest positions there.

use super::{Ranked, View, collection, merged, params_for, trim, with_keys};
use crate::error::CorruptSegment;
use crate::field::{FieldId, Positions};
use crate::postings::LiveReader;
use crate::postings::{ListReader, PositionLists};
use crate::read::{FieldStats, TermPostings};
use crate::search::Found;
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

/// The `k` live documents of `views` holding `phrase` in `field`, best first (score descending,
/// then key ascending), each scored with BM25 over the phrase's distinct terms.
///
/// # Errors
///
/// [`PhraseError::NoPositions`] when a segment has the field without positions, and
/// [`PhraseError::Corrupt`] when a dictionary block, posting list, positions or key block it
/// reads is damaged.
pub fn search_phrase<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    phrase: &Phrase,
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
    if k == 0 || phrase.is_empty() {
        return Ok(Vec::new());
    }
    let bm25 = Bm25::new(params_for(spec, params), collection(views, field));
    let found_terms = views
        .iter()
        .map(|view| {
            phrase
                .terms
                .iter()
                .map(|term| view.segment.term(field, term))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let weights: Vec<TermWeight> = (0..phrase.terms.len())
        .map(|at| {
            let df = found_terms.iter().fold(0u64, |sum, segment| {
                let df = segment
                    .get(at)
                    .and_then(Option::as_ref)
                    .map_or(0, TermPostings::df);
                sum.saturating_add(u64::from(df))
            });
            bm25.weight(df)
        })
        .collect();
    let mut ranked: Vec<Ranked> = Vec::new();
    for (at, (view, postings)) in views.iter().zip(&found_terms).enumerate() {
        let Some(postings) = postings
            .iter()
            .map(Option::as_ref)
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let mut hits = Matcher::new(view, field, &bm25, &weights, &postings)?.run(at, phrase)?;
        hits.sort_unstable_by_key(Ranked::order);
        ranked = merged(ranked, hits.into_iter());
        let _floor = trim(&mut ranked, k);
    }
    Ok(with_keys(views, &ranked, k)?)
}

/// One segment's walk: a reader, a scorer's tables and the positions of each phrase term.
struct Matcher<'q, 'p> {
    readers: Vec<LiveReader<'q, ListReader<'p>>>,
    positions: Vec<PositionLists<'p>>,
    tables: Vec<alloc::borrow::Cow<'p, [u8]>>,
    norms: &'q [u8],
    bm25: &'q Bm25,
    weights: &'q [TermWeight],
}

impl<'q, 'p> Matcher<'q, 'p> {
    fn new<S: Source>(
        view: &'q View<'_, S>,
        field: FieldId,
        bm25: &'q Bm25,
        weights: &'q [TermWeight],
        postings: &[&'p TermPostings<'p>],
    ) -> Result<Self, PhraseError>
    where
        'q: 'p,
    {
        let norms = view.segment.norms(field);
        let mut readers = Vec::with_capacity(postings.len());
        let mut positions = Vec::with_capacity(postings.len());
        let mut tables = Vec::with_capacity(postings.len());
        for term in postings {
            readers.push(LiveReader::new(term.reader()?, view.deleted));
            positions.push(term.positions()?.ok_or(PhraseError::NoPositions(field))?);
            tables.push(term.impacts(norms)?);
        }
        Ok(Self {
            readers,
            positions,
            tables,
            norms,
            bm25,
            weights,
        })
    }

    /// Every live document holding the phrase, as hits of view `view`, in docid order.
    fn run(&mut self, view: usize, phrase: &Phrase) -> Result<Vec<Ranked>, PhraseError> {
        // Rarest first: its docids lead the intersection.
        let mut order: Vec<usize> = (0..self.readers.len()).collect();
        order.sort_by_key(|&at| self.readers.get(at).map_or(0, PostingReader::len));
        let mut hits = Vec::new();
        let mut found: Vec<Vec<u32>> = alloc::vec![Vec::new(); self.readers.len()];
        let mut target = 0u32;
        while let Some(docid) = self.align(&order, target)? {
            self.read_positions(&mut found)?;
            if holds(phrase, &found) {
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
    /// them in `order`; `None` when one runs out first.
    fn align(&mut self, order: &[usize], mut target: u32) -> Result<Option<u32>, PhraseError> {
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

    /// The BM25 score of the document every reader stands at.
    fn score(&mut self, docid: u32) -> Result<u32, PhraseError> {
        let mut score = 0u32;
        for ((reader, table), &weight) in
            self.readers.iter_mut().zip(&self.tables).zip(self.weights)
        {
            let tf = reader.tf()?.unwrap_or(1);
            let scorer = self.bm25.scorer(
                weight,
                Norms::new(self.norms),
                Impacts::new(table).map_err(CorruptSegment::from)?,
            );
            score = score.saturating_add(scorer.score(Posting::new(docid, tf)));
        }
        Ok(score)
    }
}

/// Whether `positions` (by term, ascending) hold every unit of `phrase` shifted by one amount.
fn holds(phrase: &Phrase, positions: &[Vec<u32>]) -> bool {
    let at = |term: usize| positions.get(term).map_or(&[][..], Vec::as_slice);
    let Some(&(anchor, offset)) = phrase.units.iter().min_by_key(|(term, _)| at(*term).len())
    else {
        return false;
    };
    at(anchor).iter().any(|&position| {
        position.checked_sub(offset).is_some_and(|start| {
            phrase.units.iter().all(|&(term, offset)| {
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
    fn a_phrase_holds_where_every_unit_is_shifted_alike() {
        let phrase = Phrase::consecutive(["a", "b", "a"]);
        assert!(holds(&phrase, &[alloc::vec![3, 7, 9], alloc::vec![8]]));
        assert!(!holds(&phrase, &[alloc::vec![3, 9], alloc::vec![8]]));
        assert!(!holds(&phrase, &[alloc::vec![7, 9], alloc::vec![]]));
        let empty = Phrase::consecutive::<&str>([]);
        assert!(!holds(&empty, &[]));
    }
}
