//! Terms the caller chose and weighed, ranked over one or several fields of a document.
//!
//! A document's score is the sum over the fields of its BM25 score there, each times the field's
//! share: a match in a title adds to the same match in the text. Every field normalizes by its own
//! lengths, but a term weighs by how many documents hold it in the first field in all of them, so
//! that a common word is common in a title too, however few titles have it. The first field is
//! therefore the one that holds the terms of the rest (a document's whole text, say).

use super::{Found, QueryPart, View, collection, params_for, rank_together, term_postings};
use crate::error::CorruptSegment;
use crate::field::FieldId;
use crate::postings::LiveReader;
use crate::read::FieldStats;
use crate::source::Source;
use alloc::vec::Vec;
use concorde_index::{PostingReader as _, Scorer as _};
use concorde_rank::{Bm25, Bm25Params, Impacts, Norms, TermWeight};
use core::ops::Range;

/// A term of a query, and how much it counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Term<'q> {
    bytes: &'q [u8],
    share: (u32, u32),
    common: u64,
}

impl<'q> Term<'q> {
    /// `term`, counting whole.
    #[must_use]
    pub const fn new(term: &'q [u8]) -> Self {
        Self {
            bytes: term,
            share: (1, 1),
            common: 0,
        }
    }

    /// Counting `part / whole` of its weight (nothing when `whole` is 0): a guess at the word
    /// that was meant counts for less than the word.
    #[must_use]
    pub const fn counting(self, part: u32, whole: u32) -> Self {
        Self {
            share: (part, whole),
            ..self
        }
    }

    /// Weighing no more than a term `df` documents hold: a rare guess does not outscore a
    /// common one by its rarity.
    #[must_use]
    pub const fn as_common_as(self, df: u64) -> Self {
        Self { common: df, ..self }
    }
}

/// A field to rank by, and the share of a match's score that counts there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldPart {
    field: FieldId,
    share: (u32, u32),
}

impl FieldPart {
    /// `field`, its scores counting whole.
    #[must_use]
    pub const fn new(field: FieldId) -> Self {
        Self {
            field,
            share: (1, 1),
        }
    }

    /// Its scores counting `part / whole` (nothing when `whole` is 0).
    #[must_use]
    pub const fn counting(self, part: u32, whole: u32) -> Self {
        Self {
            share: (part, whole),
            ..self
        }
    }
}

/// The `k` live documents of `views` that score best for `terms` over `fields` together, best
/// first (score descending, then key ascending). A term listed twice counts twice.
///
/// # Errors
///
/// [`CorruptSegment`] when a dictionary block, posting list or key block it reads is damaged.
pub fn search_fields<S: Source>(
    views: &[View<'_, S>],
    fields: &[FieldPart],
    terms: &[Term<'_>],
    params: Bm25Params,
    k: usize,
) -> Result<Vec<Found>, CorruptSegment> {
    let parts = resolve(views, fields, terms, params)?;
    rank_together(views, &parts, k)
}

/// What `terms` ask of each of `fields`, less the fields no view has.
fn resolve<'s, S: Source>(
    views: &[View<'s, S>],
    fields: &[FieldPart],
    terms: &[Term<'_>],
    params: Bm25Params,
) -> Result<Vec<QueryPart<'s>>, CorruptSegment> {
    let bytes: Vec<&[u8]> = terms.iter().map(|term| term.bytes).collect();
    let mut parts = Vec::with_capacity(fields.len());
    let mut first: Option<Vec<TermWeight>> = None;
    for &FieldPart { field, share } in fields {
        let Some(spec) = views
            .iter()
            .find_map(|view| view.segment.field(field))
            .map(FieldStats::spec)
        else {
            continue;
        };
        let bm25 = Bm25::new(params_for(spec, params), collection(views, field));
        let (postings, dfs) = term_postings(views, field, &bytes)?;
        let weights = first.get_or_insert_with(|| {
            let weigh = |(term, df): (&Term<'_>, u64)| {
                let (part, whole) = term.share;
                bm25.weight(df.max(term.common)).scaled(part, whole)
            };
            terms.iter().zip(dfs).map(weigh).collect()
        });
        let (part, whole) = share;
        let weights = weights
            .iter()
            .map(|weight| weight.scaled(part, whole))
            .collect();
        parts.push(QueryPart {
            field,
            bm25,
            weights,
            postings,
        });
    }
    Ok(parts)
}

/// Some documents of one view that follow one another.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Run {
    view: usize,
    docids: Range<u32>,
}

impl Run {
    /// The documents `docids` of the view at `view` in the query's views.
    #[must_use]
    pub const fn new(view: usize, docids: Range<u32>) -> Self {
        Self { view, docids }
    }
}

/// The docid of the live document in each of `runs` that scores best for `terms` in `field`.
///
/// It is the first of those that score alike, and `None` where none holds a term. Of a text cut
/// into documents that follow one another, it is the piece that answers best.
///
/// It reads the terms' lists where the runs are, not whole. The runs must not overlap: of two
/// that do, the later goes without what the earlier read.
///
/// # Errors
///
/// As [`search_fields`].
pub fn best_in_runs<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    terms: &[Term<'_>],
    params: Bm25Params,
    runs: &[Run],
) -> Result<Vec<Option<u32>>, CorruptSegment> {
    let parts = resolve(views, &[FieldPart::new(field)], terms, params)?;
    let mut best = alloc::vec![None; runs.len()];
    let Some(part) = parts.first() else {
        return Ok(best);
    };
    // A list is read forwards: a view's runs in docid order.
    let mut order: Vec<(&Run, &mut Option<u32>)> = runs.iter().zip(&mut best).collect();
    order.sort_by_key(|(run, _)| (run.view, run.docids.start));
    for same in order.chunk_by_mut(|(a, _), (b, _)| a.view == b.view) {
        let Some((at, view)) = same
            .first()
            .and_then(|(run, _)| Some((run.view, views.get(run.view)?)))
        else {
            continue;
        };
        best_in_view(view, at, part, same)?;
    }
    Ok(best)
}

/// Fills in the best document of each of `runs`, which are of `view`, at `at`, and in docid
/// order.
fn best_in_view<S: Source>(
    view: &View<'_, S>,
    at: usize,
    part: &QueryPart<'_>,
    runs: &mut [(&Run, &mut Option<u32>)],
) -> Result<(), CorruptSegment> {
    let norms = view.segment.norms(part.field);
    let mut scores: Vec<Vec<(u32, u32)>> = runs.iter().map(|_| Vec::new()).collect();
    for (postings, weight) in part.present(at) {
        let table = postings.impacts(norms)?;
        let term = part
            .bm25
            .scorer(weight, Norms::new(norms), Impacts::new(&table)?);
        let mut reader = LiveReader::new(postings.reader()?, view.deleted);
        for ((run, _), scores) in runs.iter().zip(&mut scores) {
            let Range { start, end } = run.docids;
            while reader.advance(start)?.is_some_and(|docid| docid < end) {
                let posting = reader.next_step()?;
                scores.extend(posting.map(|posting| (posting.docid(), term.score(posting))));
            }
        }
    }
    for ((_, best), mut scores) in runs.iter_mut().zip(scores) {
        scores.sort_unstable();
        let sums = scores.chunk_by(|a, b| a.0 == b.0).map(|same| {
            let sum = same
                .iter()
                .fold(0_u32, |sum, (_, score)| sum.saturating_add(*score));
            (
                sum,
                core::cmp::Reverse(same.first().map_or(0, |&(docid, _)| docid)),
            )
        });
        **best = sums.max().map(|(_, docid)| docid.0);
    }
    Ok(())
}
