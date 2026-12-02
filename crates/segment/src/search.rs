//! Ranking the documents of several segments together with BM25.
//!
//! The segments of an index are one collection: statistics (document count, total length,
//! document frequency) are summed over them, counting deleted documents too, so every segment
//! scores with the same weights and the sum needs no counter updated on every write. Each segment
//! is then ranked in turn with `concorde-index`'s driver, the `k`-th score found so far as the
//! floor, and the hits are merged by score and then key: docids follow key order within a
//! segment, so that is the driver's own tie-break, extended across segments.

use crate::error::CorruptSegment;
use crate::field::{FieldId, FieldSpec, LengthNorms};
use crate::postings::{Deletions, LiveReader};
use crate::read::{FieldStats, Segment, TermPostings};
use crate::source::Source;
use alloc::borrow::Cow;
use alloc::vec::Vec;
use concorde_index::{QueryList, topk_disjunctive_at_least};
use concorde_rank::{B, Bm25, Bm25Params, CollectionStats, Impacts, Norms};
use core::cmp::Reverse;

/// One segment as a query sees it: its image and its deleted documents.
pub struct View<'s, S> {
    segment: &'s Segment<S>,
    deleted: &'s dyn Deletions,
}

impl<S> Clone for View<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for View<'_, S> {}

impl<S: core::fmt::Debug> core::fmt::Debug for View<'_, S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("View")
            .field("segment", &self.segment)
            .finish_non_exhaustive()
    }
}

impl<'s, S> View<'s, S> {
    /// `segment` with `deleted` hidden.
    #[must_use]
    pub fn new(segment: &'s Segment<S>, deleted: &'s dyn Deletions) -> Self {
        Self { segment, deleted }
    }

    /// The segment.
    #[must_use]
    pub const fn segment(&self) -> &'s Segment<S> {
        self.segment
    }

    /// Whether `docid` is deleted.
    #[must_use]
    pub fn is_deleted(&self, docid: u32) -> bool {
        self.deleted.is_deleted(docid)
    }
}

/// A ranked document: which view it came from, its docid there, its score and its key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Found {
    view: usize,
    docid: u32,
    score: u32,
    key: Vec<u8>,
}

impl Found {
    /// The position of its segment's view in the query's views.
    #[must_use]
    pub const fn view(&self) -> usize {
        self.view
    }

    /// Its docid within that segment.
    #[must_use]
    pub const fn docid(&self) -> u32 {
        self.docid
    }

    /// Its BM25 score, fixed point (`concorde_rank::SCORE_SCALE`).
    #[must_use]
    pub const fn score(&self) -> u32 {
        self.score
    }

    /// Its key.
    #[must_use]
    pub fn key(&self) -> &[u8] {
        &self.key
    }
}

/// The `k` live documents of `views` that score best for `terms` in `field` with BM25, best
/// first (score descending, then key ascending). A term listed twice counts twice.
///
/// # Errors
///
/// [`CorruptSegment`] when a dictionary block, posting list or key block it reads is damaged.
pub fn search<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    terms: &[&[u8]],
    params: Bm25Params,
    k: usize,
) -> Result<Vec<Found>, CorruptSegment> {
    let Some(spec) = views
        .iter()
        .find_map(|view| view.segment.field(field))
        .map(FieldStats::spec)
    else {
        return Ok(Vec::new());
    };
    if k == 0 {
        return Ok(Vec::new());
    }
    let bm25 = Bm25::new(params_for(spec, params), collection(views, field));
    let mut query = Query {
        field,
        dfs: Vec::new(),
        bm25: &bm25,
    };
    let found_terms = views
        .iter()
        .map(|view| {
            terms
                .iter()
                .map(|term| view.segment.term(field, term))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    query.dfs = (0..terms.len())
        .map(|at| {
            found_terms.iter().fold(0u64, |sum, segment| {
                let df = segment
                    .get(at)
                    .and_then(Option::as_ref)
                    .map_or(0, TermPostings::df);
                sum.saturating_add(u64::from(df))
            })
        })
        .collect();
    let mut found: Vec<Found> = Vec::new();
    for (at, (view, postings)) in views.iter().zip(&found_terms).enumerate() {
        let floor = found
            .len()
            .checked_sub(k)
            .and_then(|_| found.last())
            .map_or(0, Found::score);
        let hits = query.rank(view, postings, k, floor)?;
        for hit in hits {
            let key = view
                .segment
                .key(hit.docid())?
                .ok_or(CorruptSegment::Order)?;
            found.push(Found {
                view: at,
                docid: hit.docid(),
                score: hit.score(),
                key,
            });
        }
        found.sort_by(|a, b| {
            Reverse(a.score)
                .cmp(&Reverse(b.score))
                .then_with(|| a.key.cmp(&b.key))
        });
        found.truncate(k);
    }
    Ok(found)
}

/// BM25 parameters for a field: without norms, length does not normalize (`b = 0`).
fn params_for(spec: FieldSpec, params: Bm25Params) -> Bm25Params {
    match spec.norms() {
        LengthNorms::Kept => params,
        LengthNorms::Omitted => {
            B::from_thousandths(0).map_or(params, |flat| Bm25Params::new(params.k1(), flat))
        }
    }
}

/// The field's statistics over every segment, deleted documents included.
fn collection<S: Source>(views: &[View<'_, S>], field: FieldId) -> CollectionStats {
    views.iter().fold(CollectionStats::default(), |sum, view| {
        let stats = view.segment.field(field).map_or_else(
            || CollectionStats::new(u64::from(view.segment.doc_count()), 0),
            FieldStats::collection,
        );
        sum.merge(stats)
    })
}

/// What every segment of one query shares: the field, each term's document frequency over all
/// segments, and the weights.
struct Query<'q> {
    field: FieldId,
    dfs: Vec<u64>,
    bm25: &'q Bm25,
}

impl Query<'_> {
    /// The best `k` live documents of one segment scoring at least `floor`; `postings` are the
    /// query terms' postings there, in query order.
    fn rank<S: Source>(
        &self,
        view: &View<'_, S>,
        postings: &[Option<TermPostings<'_>>],
        k: usize,
        floor: u32,
    ) -> Result<Vec<concorde_index::Hit>, CorruptSegment> {
        let norms = view.segment.norms(self.field);
        let present: Vec<(&TermPostings<'_>, u64)> = postings
            .iter()
            .zip(&self.dfs)
            .filter_map(|(postings, &df)| postings.as_ref().map(|postings| (postings, df)))
            .collect();
        let tables: Vec<Cow<'_, [u8]>> = present
            .iter()
            .map(|(postings, _)| postings.impacts(norms))
            .collect::<Result<_, _>>()?;
        let mut lists = Vec::with_capacity(present.len());
        for ((postings, df), table) in present.iter().zip(&tables) {
            let reader = LiveReader::new(postings.reader()?, view.deleted);
            let scorer = self.bm25.term(*df, Norms::new(norms), Impacts::new(table)?);
            lists.push(QueryList::new(reader, scorer));
        }
        Ok(topk_disjunctive_at_least(&mut lists, k, floor)?)
    }
}
