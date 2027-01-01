//! Ranking the documents of several segments together with BM25.
//!
//! The segments of an index are one collection: statistics (document count, total length,
//! document frequency) are summed over them, counting deleted documents too, so every segment
//! scores with the same weights and the sum needs no counter updated on every write. Where the
//! answer must be that of the live documents alone, whatever was deleted and merged when, a view is
//! [of its live ones](View::of_live), which are counted as they go. Each segment
//! is then ranked in turn, largest first, with `concorde-index`'s driver, the `k`-th score found
//! so far as the floor, and the hits are merged by score and then key: docids follow key order
//! within a segment, so that is the driver's own tie-break, extended across segments. Keys are
//! read only for the hits returned.
//!
//! A view may be of [some documents that follow one another](View::within) alone, which are then
//! the whole collection as far as the query can tell: no other document of the segment moves a
//! score, an expansion or the order. Keys sharing a prefix follow one another, so one segment may
//! hold the documents of many owners and answer each as if it held theirs only. A view may also be
//! [without some documents](View::without), wherever they lie, which then leave no trace in the
//! answer either: what the one who asks may not see shows in no score.

mod expand;
mod fields;
mod fuzzy;
mod live;
mod phrase;
mod seen;

pub use expand::{Expansions, Fuzzy, Matched, Share, Word, WordQuery, terms_matching};
pub use fields::{FieldPart, Run, Term, best_in_runs, search_fields};
pub use fuzzy::Edits;
pub use live::LiveDocs;

pub use phrase::{Phrase, PhraseError, PhraseQuery, search_phrase};

use crate::blocks::Key;
use crate::error::CorruptSegment;
use crate::field::{FieldId, FieldSpec, LengthNorms};
use crate::postings::{Deletions, LiveReader};
use crate::read::{FieldStats, Segment, TermPostings};
use crate::source::Source;
use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use concorde_index::{QueryList, topk_disjunctive_at_least};
use concorde_rank::{B, Bm25, Bm25Params, CollectionStats, Impacts, Norms, TermWeight};
use core::cmp::Reverse;
use core::ops::Range;
use seen::Seen;

/// One segment as a query sees it: its image, its deleted documents, and which of the others it
/// is asked of.
pub struct View<'s, S> {
    segment: &'s Segment<S>,
    seen: Seen<'s>,
    /// The statistics of the documents that count, where they are known without reading.
    live: Option<&'s LiveDocs>,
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
        Self {
            segment,
            seen: Seen::new(deleted),
            live: None,
        }
    }

    /// The `live` documents of `segment`, as if it held no others: as [`Self::without`] those
    /// deleted, but how many there are and how long is known already.
    ///
    /// Views of the same documents so answer the same, whatever else was in their segments and
    /// however those merged since.
    #[must_use]
    pub fn of_live(segment: &'s Segment<S>, live: &'s LiveDocs) -> Self {
        let deleted = live.deleted();
        let every = Self::new(segment, deleted);
        // A term's documents need no counting where every one counts.
        let view = if deleted.is_empty() {
            every
        } else {
            every.without(deleted)
        };
        Self {
            live: Some(live),
            ..view
        }
    }

    /// It finding none of the documents that `hidden` calls deleted, in place of those it was
    /// told of before: whether they count does not change.
    #[must_use]
    pub const fn hiding(self, hidden: &'s dyn Deletions) -> Self {
        Self {
            seen: self.seen.hiding(hidden),
            ..self
        }
    }

    /// It asked of `docids` alone, as if the segment held no others: they alone are found, and
    /// make up the collection that BM25 weighs terms and lengths in and that words expand in
    /// (deleted ones among them included, as ever).
    ///
    /// Their total length is that of their norms, which round long ones. A term's document
    /// frequency is counted in its posting list, by its skips; a word that expands to many terms
    /// reads the list of each.
    #[must_use]
    pub const fn within(self, docids: &Range<u32>) -> Self {
        Self {
            seen: self.seen.within(docids.start, docids.end),
            live: None,
            ..self
        }
    }

    /// It as if the segment held none of the documents that `hidden` calls deleted.
    ///
    /// Deleted documents are found no more, but count until their segment is merged; these do
    /// not count either, as those outside [`Self::within`] do not, so nothing in an answer tells
    /// that they are there. Counting takes the time that `within` says, less where few count.
    #[must_use]
    pub const fn without(self, hidden: &'s dyn Deletions) -> Self {
        Self {
            seen: self.seen.without(hidden),
            live: None,
            ..self
        }
    }

    /// The segment.
    #[must_use]
    pub const fn segment(&self) -> &'s Segment<S> {
        self.segment
    }

    /// Whether `docid` is deleted.
    #[must_use]
    pub fn is_deleted(&self, docid: u32) -> bool {
        self.seen.deleted().is_deleted(docid)
    }
}

impl<S: Source> View<'_, S> {
    /// What the view adds to the statistics of `field`.
    fn collection(&self, field: FieldId) -> CollectionStats {
        if let Some(live) = self.live {
            return live.collection(field);
        }
        let docs = self.segment.doc_count();
        if self.seen.counted().are_all() {
            return self.segment.field(field).map_or_else(
                || CollectionStats::new(u64::from(docs), 0),
                FieldStats::collection,
            );
        }
        let norms = Norms::new(self.segment.norms(field));
        let counted = self.seen.counted();
        norms.collection(counted.docids(docs))
    }

    /// How many documents hold the term of `postings`, which are of the segment.
    fn df(&self, postings: &TermPostings<'_>) -> Result<u32, CorruptSegment> {
        let counted = self.seen.counted();
        if counted.are_all() {
            return Ok(postings.df());
        }
        Ok(counted.of_list(postings.reader()?, self.segment.doc_count())?)
    }
}

/// A ranked document: which view it came from, its docid there, its score and its key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Found {
    view: usize,
    docid: u32,
    score: u32,
    key: Key,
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
    let query = WordQuery::new(terms.iter().map(|&term| Word::Exact(term)));
    search_words(views, field, &query, params, k)
}

/// The `k` live documents of `views` that score best for the words of `query` in `field` with
/// BM25, best first (score descending, then key ascending).
///
/// A prefix or fuzzy word stands for the terms it expands to, as [`Word`] says.
///
/// # Errors
///
/// [`CorruptSegment`] when a dictionary block, posting list or key block it reads is damaged.
pub fn search_words<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    query: &WordQuery,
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
    let stats = collection(views, field);
    let bm25 = Bm25::new(params_for(spec, params), stats);
    let (postings, weights) = expand::resolve(views, field, query, (&bm25, stats.docs()))?;
    let part = QueryPart {
        field,
        bm25,
        weights,
        postings,
    };
    rank_together(views, &[part], k)
}

/// The `k` live documents of `views` that score best for `parts` together, best first (score
/// descending, then key ascending).
fn rank_together<S: Source>(
    views: &[View<'_, S>],
    parts: &[QueryPart<'_>],
    k: usize,
) -> Result<Vec<Found>, CorruptSegment> {
    let mut ranked: Vec<Ranked> = Vec::new();
    // Largest segments first: they raise the floor soonest, so smaller ones prune more.
    let mut order: Vec<usize> = (0..views.len()).collect();
    order.sort_by_key(|&at| {
        (
            Reverse(views.get(at).map_or(0, |view| view.segment.doc_count())),
            at,
        )
    });
    let mut floor = 0;
    for at in order {
        let Some(view) = views.get(at) else {
            continue;
        };
        // Best first, so ties come in docid order: the merge keeps `ranked` in its final order.
        let hits = rank(view, at, parts, (k, floor))?;
        ranked = merged(
            ranked,
            hits.into_iter().map(|hit| Ranked {
                score: hit.score(),
                view: at,
                docid: hit.docid(),
            }),
        );
        floor = trim(&mut ranked, k);
    }
    with_keys(views, &ranked, k)
}

/// A hit before its key is read.
#[derive(Clone, Copy, Debug)]
struct Ranked {
    score: u32,
    view: usize,
    docid: u32,
}

impl Ranked {
    /// The final order: score descending, then view and docid.
    const fn order(&self) -> (Reverse<u32>, usize, u32) {
        (Reverse(self.score), self.view, self.docid)
    }
}

/// Each view's postings of each of `terms` in `field` (`None` where its segment lacks the
/// term), and how many documents hold each term, summed over the views.
fn term_postings<'s, S: Source>(
    views: &[View<'s, S>],
    field: FieldId,
    terms: &[&[u8]],
) -> Result<(PostingsByView<'s>, Vec<u64>), CorruptSegment> {
    let found = views
        .iter()
        .map(|view| {
            terms
                .iter()
                .map(|term| view.segment.term(field, term))
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut dfs = alloc::vec![0u64; terms.len()];
    for (view, held) in views.iter().zip(&found) {
        for (df, postings) in dfs.iter_mut().zip(held) {
            let held = postings.as_ref().map_or(Ok(0), |held| view.df(held))?;
            *df = df.saturating_add(u64::from(held));
        }
    }
    Ok((found, dfs))
}

/// The postings of a query's terms: by view, then by term.
type PostingsByView<'s> = Vec<Vec<Option<TermPostings<'s>>>>;

/// The postings of a query's terms, and each term's weight.
type TermsAndWeights<'s> = (PostingsByView<'s>, Vec<TermWeight>);

/// `ranked` and `hits`, both in [`Ranked::order`], merged in that order.
fn merged(ranked: Vec<Ranked>, hits: impl ExactSizeIterator<Item = Ranked>) -> Vec<Ranked> {
    let mut out = Vec::with_capacity(ranked.len().saturating_add(hits.len()));
    let mut left = ranked.into_iter().peekable();
    let mut right = hits.peekable();
    while let (Some(first), Some(second)) = (left.peek(), right.peek()) {
        let next = if first.order() <= second.order() {
            left.next()
        } else {
            right.next()
        };
        out.extend(next);
    }
    out.extend(left);
    out.extend(right);
    out
}

/// Drops the hits of `ranked` (in [`Ranked::order`]) below its `k`-th best score and returns
/// that score, or 0 while it holds fewer: the score a later segment's hits must reach.
fn trim(ranked: &mut Vec<Ranked>, k: usize) -> u32 {
    let Some(kth) = k
        .checked_sub(1)
        .and_then(|at| ranked.get(at))
        .map(|hit| hit.score)
    else {
        return 0;
    };
    ranked.truncate(ranked.partition_point(|hit| hit.score >= kth));
    kth
}

/// The best `k` of `ranked` (best first, then by view and docid, each scoring at least the
/// `k`-th) with their keys, ordered by score and then key. Every hit scoring above the `k`-th is
/// returned, so their keys are read in one batch per segment; of the hits tying with the `k`-th,
/// which the cut may split, keys are read one at a time and only as far as the cut.
fn with_keys<S: Source>(
    views: &[View<'_, S>],
    ranked: &[Ranked],
    k: usize,
) -> Result<Vec<Found>, CorruptSegment> {
    let sure = k
        .checked_sub(1)
        .and_then(|at| ranked.get(at))
        .map_or(ranked.len(), |kth| {
            ranked.partition_point(|hit| hit.score > kth.score)
        });
    let (sure, tied) = ranked.split_at(sure);
    let mut found: Vec<Found> = sure
        .iter()
        .zip(keys_of(views, sure)?)
        .map(|(hit, key)| Found {
            view: hit.view,
            docid: hit.docid,
            score: hit.score,
            key,
        })
        .collect();
    for same in found.chunk_by_mut(|a, b| a.score == b.score) {
        same.sort_unstable_by(|a, b| a.key.cmp(&b.key));
    }
    // The `k`-th hit is among the tied ones whenever there are any, so there is room.
    merge_tied(views, tied, k.saturating_sub(found.len()), &mut found)?;
    Ok(found)
}

/// The keys of `hits`, in their order, read a segment at a time in docid order.
fn keys_of<S: Source>(views: &[View<'_, S>], hits: &[Ranked]) -> Result<Vec<Key>, CorruptSegment> {
    let mut keys: Vec<Key> = alloc::vec![Key::default(); hits.len()];
    for (at, view) in views.iter().enumerate() {
        // Docid high and position low: sorting the integers sorts by docid.
        let mut order = hits
            .iter()
            .enumerate()
            .filter(|(_, hit)| hit.view == at)
            .map(|(position, hit)| {
                let position = u32::try_from(position).map_err(|_| CorruptSegment::Length)?;
                Ok(u64::from(hit.docid) << 32 | u64::from(position))
            })
            .collect::<Result<Vec<u64>, CorruptSegment>>()?;
        if order.is_empty() {
            continue;
        }
        order.sort_unstable();
        let docids: Vec<u32> = order.iter().map(|&packed| high(packed)).collect();
        for (&packed, key) in order.iter().zip(view.segment.keys_of(&docids)?) {
            let position = usize::try_from(low(packed)).map_err(|_| CorruptSegment::Length)?;
            if let Some(slot) = keys.get_mut(position) {
                *slot = key;
            }
        }
    }
    Ok(keys)
}

/// The high half of `packed`.
fn high(packed: u64) -> u32 {
    u32::try_from(packed >> 32).unwrap_or(u32::MAX)
}

/// The low half of `packed`.
fn low(packed: u64) -> u32 {
    u32::try_from(packed & u64::from(u32::MAX)).unwrap_or(u32::MAX)
}

/// Appends up to `room` of `tied` (one score, ordered by view and docid) to `found` in key order,
/// reading only the keys it appends and one more per segment: within a segment docids follow
/// keys, so the hits merge segment by segment.
fn merge_tied<S: Source>(
    views: &[View<'_, S>],
    tied: &[Ranked],
    room: usize,
    found: &mut Vec<Found>,
) -> Result<(), CorruptSegment> {
    let segments: Vec<&[Ranked]> = tied.chunk_by(|a, b| a.view == b.view).collect();
    // Each segment's next hit: its key, the segment, and its position there.
    let mut heads: BinaryHeap<Reverse<(Key, usize, usize)>> = BinaryHeap::new();
    for (at, hits) in segments.iter().enumerate() {
        if let Some(&hit) = hits.first() {
            heads.push(Reverse((key_of(views, hit)?, at, 0)));
        }
    }
    for _ in 0..room {
        let Some(Reverse((key, at, position))) = heads.pop() else {
            break;
        };
        let hits = segments.get(at).ok_or(CorruptSegment::Order)?;
        let hit = hits.get(position).ok_or(CorruptSegment::Order)?;
        found.push(Found {
            view: hit.view,
            docid: hit.docid,
            score: hit.score,
            key,
        });
        let following = position.saturating_add(1);
        if let Some(&next) = hits.get(following) {
            heads.push(Reverse((key_of(views, next)?, at, following)));
        }
    }
    Ok(())
}

/// The key of `hit`.
fn key_of<S: Source>(views: &[View<'_, S>], hit: Ranked) -> Result<Key, CorruptSegment> {
    let view = views.get(hit.view).ok_or(CorruptSegment::Order)?;
    view.segment.key(hit.docid)?.ok_or(CorruptSegment::Order)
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

/// The field's statistics over what counts of every view.
fn collection<S: Source>(views: &[View<'_, S>], field: FieldId) -> CollectionStats {
    views.iter().fold(CollectionStats::default(), |sum, view| {
        sum.merge(view.collection(field))
    })
}

/// What a query asks of one field: its terms, each with its weight from its document frequency
/// over all segments and its postings by view, and BM25's length factors there.
struct QueryPart<'s> {
    field: FieldId,
    bm25: Bm25,
    weights: Vec<TermWeight>,
    postings: PostingsByView<'s>,
}

impl<'s> QueryPart<'s> {
    /// The terms the segment of view `at` has: their postings there and their weights.
    fn present(&self, at: usize) -> impl Iterator<Item = (&TermPostings<'s>, TermWeight)> {
        let postings = self.postings.get(at).into_iter().flatten();
        postings
            .zip(&self.weights)
            .filter_map(|(postings, &weight)| Some((postings.as_ref()?, weight)))
    }
}

/// The best `k` live documents of `view`, which is at `at`, scoring at least `floor` for `parts`
/// together.
fn rank<S: Source>(
    view: &View<'_, S>,
    at: usize,
    parts: &[QueryPart<'_>],
    (k, floor): (usize, u32),
) -> Result<Vec<concorde_index::Hit>, CorruptSegment> {
    let mut present = Vec::new();
    for part in parts {
        let norms = view.segment.norms(part.field);
        for (postings, weight) in part.present(at) {
            present.push((part, norms, postings, weight, postings.impacts(norms)?));
        }
    }
    let mut lists = Vec::with_capacity(present.len());
    for (part, norms, postings, weight, table) in &present {
        let reader = LiveReader::new(postings.reader()?, &view.seen);
        let scorer = part
            .bm25
            .scorer(*weight, Norms::new(norms), Impacts::new(table)?);
        lists.push(QueryList::new(reader, scorer));
    }
    Ok(topk_disjunctive_at_least(&mut lists, k, floor)?)
}
