//! Disjunctive document-at-a-time top-k with `MaxScore` and block-max skipping.
//!
//! The heap structure follows RISE (MIT, github.com/AngeloSav/rise-rs @ 3b178df): a bounded heap
//! whose top is the worst kept hit. This module computes no scores: each [`QueryList`] brings a
//! [`Scorer`] from the layer above, which weighs its postings and bounds them per list and per
//! docid block, and contributions are summed as given (saturating at `u32::MAX`).
//!
//! The lists are ordered by their whole-list bounds ([`Scorer::list_bound`]), weakest first.
//! Once the heap is full, the longest run of weakest lists whose bounds sum below what a
//! candidate must score is *non-essential* (`MaxScore`, Turtle and Flood 1995): a document they
//! alone hold cannot qualify, so only the other lists, the *essential* ones, propose candidates,
//! and the non-essential ones are only probed ([`PostingReader::advance`]) for a candidate,
//! strongest first, until the candidate cannot qualify whatever they add. A query with a frequent,
//! weak term (a stop word) then walks the strong terms' postings and leaves the long list alone.
//!
//! Bounds are also per list block (128 postings, [`posting_block`]), so each list's frontier
//! block ends at its own docid ([`PostingReader::block_end`]). Before a round, the essential
//! lists' frontier-block bounds plus the non-essential lists' whole bounds are summed: when they
//! cannot beat the heap, every essential list moves past the earliest frontier block end, since
//! no document up to it can qualify. When every essential frontier block runs to the end of its
//! list, no remaining document can qualify. When one list is left and nothing is non-essential
//! (from the start, for a one-term query), there is nothing to sum: each of its blocks is skipped
//! whole or decoded in one go ([`PostingReader::next_block`]) and scored without a round per
//! posting.
//!
//! Otherwise a round scores a window of docids from the earliest essential frontier
//! ([`window`]): each essential list adds its postings there to per-docid accumulators, one list
//! after another, and the documents held are then probed and offered in docid order. Taking
//! candidates one at a time instead would look at every essential frontier per candidate, and a
//! long query (a sentence cut into CJK bigrams, a pasted paragraph) keeps most of its lists
//! essential, so each candidate would cost per list rather than per posting. Lucene's
//! `BooleanScorer` and `MaxScoreBulkScorer` score disjunctions in windows too. Apart from the
//! window's accumulators, allocated by the first round that needs them, the loop allocates
//! nothing.

// Every round runs these helpers once per list and posting; left to the inliner, the driver keeps
// some as calls and passes their `Result`s through memory.
#![expect(
    clippy::inline_always,
    reason = "measured: the driver's round must inline whole"
)]

mod kept;
mod window;

use crate::block::{BLOCK_POSTINGS, posting_block};
use crate::error::CorruptPostings;
use crate::posting::{Posting, PostingReader};
use crate::score::Scorer;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::ops::ControlFlow;
use kept::{Kept, Threshold};
use window::Window;

/// One term of a disjunctive query: its postings and the [`Scorer`] that weighs them.
#[derive(Debug)]
pub struct QueryList<R, S> {
    reader: R,
    scorer: S,
    /// The reader's frontier, cached so sorting never calls the reader.
    frontier: Option<u32>,
    /// The scorer's bound for the frontier's block and the block's end, refreshed when the
    /// block changes so a scorer that computes its bounds pays once per block, not once per round.
    bound: FrontierBound,
}

/// The block-max bound of a list's frontier block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrontierBound {
    block: usize,
    bound: u32,
    /// The first docid past the block; `None` when the block runs to the end of the list.
    next: Option<u32>,
}

impl<R: PostingReader, S: Scorer> QueryList<R, S> {
    /// A list whose postings `scorer` weighs.
    #[must_use]
    pub const fn new(reader: R, scorer: S) -> Self {
        Self {
            reader,
            scorer,
            frontier: None,
            // No block yet: the first refresh computes the real bound.
            bound: FrontierBound {
                block: usize::MAX,
                bound: u32::MAX,
                next: None,
            },
        }
    }

    /// The list's reader, positioned wherever the query left it.
    pub const fn reader(&self) -> &R {
        &self.reader
    }

    /// The cached frontier docid; `None` once the list is consumed.
    #[inline(always)]
    const fn frontier(&self) -> Option<u32> {
        self.frontier
    }

    /// The scorer's bound on every posting of the list.
    fn list_bound(&self) -> u32 {
        self.scorer.list_bound()
    }

    /// Postings in the whole list.
    fn postings(&self) -> usize {
        usize::try_from(self.reader.len()).unwrap_or(usize::MAX)
    }

    /// The first docid past the frontier's block; `None` when the block runs to the end.
    #[inline(always)]
    const fn next_block(&self) -> Option<u32> {
        match self.frontier {
            Some(_) => self.bound.next,
            None => None,
        }
    }

    #[inline(always)]
    fn refresh(&mut self) -> Result<(), CorruptPostings> {
        let frontier = self.reader.peek()?;
        self.set_frontier(frontier);
        Ok(())
    }

    /// Records the reader's new frontier and, on entering a new block, that block's bound.
    #[inline(always)]
    fn set_frontier(&mut self, frontier: Option<u32>) {
        self.frontier = frontier;
        if frontier.is_some() {
            let position = self.reader.pos();
            let block = posting_block(position);
            if block != self.bound.block {
                self.bound = FrontierBound {
                    block,
                    bound: self.scorer.block_bound(block),
                    next: u32::try_from(block)
                        .ok()
                        .and_then(|block| self.reader.block_end(block))
                        .and_then(|end| end.checked_add(1)),
                };
            }
        }
    }

    /// The bound on any contribution in the frontier's block.
    #[inline(always)]
    const fn frontier_bound(&self) -> u32 {
        self.bound.bound
    }

    /// Consumes the frontier's block, decoded in one go into `block`, and hands each posting's hit
    /// to `each`.
    #[inline(always)]
    fn take_block(
        &mut self,
        block: &mut [Posting; BLOCK_POSTINGS],
        mut each: impl FnMut(Hit),
    ) -> Result<(), CorruptPostings> {
        let read = self.reader.next_block(block)?;
        for &posting in block.iter().take(read) {
            each(Hit {
                score: self.scorer.score(posting),
                docid: posting.docid(),
            });
        }
        self.refresh()
    }

    /// Consumes the frontier posting and returns its contribution.
    #[inline(always)]
    fn take(&mut self) -> Result<u32, CorruptPostings> {
        let score = self
            .reader
            .next_step()?
            .map_or(0, |posting| self.scorer.score(posting));
        self.refresh()?;
        Ok(score)
    }

    #[inline(always)]
    fn skip_to(&mut self, target: u32) -> Result<(), CorruptPostings> {
        let frontier = self.reader.advance(target)?;
        self.set_frontier(frontier);
        Ok(())
    }
}

/// A scored document. Hits order by score, then by lower docid: the greater hit ranks first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hit {
    score: u32,
    docid: u32,
}

impl Hit {
    /// The sum of the contributions of the lists that matched.
    #[must_use]
    pub const fn score(self) -> u32 {
        self.score
    }

    /// The document.
    #[must_use]
    pub const fn docid(self) -> u32 {
        self.docid
    }
}

impl Ord for Hit {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .cmp(&other.score)
            .then_with(|| other.docid.cmp(&self.docid))
    }
}

impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// The `k` best documents matching any of `lists`, best first (score descending, then docid
/// ascending). `lists` is left in an unspecified order, each reader wherever the query left it.
///
/// # Errors
///
/// [`CorruptPostings`] when a list cannot be decoded.
pub fn topk_disjunctive<R: PostingReader, S: Scorer>(
    lists: &mut [QueryList<R, S>],
    k: usize,
) -> Result<Vec<Hit>, CorruptPostings> {
    topk_disjunctive_at_least(lists, k, 0)
}

/// The `k` best documents matching any of `lists` that score at least `floor`, best first, as
/// [`topk_disjunctive`] ranks them.
///
/// A query over several independent collections (the segments of an index) runs one collection
/// after another with the `k`-th score found so far as the floor: blocks that cannot reach it are
/// skipped from the start instead of after `k` hits have been found again. A document scoring
/// exactly the floor is kept, so the caller decides ties between collections.
///
/// # Errors
///
/// [`CorruptPostings`] when a list cannot be decoded.
pub fn topk_disjunctive_at_least<R: PostingReader, S: Scorer>(
    lists: &mut [QueryList<R, S>],
    k: usize,
    floor: u32,
) -> Result<Vec<Hit>, CorruptPostings> {
    if k == 0 {
        return Ok(Vec::new());
    }
    // Sized once, by what the lists can produce rather than by `k` alone.
    let postings = lists
        .iter()
        .fold(0usize, |sum, list| sum.saturating_add(list.postings()));
    let mut kept = Kept::new(k.min(postings), k, floor);
    for list in lists.iter_mut() {
        list.refresh()?;
    }
    lists.sort_by_key(QueryList::list_bound);
    // `below[n]`: the bounds of the `n` weakest lists, summed.
    let below: Vec<u32> = core::iter::once(0)
        .chain(lists.iter().scan(0u32, |sum, list| {
            *sum = sum.saturating_add(list.list_bound());
            Some(*sum)
        }))
        .collect();
    // Allocated by the first round that needs it: short queries never do.
    let mut window = None;
    while step(lists, &below, &mut window, &mut kept)?.is_continue() {}
    Ok(kept.into_hits())
}

/// One round over `lists` (ordered by bound, `below` their running sums): splits off the weak
/// lists, then skips the blocks that cannot hold a qualifying document ([`skip_blocks`]) or
/// scores a window of candidates ([`Window::run`]); breaks once no remaining document can enter
/// the heap.
#[inline(always)]
fn step<R: PostingReader, S: Scorer>(
    lists: &mut [QueryList<R, S>],
    below: &[u32],
    window: &mut Option<Window>,
    kept: &mut Kept,
) -> Result<ControlFlow<()>, CorruptPostings> {
    let Threshold::Required(required) = kept.threshold() else {
        return Ok(ControlFlow::Break(()));
    };
    // The weakest lists whose bounds sum below `required`: no document they alone hold qualifies.
    let weak = below
        .partition_point(|&sum| sum < required)
        .saturating_sub(1);
    let Some((probed, essential)) = lists.split_at_mut_checked(weak) else {
        return Ok(ControlFlow::Break(()));
    };
    if probed.is_empty()
        && let [only] = essential
    {
        drain(only, kept)?;
        return Ok(ControlFlow::Break(()));
    }
    let probed_bound = below.get(weak).copied().unwrap_or(u32::MAX);
    if !can_reach(essential, probed_bound, required) {
        return skip_blocks(essential);
    }
    window
        .get_or_insert_with(Window::new)
        .run(probed, essential, below, kept)
}

/// Moves every list of `essential` past the earliest frontier block end; breaks when every
/// frontier block runs to the end of its list, which leaves nothing that can qualify.
#[inline(always)]
fn skip_blocks<R: PostingReader, S: Scorer>(
    essential: &mut [QueryList<R, S>],
) -> Result<ControlFlow<()>, CorruptPostings> {
    let Some(jump) = essential.iter().filter_map(QueryList::next_block).min() else {
        return Ok(ControlFlow::Break(()));
    };
    for list in essential.iter_mut() {
        list.skip_to(jump)?;
    }
    Ok(ControlFlow::Continue(()))
}

/// Adds to `score`, the candidate `docid`'s essential contributions, what the non-essential
/// `probed` lists hold for it, strongest first; `None` once it cannot reach `required` whatever
/// the rest add.
#[inline(always)]
fn probe<R: PostingReader, S: Scorer>(
    probed: &mut [QueryList<R, S>],
    below: &[u32],
    docid: u32,
    mut score: u32,
    required: u32,
) -> Result<Option<u32>, CorruptPostings> {
    for (index, list) in probed.iter_mut().enumerate().rev() {
        let rest = below
            .get(index.saturating_add(1))
            .copied()
            .unwrap_or(u32::MAX);
        if score.saturating_add(rest) < required {
            return Ok(None);
        }
        // A reader already at or past `docid` stays where it is.
        list.skip_to(docid)?;
        if list.frontier() == Some(docid) {
            score = score.saturating_add(list.take()?);
        }
    }
    Ok(Some(score))
}

/// Whether the frontier-block bounds of `essential`, plus `probed` for the other lists, can sum
/// to `required`.
#[inline(always)]
fn can_reach<R: PostingReader, S: Scorer>(
    essential: &[QueryList<R, S>],
    probed: u32,
    required: u32,
) -> bool {
    let mut total = probed;
    for list in essential {
        if total >= required {
            return true;
        }
        if list.frontier().is_some() {
            total = total.saturating_add(list.frontier_bound());
        }
    }
    total >= required
}

/// Finishes the query on the one list left: no frontiers to order or sum, so each block is either
/// skipped whole or scored posting by posting, with the frontier read once per block.
#[inline(always)]
fn drain<R: PostingReader, S: Scorer>(
    list: &mut QueryList<R, S>,
    kept: &mut Kept,
) -> Result<(), CorruptPostings> {
    // One buffer for every block: clearing a fresh one per block measured about 4% of a
    // one-term query in wasm.
    let mut block = [Posting::new(0, 0); BLOCK_POSTINGS];
    while list.frontier().is_some() {
        let Threshold::Required(required) = kept.threshold() else {
            break;
        };
        if list.frontier_bound() >= required {
            // The requirement only rises as hits enter, so it is recomputed only then.
            let mut required = required;
            list.take_block(&mut block, |hit| {
                kept.admit_above(&mut required, hit);
            })?;
            continue;
        }
        let Some(next) = list.next_block() else {
            break;
        };
        list.skip_to(next)?;
    }
    Ok(())
}
