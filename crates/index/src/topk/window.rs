//! One window of docids scored at once: the essential lists' postings in it summed into
//! per-docid accumulators, list by list, then the documents held probed and offered in docid
//! order.

use super::kept::{Kept, Threshold};
use super::{Hit, QueryList, probe};
use crate::error::CorruptPostings;
use crate::posting::PostingReader;
use crate::score::Scorer;
use alloc::vec::Vec;
use core::ops::ControlFlow;

/// Docids a window spans; a multiple of 64. 1024 to 16384 measured alike; 4096 keeps the
/// accumulators at 16 KiB.
const WINDOW_DOCIDS: u32 = 4096;

/// Accumulators for one window of docids, reused for every window of a query.
#[derive(Debug)]
pub(super) struct Window {
    /// The essential contributions summed so far, by docid offset in the window.
    scores: Vec<u32>,
    /// One bit per docid offset that some essential list holds.
    seen: Vec<u64>,
    /// Docids the next window spans: doubling from 64 up to [`WINDOW_DOCIDS`].
    span: u32,
}

impl Window {
    /// Empty accumulators; the first window spans 64 docids.
    pub(super) fn new() -> Self {
        let docids = usize::try_from(WINDOW_DOCIDS).unwrap_or(usize::MAX);
        Self {
            scores: alloc::vec![0; docids],
            seen: alloc::vec![0; docids.div_ceil(64)],
            span: 64,
        }
    }

    /// Scores every docid the `essential` lists hold in the window that starts at their earliest
    /// frontier, list by list, then completes each in docid order with what the `probed` lists
    /// hold for it ([`probe`]) and offers it; breaks once no remaining document can enter the
    /// heap.
    ///
    /// The requirement at the window's start can only have marked fewer lists non-essential than
    /// a later one would, never more, so every document that can qualify is scored in full.
    #[inline(always)]
    pub(super) fn run<R: PostingReader, S: Scorer>(
        &mut self,
        probed: &mut [QueryList<R, S>],
        essential: &mut [QueryList<R, S>],
        below: &[u32],
        kept: &mut Kept,
    ) -> Result<ControlFlow<()>, CorruptPostings> {
        let Some(start) = essential.iter().filter_map(QueryList::frontier).min() else {
            return Ok(ControlFlow::Break(()));
        };
        let Threshold::Required(required) = kept.threshold() else {
            return Ok(ControlFlow::Break(()));
        };
        let end = start.saturating_add(self.span.saturating_sub(1));
        // The first windows are short so the heap fills, and the lists it leaves out stop being
        // essential, before a whole window of a frequent list is decoded.
        self.span = self.span.saturating_mul(2).min(WINDOW_DOCIDS);
        // What the lists can add to a docid of the window: the probed ones and the essential
        // ones holding postings in it.
        let probed_bound = below.get(probed.len()).copied().unwrap_or(u32::MAX);
        let all = essential
            .iter()
            .filter(|list| list.frontier().is_some_and(|docid| docid <= end))
            .fold(probed_bound, |sum, list| {
                sum.saturating_add(list.list_bound())
            });
        for list in essential.iter_mut() {
            let others = all.saturating_sub(list.list_bound());
            self.gather(list, start, end, required.saturating_sub(others))?;
        }
        self.drain(|offset, score| {
            let Threshold::Required(required) = kept.threshold() else {
                return Ok(ControlFlow::Break(()));
            };
            let docid = start.wrapping_add(offset);
            if let Some(score) = probe(probed, below, docid, score, required)? {
                kept.offer(Hit { score, docid });
            }
            Ok(ControlFlow::Continue(()))
        })
    }

    /// Adds the postings `list` holds from `start` through `end` to the window, skipping its
    /// blocks whose bound falls short of `needed`, what the list must add to a document for it
    /// to qualify whatever the other lists add. A document whose skipped posting is missing from
    /// the window scores less than its true score, which was already too little to qualify.
    #[inline(always)]
    fn gather<R: PostingReader, S: Scorer>(
        &mut self,
        list: &mut QueryList<R, S>,
        start: u32,
        end: u32,
        needed: u32,
    ) -> Result<(), CorruptPostings> {
        // Past the window, or nowhere when the window ends at the last docid; the postings
        // there are then added, which costs only time.
        let past = end.checked_add(1);
        while let Some(docid) = list.frontier()
            && docid <= end
        {
            if list.frontier_bound() < needed
                && let Some(past) = past
            {
                let next = list.next_block().map_or(past, |next| next.min(past));
                list.skip_to(next)?;
                continue;
            }
            let score = list.take()?;
            self.add(docid.wrapping_sub(start), score);
        }
        Ok(())
    }

    /// Hands each docid offset the window holds and its score to `each`, in ascending order,
    /// until `each` breaks or fails, and leaves the window empty either way.
    #[inline(always)]
    fn drain(
        &mut self,
        mut each: impl FnMut(u32, u32) -> Result<ControlFlow<()>, CorruptPostings>,
    ) -> Result<ControlFlow<()>, CorruptPostings> {
        let Self { scores, seen, .. } = self;
        let offsets = seen
            .iter_mut()
            .zip((0u32..).step_by(64))
            .flat_map(|(word, base)| {
                Bits(core::mem::take(word)).map(move |bit| base.saturating_add(bit))
            });
        let mut flow = Ok(ControlFlow::Continue(()));
        for offset in offsets {
            let score = usize::try_from(offset)
                .ok()
                .and_then(|at| scores.get_mut(at))
                .map_or(0, core::mem::take);
            if matches!(flow, Ok(ControlFlow::Continue(()))) {
                flow = each(offset, score);
            }
        }
        flow
    }

    /// Adds `score` to the docid at `offset` in the window.
    #[inline(always)]
    fn add(&mut self, offset: u32, score: u32) {
        let Ok(at) = usize::try_from(offset) else {
            return;
        };
        if let Some(slot) = self.scores.get_mut(at) {
            *slot = slot.saturating_add(score);
        }
        if let Some(word) = self.seen.get_mut(at >> 6) {
            *word |= 1u64.wrapping_shl(offset & 63);
        }
    }
}

/// The positions of a word's set bits, lowest first.
struct Bits(u64);

impl Iterator for Bits {
    type Item = u32;

    #[inline(always)]
    fn next(&mut self) -> Option<u32> {
        if self.0 == 0 {
            return None;
        }
        let bit = self.0.trailing_zeros();
        self.0 &= self.0.wrapping_sub(1);
        Some(bit)
    }
}
