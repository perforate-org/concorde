//! The scoring contract between a ranking model and the top-k driver.
//!
//! The driver sums integer contributions and prunes with per-block upper bounds; it never knows
//! the model. A [`Scorer`] supplies both for one query term: what a posting contributes, and the
//! most any posting in a block of the term's list ([`posting_block`](crate::posting_block()))
//! can contribute. The driver trusts the bound: a posting scoring above its block's bound may be
//! skipped.
//!
//! [`TfScorer`] is the model-free scorer: a constant weight plus a tf→part table, with block
//! bounds precomputed by the caller. A model whose contribution depends on the document as well
//! (BM25's length normalization) implements [`Scorer`] itself.

use crate::posting::Posting;
use core::fmt;

/// What one query term's postings contribute to a document's score.
///
/// [`Self::block_bound`] must bound [`Self::score`] for every posting of the term's list in that
/// block; the driver skips blocks whose bounds cannot beat its current top k, so a bound that is
/// too low loses hits, and one that is too high only prunes less. The driver asks only for the
/// blocks of the list's postings, in ascending order, so a scorer may read its bounds with a
/// cursor.
pub trait Scorer {
    /// The contribution of `posting` to its document's score.
    fn score(&self, posting: Posting) -> u32;

    /// An upper bound on [`Self::score`] over the postings in block `block` of the list.
    fn block_bound(&mut self, block: usize) -> u32;

    /// An upper bound on [`Self::score`] over every posting of the list. The driver leaves a
    /// term out of the candidates once the bounds of it and of every weaker term together
    /// cannot beat its current top k (`MaxScore`), so a bound that is too low loses hits.
    fn list_bound(&self) -> u32;
}

/// The contribution of a posting by its term frequency, built by the scoring layer. Lists that
/// store no frequencies report tf 1.
#[derive(Clone, PartialEq, Eq)]
pub struct TfParts([u32; 256]);

impl TfParts {
    /// A table whose entry `tf` is the part a posting of that frequency adds.
    #[must_use]
    pub const fn new(parts: [u32; 256]) -> Self {
        Self(parts)
    }

    /// The part a posting of frequency `tf` adds.
    #[must_use]
    pub fn part(&self, tf: u8) -> u32 {
        self.0.get(usize::from(tf)).copied().unwrap_or(0)
    }
}

impl fmt::Debug for TfParts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TfParts").finish_non_exhaustive()
    }
}

/// A scorer by term frequency alone: each posting contributes a constant weight plus its tf's
/// part, saturating at `u32::MAX`.
#[derive(Clone, Copy, Debug)]
pub struct TfScorer<'a> {
    weight: u32,
    parts: &'a TfParts,
    block_bounds: &'a [u32],
}

impl<'a> TfScorer<'a> {
    /// A scorer adding `weight` plus `parts`' entry for each posting's tf.
    ///
    /// `block_bounds[b]` bounds the contribution of any posting in block `b` of the list; a block past
    /// the table's end is unbounded, which only disables pruning there.
    #[must_use]
    pub const fn new(weight: u32, parts: &'a TfParts, block_bounds: &'a [u32]) -> Self {
        Self {
            weight,
            parts,
            block_bounds,
        }
    }
}

impl Scorer for TfScorer<'_> {
    #[inline]
    fn score(&self, posting: Posting) -> u32 {
        self.weight.saturating_add(self.parts.part(posting.tf()))
    }

    #[inline]
    fn block_bound(&mut self, block: usize) -> u32 {
        self.block_bounds.get(block).copied().unwrap_or(u32::MAX)
    }

    fn list_bound(&self) -> u32 {
        let part = self.parts.0.iter().copied().max().unwrap_or(0);
        self.weight.saturating_add(part)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tf_scorer_adds_weight_and_part() {
        let parts = TfParts::new(core::array::from_fn(|tf| u32::try_from(tf).unwrap_or(0)));
        let mut scorer = TfScorer::new(10, &parts, &[7]);
        assert_eq!(scorer.score(Posting::new(3, 4)), 14);
        assert_eq!(
            TfScorer::new(u32::MAX, &parts, &[]).score(Posting::new(0, 9)),
            u32::MAX
        );
        assert_eq!(scorer.block_bound(0), 7);
        assert_eq!(scorer.block_bound(1), u32::MAX);
        assert_eq!(scorer.list_bound(), 10 + 255);
    }
}
