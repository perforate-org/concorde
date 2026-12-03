//! The hits kept so far and what a candidate must score to join them.

use super::Hit;
use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Reverse;

/// What a candidate must score to enter the heap.
#[derive(Clone, Copy, Debug)]
pub(super) enum Threshold {
    /// The heap is full: a candidate must score at least this.
    Required(u32),
    /// The worst kept hit scores `u32::MAX`: nothing can beat it.
    Unbeatable,
}

/// The best hits so far: a bounded heap whose top is the worst kept hit.
#[derive(Debug)]
pub(super) struct Kept {
    heap: BinaryHeap<Reverse<Hit>>,
    k: usize,
    /// What a hit must score to be kept at all.
    floor: u32,
}

impl Kept {
    /// Room for the `k` best hits scoring at least `floor`, with `capacity` reserved.
    pub(super) fn new(capacity: usize, k: usize, floor: u32) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(capacity),
            k,
            floor,
        }
    }

    /// The kept hits, best first.
    pub(super) fn into_hits(self) -> Vec<Hit> {
        let mut hits: Vec<Hit> = self.heap.into_iter().map(|Reverse(hit)| hit).collect();
        hits.sort_unstable_by_key(|&hit| Reverse(hit));
        hits
    }

    /// What a candidate must score to be kept. Every kept hit scores at least the floor, so a
    /// full heap's requirement is already above it.
    #[inline(always)]
    pub(super) fn threshold(&self) -> Threshold {
        match self.heap.peek() {
            // Candidates arrive in docid order, so a tie with the worst hit loses: a candidate
            // must score strictly more.
            Some(Reverse(worst)) if self.heap.len() >= self.k => worst
                .score
                .checked_add(1)
                .map_or(Threshold::Unbeatable, Threshold::Required),
            // Room in the heap: anything reaching the floor enters (a floor of 0 admits
            // everything).
            Some(_) | None => Threshold::Required(self.floor),
        }
    }

    /// Keeps `hit` when it reaches the floor and the heap has room or it beats the worst kept
    /// hit.
    #[inline(always)]
    pub(super) fn offer(&mut self, hit: Hit) {
        if hit.score >= self.floor {
            self.admit(hit);
        }
    }

    /// Keeps `hit` when it scores at least `required`, the heap's requirement, and then raises
    /// `required` to the heap's new one.
    #[inline(always)]
    pub(super) fn admit_above(&mut self, required: &mut u32, hit: Hit) {
        if hit.score < *required {
            return;
        }
        self.admit(hit);
        *required = match self.threshold() {
            Threshold::Required(required) => required,
            Threshold::Unbeatable => u32::MAX,
        };
    }

    /// Keeps `hit` when the heap has room or it beats the worst kept hit.
    #[inline(always)]
    fn admit(&mut self, hit: Hit) {
        if self.heap.len() < self.k {
            self.heap.push(Reverse(hit));
        } else if let Some(mut worst) = self.heap.peek_mut()
            // Hits arrive in docid order, so a tie with the worst kept hit loses to it.
            && hit.score > worst.0.score
        {
            *worst = Reverse(hit);
        }
    }
}
