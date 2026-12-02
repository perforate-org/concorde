//! Logical blocks: the 128-posting granularity shared by the skip index and block-max bounds.
//!
//! A list is blocked by *position*: postings `0..128`, `128..256`, and so on. The skip index has
//! an entry per block, and a block-max bound table an entry per block, indexed by
//! [`posting_block`]. Blocking by position rather than by docid keeps a bound table as long as
//! the list divided by 128, whatever docids the list spans: a list of 100 postings scattered over
//! a million documents needs one bound, not one per stretch of docids it touches.

/// Postings per block.
pub const LOGICAL_BLOCK_SIZE: u32 = 1 << BLOCK_SHIFT;

/// [`LOGICAL_BLOCK_SIZE`] as a buffer length.
pub(crate) const BLOCK_POSTINGS: usize = 1 << BLOCK_SHIFT;

/// `log2(LOGICAL_BLOCK_SIZE)`: blocks are found by shifting, never by dividing.
const BLOCK_SHIFT: u32 = 7;

/// The block holding the posting at `position` (0-based) of its list: its index in a block-max
/// bound table.
#[must_use]
pub fn posting_block(position: u32) -> usize {
    // Lossless wherever `usize` has 32 bits; a narrower target saturates past every table.
    usize::try_from(position >> BLOCK_SHIFT).unwrap_or(usize::MAX)
}

/// Skip blocks covering a list of `postings` postings.
pub(crate) const fn blocks_for(postings: u32) -> u32 {
    postings.div_ceil(LOGICAL_BLOCK_SIZE)
}

/// The position of the first posting of skip block `block`, or `None` past `u32::MAX`.
pub(crate) const fn block_start(block: u32) -> Option<u32> {
    block.checked_mul(LOGICAL_BLOCK_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_arithmetic() {
        assert_eq!(posting_block(0), 0);
        assert_eq!(posting_block(127), 0);
        assert_eq!(posting_block(128), 1);
        assert_eq!(posting_block(u32::MAX), 0x01FF_FFFF);
        assert_eq!(blocks_for(0), 0);
        assert_eq!(blocks_for(1), 1);
        assert_eq!(blocks_for(128), 1);
        assert_eq!(blocks_for(129), 2);
        assert_eq!(block_start(2), Some(256));
        assert_eq!(block_start(u32::MAX), None);
    }
}

/// Proofs over every input (`cargo kani`).
#[cfg(kani)]
mod proofs {
    use super::*;

    /// A block holds exactly the 128 positions from its start.
    #[kani::proof]
    fn a_block_starts_at_its_first_position() {
        let position: u32 = kani::any();
        let block = u32::try_from(posting_block(position)).unwrap();
        let start = block_start(block).unwrap();
        assert!(start <= position && position - start < LOGICAL_BLOCK_SIZE);
        assert!(blocks_for(position.saturating_add(1)) == block + 1);
    }
}
