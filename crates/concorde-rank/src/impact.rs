//! Block impacts: per block of a term's list, the largest tf and the smallest norm among its
//! postings.
//!
//! A block-max bound must hold for every posting in the block, yet BM25's contribution depends
//! on query-time statistics (document count, average length) that change as documents arrive.
//! A stored score bound would go stale; the pair (max tf, min norm) does not. Contributions grow
//! with tf and shrink with length, so the score of that pair, computed with the statistics of
//! the query, bounds every posting in the block. Deleting documents keeps the pair an upper
//! bound, since it then covers a superset of the live postings.
//!
//! A table has one entry per block of the term's posting list
//! ([`concorde_index::posting_block`]: postings `0..128`, `128..256`, ...), in block order:
//!
//! ```text
//! [max_tf: u8][min_norm: u8]  for each block of 128 postings
//! ```
//!
//! Blocks are positional, so an entry needs no block number and a lookup is an index: a table
//! is two bytes per 128 postings whatever docids the list spans. The top-k driver applies a
//! block's bound up to the block's last docid, which the posting list's own skip index knows.

use crate::norm::FieldNorm;
use alloc::vec::Vec;
use concorde_index::posting_block;
use core::fmt;

/// The postings of one block, summarized for bounding: no posting there has a larger tf or
/// a smaller norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Impact {
    max_tf: u8,
    min_norm: FieldNorm,
}

impl Impact {
    /// Bytes of an entry's impact, after its gap.
    const BYTES: usize = 2;

    /// The impact of a block with no postings, whose score is 0.
    pub const EMPTY: Self = Self {
        max_tf: 0,
        min_norm: FieldNorm::LONGEST,
    };

    /// The impact of a block that also holds a posting with frequency `tf` in a document of norm
    /// `norm`.
    #[must_use]
    pub fn covering(self, tf: u8, norm: FieldNorm) -> Self {
        Self {
            max_tf: self.max_tf.max(tf),
            min_norm: self.min_norm.min(norm),
        }
    }

    const fn to_bytes(self) -> [u8; Self::BYTES] {
        [self.max_tf, self.min_norm.to_byte()]
    }

    const fn from_bytes(bytes: [u8; Self::BYTES]) -> Self {
        let [max_tf, norm] = bytes;
        Self {
            max_tf,
            min_norm: FieldNorm::from_byte(norm),
        }
    }

    /// The largest term frequency in the block.
    #[must_use]
    pub const fn max_tf(self) -> u8 {
        self.max_tf
    }

    /// The smallest document norm in the block.
    #[must_use]
    pub const fn min_norm(self) -> FieldNorm {
        self.min_norm
    }
}

/// A stored impact table that does not decode as whole entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CorruptImpacts {
    len: usize,
}

impl CorruptImpacts {
    /// The size of the damaged table.
    #[must_use]
    pub const fn bytes(self) -> usize {
        self.len
    }
}

impl fmt::Display for CorruptImpacts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "impact table of {} bytes does not decode as whole entries",
            self.len
        )
    }
}

impl core::error::Error for CorruptImpacts {}

/// Whether `bytes` is whole entries.
const fn check(bytes: &[u8]) -> Result<(), CorruptImpacts> {
    if bytes.len().is_multiple_of(Impact::BYTES) {
        Ok(())
    } else {
        Err(CorruptImpacts { len: bytes.len() })
    }
}

/// A term's impact table, read from stored bytes.
#[derive(Clone, Copy, Debug)]
pub struct Impacts<'a> {
    table: &'a [u8],
}

impl<'a> Impacts<'a> {
    /// The table stored as `bytes`.
    ///
    /// # Errors
    ///
    /// [`CorruptImpacts`] when `bytes` does not decode as whole entries.
    pub fn new(bytes: &'a [u8]) -> Result<Self, CorruptImpacts> {
        check(bytes)?;
        Ok(Self { table: bytes })
    }

    /// The impact of block `block` of the list; `None` past the table's end, where nothing is
    /// known.
    #[must_use]
    pub fn get(&self, block: usize) -> Option<Impact> {
        let at = block.checked_mul(Impact::BYTES)?;
        let bytes = self.table.get(at..at.checked_add(Impact::BYTES)?)?;
        Some(Impact::from_bytes(*bytes.first_chunk()?))
    }
}

/// A term's impact table under construction, grown as postings are written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpactsBuf {
    bytes: Vec<u8>,
}

impl ImpactsBuf {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    /// A table to extend, from its stored bytes.
    ///
    /// # Errors
    ///
    /// [`CorruptImpacts`] when `bytes` does not decode as whole entries.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CorruptImpacts> {
        check(&bytes)?;
        Ok(Self { bytes })
    }

    /// Covers the posting at `position` (0-based) of the term's list, with frequency `tf` in a
    /// document of norm `norm`. Blocks before the posting's that hold no entry yet read as
    /// [`Impact::EMPTY`] until their postings are recorded.
    pub fn record(&mut self, position: u32, tf: u8, norm: FieldNorm) {
        let block = posting_block(position);
        let Some(at) = block.checked_mul(Impact::BYTES) else {
            return;
        };
        let Some(end) = at.checked_add(Impact::BYTES) else {
            return;
        };
        while self.bytes.len() < end {
            self.bytes.extend_from_slice(&Impact::EMPTY.to_bytes());
        }
        if let Some(stored) = self
            .bytes
            .get_mut(at..end)
            .and_then(|bytes| bytes.first_chunk_mut::<{ Impact::BYTES }>())
        {
            *stored = Impact::from_bytes(*stored).covering(tf, norm).to_bytes();
        }
    }

    /// The table as stored.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The table for reading.
    #[must_use]
    pub fn impacts(&self) -> Impacts<'_> {
        Impacts { table: &self.bytes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn one_entry_per_block_of_postings() {
        let mut buf = ImpactsBuf::new();
        buf.record(0, 1, FieldNorm::from_len(3));
        buf.record(1, 2, FieldNorm::from_len(10));
        buf.record(200, 5, FieldNorm::from_len(40));
        // Block 0 covers positions 0 and 1; block 1 position 200.
        assert_eq!(buf.as_bytes(), [2, 3, 5, 40]);
        let impacts = buf.impacts();
        let second = impacts.get(1).unwrap();
        assert_eq!(
            (second.max_tf(), second.min_norm()),
            (5, FieldNorm::from_len(40))
        );
        assert_eq!(impacts.get(0).unwrap().max_tf(), 2);
        assert_eq!(impacts.get(2), None);
        assert_eq!(impacts.get(usize::MAX), None);
        assert_eq!(ImpactsBuf::from_bytes(buf.as_bytes().to_vec()), Ok(buf));
    }

    #[test]
    fn a_skipped_block_reads_empty_until_recorded() {
        let mut buf = ImpactsBuf::new();
        buf.record(300, 1, FieldNorm::from_len(8));
        assert_eq!(buf.impacts().get(1), Some(Impact::EMPTY));
        buf.record(130, 4, FieldNorm::from_len(2));
        assert_eq!(buf.impacts().get(1).unwrap().max_tf(), 4);
        assert_eq!(buf.as_bytes().len(), 3 * Impact::BYTES);
    }

    #[test]
    fn one_block_widens() {
        let impact = Impact::EMPTY
            .covering(3, FieldNorm::from_len(20))
            .covering(1, FieldNorm::from_len(5));
        assert_eq!(
            (impact.max_tf(), impact.min_norm()),
            (3, FieldNorm::from_len(5))
        );
        assert_eq!(Impact::from_bytes(impact.to_bytes()), impact);
        assert_eq!(Impact::EMPTY.to_bytes(), [0, 255]);
    }

    #[test]
    fn damaged_tables_are_corrupt() {
        for damaged in [&[1u8][..], &[0, 1, 2]] {
            let err = Impacts::new(damaged).unwrap_err();
            assert_eq!(err.bytes(), damaged.len());
        }
        assert_eq!(
            Impacts::new(&[1]).unwrap_err().to_string(),
            "impact table of 1 bytes does not decode as whole entries"
        );
        assert_eq!(
            ImpactsBuf::from_bytes(alloc::vec![0]),
            Err(CorruptImpacts { len: 1 })
        );
        assert!(Impacts::new(&[]).unwrap().get(0).is_none());
    }
}

/// Proofs over every input (`cargo kani`).
#[cfg(kani)]
mod proofs {
    use super::*;

    /// Any bytes either fail to open or answer every lookup, inside the table exactly.
    #[kani::proof]
    fn reading_any_table_is_total() {
        let bytes: [u8; 6] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        if let Ok(impacts) = Impacts::new(&bytes[..len]) {
            let block: usize = kani::any();
            assert!(impacts.get(block).is_some() == (block < len / Impact::BYTES));
        }
    }
}
