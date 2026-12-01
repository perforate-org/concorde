//! Block impacts: per docid block, the largest tf and the smallest norm among a term's postings.
//!
//! A block-max bound must hold for every posting in the block, yet BM25's contribution depends
//! on query-time statistics (document count, average length) that change as documents arrive.
//! A stored score bound would go stale; the pair (max tf, min norm) does not. Contributions grow
//! with tf and shrink with length, so the score of that pair, computed with the statistics of
//! the query, bounds every posting in the block. Deleting documents keeps the pair an upper
//! bound, since it then covers a superset of the live postings.
//!
//! The table is dense over docid blocks ([`concorde_index::docid_block`]), two bytes a block:
//!
//! ```text
//! [max_tf: u8][min_norm: u8]  for block 0, 1, 2, ...
//! ```
//!
//! A block with no postings stores `[0, 255]`, whose score is 0.

use crate::norm::FieldNorm;
use alloc::vec::Vec;
use concorde_index::docid_block;
use core::fmt;

/// The postings of one docid block, summarized for bounding: no posting there has a larger tf or
/// a smaller norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Impact {
    max_tf: u8,
    min_norm: FieldNorm,
}

impl Impact {
    /// Bytes one block takes in a stored table.
    pub const BYTES: usize = 2;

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

    /// The block's bytes in a stored table, for a store that rewrites one block in place.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; Self::BYTES] {
        [self.max_tf, self.min_norm.to_byte()]
    }

    /// The impact stored as one block's `bytes`.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; Self::BYTES]) -> Self {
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

/// A stored impact table whose length is not a whole number of blocks.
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
            "impact table of {} bytes is not a whole number of {}-byte blocks",
            self.len,
            Impact::BYTES
        )
    }
}

impl core::error::Error for CorruptImpacts {}

/// A term's impact table, read from stored bytes.
#[derive(Clone, Copy, Debug)]
pub struct Impacts<'a> {
    bytes: &'a [u8],
}

impl<'a> Impacts<'a> {
    /// The table stored as `bytes`.
    ///
    /// # Errors
    ///
    /// [`CorruptImpacts`] when `bytes` is not a whole number of blocks.
    pub const fn new(bytes: &'a [u8]) -> Result<Self, CorruptImpacts> {
        if !bytes.len().is_multiple_of(Impact::BYTES) {
            return Err(CorruptImpacts { len: bytes.len() });
        }
        Ok(Self { bytes })
    }

    /// The impact of docid block `block`, or `None` past the table, where nothing is known.
    #[must_use]
    pub fn get(self, block: usize) -> Option<Impact> {
        let at = block.checked_mul(Impact::BYTES)?;
        let block = self.bytes.get(at..at.checked_add(Impact::BYTES)?)?;
        block.first_chunk().copied().map(Impact::from_bytes)
    }
}

/// A term's impact table under construction, grown as postings arrive.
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
    /// [`CorruptImpacts`] when `bytes` is not a whole number of blocks.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CorruptImpacts> {
        let _valid = Impacts::new(&bytes)?;
        Ok(Self { bytes })
    }

    /// Covers a posting of `docid` with frequency `tf` in a document of norm `norm`. Postings
    /// may arrive in any order.
    pub fn record(&mut self, docid: u32, tf: u8, norm: FieldNorm) {
        let Some(at) = docid_block(docid).checked_mul(Impact::BYTES) else {
            return;
        };
        let Some(end) = at.checked_add(Impact::BYTES) else {
            return;
        };
        while self.bytes.len() < end {
            self.bytes.extend_from_slice(&Impact::EMPTY.to_bytes());
        }
        if let Some(block) = self
            .bytes
            .get_mut(at..end)
            .and_then(|b| b.first_chunk_mut::<{ Impact::BYTES }>())
        {
            *block = Impact::from_bytes(*block).covering(tf, norm).to_bytes();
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
        Impacts { bytes: &self.bytes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn records_max_tf_and_min_norm_per_block() {
        let mut buf = ImpactsBuf::new();
        buf.record(300, 2, FieldNorm::from_len(10));
        buf.record(260, 5, FieldNorm::from_len(40));
        buf.record(5, 1, FieldNorm::from_len(3));
        assert_eq!(buf.as_bytes(), [1, 3, 0, 255, 5, 10]);
        let impacts = buf.impacts();
        let third = impacts.get(2).unwrap();
        assert_eq!(
            (third.max_tf(), third.min_norm()),
            (5, FieldNorm::from_len(10))
        );
        assert_eq!(impacts.get(3), None);
        assert_eq!(impacts.get(usize::MAX), None);
        assert_eq!(ImpactsBuf::from_bytes(buf.as_bytes().to_vec()), Ok(buf));
    }

    #[test]
    fn one_block_round_trips_and_widens() {
        let empty = Impact::EMPTY;
        assert_eq!(empty.to_bytes(), [0, 255]);
        let impact = empty
            .covering(3, FieldNorm::from_len(20))
            .covering(1, FieldNorm::from_len(5));
        assert_eq!(
            (impact.max_tf(), impact.min_norm()),
            (3, FieldNorm::from_len(5))
        );
        assert_eq!(Impact::from_bytes(impact.to_bytes()), impact);
        let mut buf = ImpactsBuf::new();
        buf.record(0, 3, FieldNorm::from_len(20));
        buf.record(1, 1, FieldNorm::from_len(5));
        assert_eq!(buf.as_bytes(), impact.to_bytes());
    }

    #[test]
    fn odd_tables_are_corrupt() {
        let err = Impacts::new(&[1, 2, 3]).unwrap_err();
        assert_eq!(err.bytes(), 3);
        assert_eq!(
            err.to_string(),
            "impact table of 3 bytes is not a whole number of 2-byte blocks"
        );
        assert_eq!(
            ImpactsBuf::from_bytes(alloc::vec![0]),
            Err(CorruptImpacts { len: 1 })
        );
    }
}
