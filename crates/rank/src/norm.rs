//! Document-length norms: one byte per document, the length quantized on a log scale.
//!
//! A ranking model that normalizes by length needs each matched document's length at query time,
//! and reads it once per scored posting, so it is stored as one byte per docid. The byte keeps
//! lengths below [`EXACT`] exactly and above it a 4-bit-mantissa floating point value (the scheme
//! of Lucene's `SmallFloat.intToByte4`): relative error under 1/8, monotone, and lengths up to
//! `2^31 - 1` fit. Longer lengths saturate.
//!
//! ```text
//! byte  0 ..= 23     length = byte
//! byte 24 ..= 255    length = 24 + m·2^s, m the 4-bit mantissa, s the shift in the byte
//! ```
//!
//! Decoding gives the *shortest* length of the byte's bucket. Both directions are monotone, so a
//! bound computed from the smallest norm in a block bounds every document there.

use core::fmt;

use crate::stats::CollectionStats;

/// Lengths encoded exactly; longer ones are bucketed.
const EXACT: u32 = 24;

/// Mantissa bits stored below the shift.
const MANTISSA_BITS: u32 = 3;

/// The mantissa mask, without its implicit leading bit.
const MANTISSA_MASK: u32 = (1 << MANTISSA_BITS) - 1;

/// A document's length, quantized to one byte. Orders as the lengths do.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldNorm(u8);

impl FieldNorm {
    /// The norm of the shortest documents (length 0).
    pub const SHORTEST: Self = Self(0);

    /// The norm of the longest documents; also what an unknown document reads as.
    pub const LONGEST: Self = Self(u8::MAX);

    /// The norm of a document of `len` tokens.
    #[must_use]
    pub fn from_len(len: u32) -> Self {
        let byte = len.checked_sub(EXACT).map_or(len, |excess| {
            let bits = u32::BITS.saturating_sub(excess.leading_zeros());
            let code = bits
                .checked_sub(MANTISSA_BITS.saturating_add(1))
                .map_or(excess, |shift| {
                    ((excess >> shift) & MANTISSA_MASK).saturating_add(shift.saturating_add(1) << 3)
                });
            EXACT.saturating_add(code)
        });
        // Past 255 only for lengths of 2^31 and more, which saturate.
        Self(u8::try_from(byte).unwrap_or(u8::MAX))
    }

    /// The norm stored as `byte`.
    #[must_use]
    pub const fn from_byte(byte: u8) -> Self {
        Self(byte)
    }

    /// The byte to store.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        self.0
    }

    /// The shortest length with this norm.
    #[must_use]
    pub fn len(self) -> u32 {
        let byte = u32::from(self.0);
        let Some(code) = byte.checked_sub(EXACT) else {
            return byte;
        };
        let mantissa = code & MANTISSA_MASK;
        let excess = (code >> 3).checked_sub(1).map_or(mantissa, |shift| {
            mantissa.saturating_add(1 << MANTISSA_BITS) << shift
        });
        EXACT.saturating_add(excess)
    }

    /// Whether this is the norm of empty documents.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for FieldNorm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FieldNorm({} ≥ {})", self.0, self.len())
    }
}

/// Every document's norm, one byte per docid: a view over bytes the caller stores.
///
/// Norms are written once per docid. A bound built from a block's norms stays sound as
/// documents are deleted, but not if a stored norm is lowered afterwards.
#[derive(Clone, Copy, Debug)]
pub struct Norms<'a> {
    bytes: &'a [u8],
}

impl<'a> Norms<'a> {
    /// Norms where `bytes[docid]` is `docid`'s [`FieldNorm::to_byte`].
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    /// `docid`'s norm. A docid past the table reads as [`FieldNorm::LONGEST`], the norm that
    /// scores lowest, so a missing norm never scores above a block's bound.
    #[must_use]
    pub fn get(self, docid: u32) -> FieldNorm {
        usize::try_from(docid)
            .ok()
            .and_then(|at| self.bytes.get(at))
            .map_or(FieldNorm::LONGEST, |&byte| FieldNorm(byte))
    }

    /// The statistics of the documents `docids` alone, each as long as its norm says. One past
    /// the table counts as empty: a table no document has a token for need not be stored.
    #[must_use]
    pub fn collection(self, docids: impl IntoIterator<Item = u32>) -> CollectionStats {
        docids
            .into_iter()
            .fold(CollectionStats::default(), |mut sum, docid| {
                let norm = usize::try_from(docid)
                    .ok()
                    .and_then(|at| self.bytes.get(at));
                sum.add_doc(norm.map_or(0, |&byte| FieldNorm(byte).len()));
                sum
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_lengths_are_exact() {
        for len in 0..EXACT {
            assert_eq!(FieldNorm::from_len(len).len(), len);
        }
        assert!(FieldNorm::SHORTEST.is_empty());
        assert!(!FieldNorm::from_len(1).is_empty());
    }

    #[test]
    fn buckets_round_down_and_saturate() {
        assert_eq!(FieldNorm::from_len(24).to_byte(), 24);
        assert_eq!(FieldNorm::from_len(40), FieldNorm::from_len(41));
        assert_eq!(FieldNorm::from_len(41).len(), 40);
        assert_eq!(FieldNorm::from_len((1 << 31) - 1), FieldNorm::LONGEST);
        assert_eq!(FieldNorm::from_len(1 << 31), FieldNorm::LONGEST);
        assert_eq!(FieldNorm::from_len(u32::MAX), FieldNorm::LONGEST);
        assert_eq!(FieldNorm::LONGEST.len(), 24 + (15 << 27));
        assert_eq!(
            alloc::format!("{:?}", FieldNorm::from_len(5)),
            "FieldNorm(5 ≥ 5)"
        );
    }

    #[test]
    fn long_lengths_keep_four_significant_bits() {
        for (len, byte, floor) in [(100, 57, 96), (1000, 87, 984), (123_456, 143, 122_904)] {
            let norm = FieldNorm::from_len(len);
            assert_eq!((norm.to_byte(), norm.len()), (byte, floor));
        }
    }

    #[test]
    fn every_byte_round_trips() {
        for byte in 0..=u8::MAX {
            let norm = FieldNorm::from_byte(byte);
            assert_eq!(FieldNorm::from_len(norm.len()), norm);
            assert_eq!(norm.to_byte(), byte);
        }
    }

    #[test]
    fn missing_docids_read_longest() {
        let norms = Norms::new(&[3, 200]);
        assert_eq!(norms.get(1).to_byte(), 200);
        assert_eq!(norms.get(2), FieldNorm::LONGEST);
    }

    #[test]
    fn some_documents_make_a_collection_of_their_own() {
        let norms = Norms::new(&[3, 5, 57, 7]);
        assert_eq!(norms.collection(1..3), CollectionStats::new(2, 5 + 96));
        assert_eq!(
            norms.collection(3..6),
            CollectionStats::new(3, 7),
            "those past the table are empty"
        );
        assert_eq!(norms.collection(2..2), CollectionStats::default());
    }
}

/// Proofs over every input (`cargo kani`).
#[cfg(kani)]
mod proofs {
    use super::*;

    /// Encoding is monotone: a longer document never has a smaller norm.
    #[kani::proof]
    fn from_len_is_monotone() {
        let (a, b): (u32, u32) = (kani::any(), kani::any());
        kani::assume(a <= b);
        assert!(FieldNorm::from_len(a) <= FieldNorm::from_len(b));
    }

    /// Decoding gives a length no longer than the encoded one, and in the same bucket.
    #[kani::proof]
    fn len_is_the_bucket_floor() {
        let len: u32 = kani::any();
        let norm = FieldNorm::from_len(len);
        assert!(norm.len() <= len);
        assert!(FieldNorm::from_len(norm.len()) == norm);
    }
}
