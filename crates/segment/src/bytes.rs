//! Little-endian integers and LEB128 varints: the writer's `put_*` and the reader's [`Cursor`],
//! and [`compare`] for byte strings.
//!
//! Every read is bounded by its slice, so a damaged length or count is an error, never a read
//! past the end.

use crate::error::CorruptSegment;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// The bit of a varint byte that says another byte follows.
const CONTINUES: u8 = 0x80;

/// The most bytes a `u64` takes as LEB128.
const MAX_VARINT: usize = 10;

/// Orders byte strings as `<[u8]>::cmp` does, eight bytes at a time.
///
/// The slice order calls `memcmp`, which on `wasm32` compares a byte per step; keys and terms
/// are compared on every lookup, so this compares big-endian words instead.
pub(crate) fn compare(left: &[u8], right: &[u8]) -> Ordering {
    let (left_words, _) = left.as_chunks::<8>();
    let (right_words, _) = right.as_chunks::<8>();
    let mut same = 0_usize;
    for (left_word, right_word) in left_words.iter().zip(right_words) {
        let (left_word, right_word) = (
            u64::from_le_bytes(*left_word),
            u64::from_le_bytes(*right_word),
        );
        let differ = left_word ^ right_word;
        if differ != 0 {
            // The first differing byte is the lowest set one of the little-endian words.
            let shift = differ.trailing_zeros() & !7;
            return ((left_word >> shift) & 0xFF).cmp(&((right_word >> shift) & 0xFF));
        }
        same = same.saturating_add(8);
    }
    let left_tail = left.get(same..).unwrap_or_default();
    let right_tail = right.get(same..).unwrap_or_default();
    left_tail.cmp(right_tail)
}

/// Appends `value` as LEB128: seven bits per byte, low first, the top bit set on every byte but
/// the last.
pub(crate) fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(low_seven(value) | CONTINUES);
        value >>= 7;
    }
    out.push(low_seven(value));
}

/// The bytes `value` takes as LEB128.
pub(crate) fn varint_len(value: u64) -> usize {
    let bits = u64::BITS.saturating_sub(value.leading_zeros());
    usize::try_from(bits.div_ceil(7).max(1)).unwrap_or(MAX_VARINT)
}

/// The low seven bits of `value`.
fn low_seven(value: u64) -> u8 {
    u8::try_from(value & 0x7f).unwrap_or(0)
}

/// Appends a `usize` length or offset as LEB128.
pub(crate) fn put_len(out: &mut Vec<u8>, len: usize) {
    put_varint(out, u64::try_from(len).unwrap_or(u64::MAX));
}

/// Appends a length-prefixed byte string.
pub(crate) fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_len(out, bytes.len());
    out.extend_from_slice(bytes);
}

/// A forward reader over one section.
#[derive(Clone, Debug)]
pub(crate) struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// Where the next read starts.
    pub(crate) const fn offset(&self) -> usize {
        self.at
    }

    /// Whether every byte has been read.
    pub(crate) const fn is_done(&self) -> bool {
        self.at >= self.bytes.len()
    }

    /// Ends the read of a section that must hold nothing more.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Length`] when bytes are left.
    pub(crate) const fn finish(&self) -> Result<(), CorruptSegment> {
        if self.is_done() {
            Ok(())
        } else {
            Err(CorruptSegment::Length)
        }
    }

    /// The next `len` bytes.
    pub(crate) fn take(&mut self, len: usize) -> Result<&'a [u8], CorruptSegment> {
        let truncated = CorruptSegment::Truncated { offset: self.at };
        let end = self.at.checked_add(len).ok_or(truncated)?;
        let taken = self.bytes.get(self.at..end).ok_or(truncated)?;
        self.at = end;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], CorruptSegment> {
        let offset = self.at;
        self.take(N)?
            .try_into()
            .map_err(|_| CorruptSegment::Truncated { offset })
    }

    pub(crate) fn u8(&mut self) -> Result<u8, CorruptSegment> {
        let [byte] = self.array()?;
        Ok(byte)
    }

    pub(crate) fn u16(&mut self) -> Result<u16, CorruptSegment> {
        self.array().map(u16::from_le_bytes)
    }

    pub(crate) fn u32(&mut self) -> Result<u32, CorruptSegment> {
        self.array().map(u32::from_le_bytes)
    }

    pub(crate) fn u64(&mut self) -> Result<u64, CorruptSegment> {
        self.array().map(u64::from_le_bytes)
    }

    /// A LEB128 varint of at most ten bytes that fits a `u64`.
    #[inline]
    pub(crate) fn varint(&mut self) -> Result<u64, CorruptSegment> {
        // Lengths and counts mostly fit one byte.
        if let Some(&byte) = self.bytes.get(self.at)
            && byte & CONTINUES == 0
        {
            self.at = self.at.saturating_add(1);
            return Ok(u64::from(byte));
        }
        self.long_varint()
    }

    /// [`Self::varint`] past its one-byte shortcut.
    #[inline(never)]
    fn long_varint(&mut self) -> Result<u64, CorruptSegment> {
        let start = self.at;
        let bad = CorruptSegment::Varint { offset: start };
        let mut value = 0u64;
        for index in 0..MAX_VARINT {
            let byte = self.u8()?;
            let shift = u32::try_from(index).map_err(|_| bad)?.saturating_mul(7);
            let bits = u64::from(byte & 0x7f);
            let shifted = bits.checked_shl(shift).ok_or(bad)?;
            // The tenth byte carries the top bit of a `u64` alone.
            if shifted >> shift != bits {
                return Err(bad);
            }
            value |= shifted;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(bad)
    }

    /// A varint that fits a `u32`.
    pub(crate) fn varint_u32(&mut self) -> Result<u32, CorruptSegment> {
        let offset = self.at;
        u32::try_from(self.varint()?).map_err(|_| CorruptSegment::Varint { offset })
    }

    /// A varint that fits a `usize`.
    pub(crate) fn len(&mut self) -> Result<usize, CorruptSegment> {
        let offset = self.at;
        usize::try_from(self.varint()?).map_err(|_| CorruptSegment::Varint { offset })
    }

    /// A length-prefixed byte string.
    pub(crate) fn bytes(&mut self) -> Result<&'a [u8], CorruptSegment> {
        let len = self.len()?;
        self.take(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn compare_orders_as_slices_do(
            prefix in proptest::collection::vec(any::<u8>(), 0..20),
            left in proptest::collection::vec(any::<u8>(), 0..20),
            right in proptest::collection::vec(any::<u8>(), 0..20),
        ) {
            // A shared prefix makes the first difference land anywhere in a word.
            let left = [prefix.as_slice(), &left].concat();
            let right = [prefix.as_slice(), &right].concat();
            prop_assert_eq!(compare(&left, &right), left.cmp(&right));
            prop_assert_eq!(compare(&left, &left), Ordering::Equal);
        }
    }

    #[test]
    fn varints_round_trip_and_reject_overflow() {
        for value in [
            0,
            1,
            127,
            128,
            300,
            u64::from(u32::MAX),
            u64::MAX - 1,
            u64::MAX,
        ] {
            let mut out = Vec::new();
            put_varint(&mut out, value);
            let mut cursor = Cursor::new(&out);
            assert_eq!(cursor.varint(), Ok(value));
            assert!(cursor.is_done());
        }
        // Eleven continuation bytes, and a tenth byte above the top bit.
        assert!(Cursor::new(&[0x80; 11]).varint().is_err());
        let mut over = [0xff; 10];
        over[9] = 0x02;
        assert_eq!(
            Cursor::new(&over).varint(),
            Err(CorruptSegment::Varint { offset: 0 })
        );
        assert_eq!(
            Cursor::new(&[0x80]).varint(),
            Err(CorruptSegment::Truncated { offset: 1 })
        );
        for value in [0, 1, 127, 128, 16_383, 16_384, u64::MAX] {
            let mut out = Vec::new();
            put_varint(&mut out, value);
            assert_eq!(varint_len(value), out.len());
        }
        let mut big = Vec::new();
        put_varint(&mut big, u64::from(u32::MAX) + 1);
        assert!(Cursor::new(&big).varint_u32().is_err());
    }

    #[test]
    fn fixed_width_reads_are_little_endian_and_bounded() {
        let bytes = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut cursor = Cursor::new(&bytes);
        assert_eq!(cursor.u8(), Ok(1));
        assert_eq!(cursor.u16(), Ok(0x0302));
        assert_eq!(cursor.u32(), Ok(0x0706_0504));
        assert_eq!(cursor.offset(), 7);
        assert!(!cursor.is_done());
        assert_eq!(cursor.u64(), Err(CorruptSegment::Truncated { offset: 7 }));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Decoding never panics on any ten bytes and never reads past them.
    #[kani::proof]
    #[kani::unwind(12)]
    fn varint_decoding_is_total() {
        let bytes: [u8; MAX_VARINT] = kani::any();
        let mut cursor = Cursor::new(&bytes);
        let _decoded = cursor.varint();
        assert!(cursor.offset() <= MAX_VARINT);
    }

    /// Byte strings of up to seventeen bytes (two words and a tail) compare as slices do.
    #[kani::proof]
    #[kani::unwind(18)]
    fn compare_orders_as_slices_do() {
        let (left, right): ([u8; 17], [u8; 17]) = (kani::any(), kani::any());
        let (left_len, right_len): (usize, usize) = (kani::any(), kani::any());
        kani::assume(left_len <= 17 && right_len <= 17);
        let (left, right) = (&left[..left_len], &right[..right_len]);
        assert_eq!(compare(left, right), left.cmp(right));
    }

    /// Every `u64` round-trips.
    #[kani::proof]
    #[kani::unwind(12)]
    fn varints_round_trip() {
        let value: u64 = kani::any();
        let mut out = Vec::with_capacity(MAX_VARINT);
        put_varint(&mut out, value);
        assert!(out.len() <= MAX_VARINT);
        let mut cursor = Cursor::new(&out);
        assert_eq!(cursor.varint(), Ok(value));
        assert!(cursor.is_done());
    }
}
