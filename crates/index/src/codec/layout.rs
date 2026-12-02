//! The wire primitives under both list layouts: LEB128 varints, and how a posting's gap and
//! frequency share one.

use crate::error::CorruptPostings;
use alloc::vec::Vec;

/// Writes `value` as LEB128.
pub(super) fn write_leb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let low = value.to_le_bytes().first().map_or(0, |&byte| byte & 0x7F);
        value >>= 7;
        if value == 0 {
            out.push(low);
            return;
        }
        out.push(low | 0x80);
    }
}

/// The varint at the front of `window` and its length in bytes; `None` when it is longer than
/// five bytes or its fifth byte exceeds `top`, cases [`read_leb128`] reports.
#[inline(always)]
pub(super) fn leb128_in(window: &[u8; 6], top: u8) -> Option<(u64, usize)> {
    let mut value = 0u64;
    for (shift, (len, &byte)) in [0u32, 7, 14, 21, 28].into_iter().zip((1..).zip(window)) {
        // The fifth byte carries the top bits and ends the varint.
        if shift == 28 && byte > top {
            return None;
        }
        value |= u64::from(byte & 0x7F) << shift;
        if byte & 0x80 == 0 {
            return Some((value, len));
        }
    }
    None
}

/// The byte at `offset` of `data`, which must lie below `end`.
pub(super) fn byte_at(data: &[u8], offset: usize, end: usize) -> Result<u8, CorruptPostings> {
    data.get(offset)
        .copied()
        .filter(|_| offset < end)
        .ok_or(CorruptPostings::PayloadTruncated { offset })
}

/// The LEB128 value at `offset` of `data`, read below `end`, and the offset after it; its fifth
/// byte may not exceed `top`.
pub(super) fn read_leb128(
    data: &[u8],
    offset: usize,
    end: usize,
    top: u8,
) -> Result<(u64, usize), CorruptPostings> {
    let mut value = 0u64;
    let mut at = offset;
    for shift in [0, 7, 14, 21, 28] {
        let byte = byte_at(data, at, end)?;
        at = at.saturating_add(1);
        let bits = u64::from(byte & 0x7F);
        // The fifth byte carries the top bits and ends the varint.
        if shift == 28 && byte > top {
            break;
        }
        value |= bits << shift;
        if byte & 0x80 == 0 {
            return Ok((value, at));
        }
    }
    Err(CorruptPostings::VarintOverflow { offset })
}

/// Whether postings carry a term frequency byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    DocidsOnly,
    WithTf,
}

impl Layout {
    /// The largest fifth byte of a posting's varint: a gap fits 32 bits, a folded gap 33.
    pub(super) const fn varint_top(self) -> u8 {
        match self {
            Self::DocidsOnly => 0x0F,
            Self::WithTf => 0x1F,
        }
    }

    /// Writes one posting: its gap, and in the frequency layout its tf folded or after it.
    pub(super) fn write_posting(self, out: &mut Vec<u8>, gap: u32, tf: u8) {
        match self {
            Self::DocidsOnly => write_leb128(out, u64::from(gap)),
            Self::WithTf => {
                let single = tf == 1;
                write_leb128(out, u64::from(gap) << 1 | u64::from(single));
                if !single {
                    out.push(tf);
                }
            }
        }
    }

    /// Splits a posting whose varint is the one byte `byte` (below 0x80) into its gap, its tf
    /// (`next`, the byte after, when it is not folded in) and the bytes it takes.
    pub(super) fn split_byte(self, byte: u8, next: u8) -> (u32, u8, usize) {
        match self {
            Self::DocidsOnly => (u32::from(byte), 1, 1),
            Self::WithTf if byte & 1 == 1 => (u32::from(byte >> 1), 1, 1),
            Self::WithTf => (u32::from(byte >> 1), next, 2),
        }
    }

    /// Splits a posting's varint into its gap, and, when the frequency is folded in or absent,
    /// its tf; `Err(gap)` when a tf byte follows. `None` when the gap exceeds 32 bits.
    pub(super) fn split(self, value: u64) -> Option<Result<(u32, u8), u32>> {
        match self {
            Self::DocidsOnly => u32::try_from(value).ok().map(|gap| Ok((gap, 1))),
            Self::WithTf => {
                let gap = u32::try_from(value >> 1).ok()?;
                Some(if value & 1 == 1 {
                    Ok((gap, 1))
                } else {
                    Err(gap)
                })
            }
        }
    }
}

/// A layout fixed at compile time, so the decoder never branches on it per posting.
pub(super) trait Fixed {
    const LAYOUT: Layout;
}

/// [`Layout::DocidsOnly`] as a type.
#[derive(Clone, Copy, Debug)]
pub(super) struct DocidsOnly;

impl Fixed for DocidsOnly {
    const LAYOUT: Layout = Layout::DocidsOnly;
}

/// [`Layout::WithTf`] as a type.
#[derive(Clone, Copy, Debug)]
pub(super) struct WithTf;

impl Fixed for WithTf {
    const LAYOUT: Layout = Layout::WithTf;
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn the_varint_fast_path_agrees_with_the_checked_read(window in any::<[u8; 6]>()) {
            for top in [Layout::DocidsOnly.varint_top(), Layout::WithTf.varint_top()] {
                let checked = read_leb128(&window, 0, window.len(), top)
                    .ok()
                    .filter(|&(_, len)| len <= 5);
                prop_assert_eq!(leb128_in(&window, top), checked);
            }
        }
    }

    #[test]
    fn leb128_round_trips_at_every_width() {
        let top = Layout::WithTf.varint_top();
        for value in [
            0,
            1,
            127,
            128,
            16_383,
            16_384,
            1 << 21,
            1 << 28,
            u64::from(u32::MAX),
            (1 << 33) - 1,
        ] {
            let mut out = Vec::new();
            write_leb128(&mut out, value);
            assert_eq!(read_leb128(&out, 0, out.len(), top), Ok((value, out.len())));
            // One byte short of the end is a truncation.
            assert_eq!(
                read_leb128(&out, 0, out.len() - 1, top),
                Err(CorruptPostings::PayloadTruncated {
                    offset: out.len() - 1
                })
            );
        }
        // A 33-bit value overflows a plain gap.
        let mut out = Vec::new();
        write_leb128(&mut out, 1 << 32);
        let plain = Layout::DocidsOnly.varint_top();
        assert_eq!(
            read_leb128(&out, 0, out.len(), plain),
            Err(CorruptPostings::VarintOverflow { offset: 0 })
        );
    }

    #[test]
    fn a_folded_gap_splits_into_gap_and_tf() {
        assert_eq!(Layout::WithTf.split(7 << 1 | 1), Some(Ok((7, 1))));
        assert_eq!(Layout::WithTf.split(7 << 1), Some(Err(7)));
        assert_eq!(Layout::WithTf.split((1 << 33) - 1), Some(Ok((u32::MAX, 1))));
        assert_eq!(Layout::WithTf.split(1 << 33), None);
        assert_eq!(Layout::DocidsOnly.split(7), Some(Ok((7, 1))));
        assert_eq!(Layout::DocidsOnly.split(1 << 32), None);
    }
}

/// Proofs over every input (`cargo kani`).
#[cfg(kani)]
mod proofs {
    use super::*;

    /// Every folded gap (33 bits) round-trips through LEB128 in at most five bytes.
    #[kani::proof]
    #[kani::unwind(7)]
    fn leb128_round_trips() {
        let value: u64 = kani::any();
        kani::assume(value < 1 << 33);
        let mut out = Vec::new();
        write_leb128(&mut out, value);
        assert!(out.len() <= 5);
        let top = Layout::WithTf.varint_top();
        assert!(read_leb128(&out, 0, out.len(), top) == Ok((value, out.len())));
    }

    /// Decoding any five bytes is total, and a success consumes what it reports.
    #[kani::proof]
    #[kani::unwind(7)]
    fn leb128_decoding_is_total() {
        let bytes: [u8; 5] = kani::any();
        let end: usize = kani::any();
        kani::assume(end <= 5);
        let top: u8 = kani::any();
        if let Ok((_, next)) = read_leb128(&bytes, 0, end, top) {
            assert!(next >= 1 && next <= end);
        }
    }
}
