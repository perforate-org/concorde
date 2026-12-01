//! Block impacts: per docid block, the largest tf and the smallest norm among a term's postings.
//!
//! A block-max bound must hold for every posting in the block, yet BM25's contribution depends
//! on query-time statistics (document count, average length) that change as documents arrive.
//! A stored score bound would go stale; the pair (max tf, min norm) does not. Contributions grow
//! with tf and shrink with length, so the score of that pair, computed with the statistics of
//! the query, bounds every posting in the block. Deleting documents keeps the pair an upper
//! bound, since it then covers a superset of the live postings.
//!
//! The table is sparse: it lists only the docid blocks ([`concorde_index::docid_block`]) that
//! hold postings, in ascending order, three bytes or more each:
//!
//! ```text
//! [gap: LEB128][max_tf: u8][min_norm: u8]  for each block with postings
//! ```
//!
//! `gap` counts the blocks skipped since the previous entry's block (since block 0 for the
//! first entry). A block between entries holds no postings and reads as [`Impact::EMPTY`]; a
//! block past the last entry reads as unknown.
//!
//! The top-k driver asks a list only for the block of its next posting, so a table pays for the
//! blocks a term occurs in and nothing else: a rare term late in the docid space costs a few
//! bytes, where a table dense over docid blocks would cost two bytes for every block before it.
//! The driver's blocks ascend, so [`Impacts`] reads its table forward with a cursor and a lookup
//! costs O(1) amortized.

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

/// The most bytes a gap takes: LEB128 of a `u32`.
const MAX_GAP_BYTES: usize = 5;

/// Appends `gap` to `out` as LEB128.
fn push_gap(out: &mut Vec<u8>, gap: u32) {
    let mut rest = gap;
    while rest >= 0x80 {
        out.push(u8::try_from((rest | 0x80) & 0xFF).unwrap_or(0));
        rest >>= 7;
    }
    out.push(u8::try_from(rest).unwrap_or(0));
}

/// The LEB128 gap at the start of `bytes` and its length; `None` when truncated or past `u32`.
fn read_gap(bytes: &[u8]) -> Option<(u32, usize)> {
    let mut gap = 0u32;
    for (index, &byte) in bytes.iter().take(MAX_GAP_BYTES).enumerate() {
        let shift = u32::try_from(index).ok()?.checked_mul(7)?;
        let digit = u32::from(byte & 0x7F);
        let shifted = digit.checked_shl(shift)?;
        if shifted >> shift != digit {
            return None;
        }
        gap |= shifted;
        if byte & 0x80 == 0 {
            return Some((gap, index.checked_add(1)?));
        }
    }
    None
}

/// The gap from `free`, the first block an entry may name, to `block`, which is not below it.
fn gap_between(free: usize, block: usize) -> u32 {
    u32::try_from(block.saturating_sub(free)).unwrap_or(u32::MAX)
}

/// One decoded entry of a table.
#[derive(Clone, Copy, Debug)]
struct Entry {
    /// Offset of the entry's gap.
    start: usize,
    /// Offset of the entry's impact.
    impact_at: usize,
    block: usize,
    impact: Impact,
}

impl Entry {
    /// The entry at offset `start` of `table`, whose gap counts from block `free`; `None` at the
    /// end of the table or where it is damaged.
    fn read(table: &[u8], start: usize, free: usize) -> Option<Self> {
        let (gap, gap_len) = read_gap(table.get(start..)?)?;
        let impact_at = start.checked_add(gap_len)?;
        let bytes = table.get(impact_at..impact_at.checked_add(Impact::BYTES)?)?;
        Some(Self {
            start,
            impact_at,
            block: free.checked_add(usize::try_from(gap).ok()?)?,
            impact: Impact::from_bytes(*bytes.first_chunk()?),
        })
    }

    /// Offset of the entry after this one.
    const fn end(self) -> usize {
        self.impact_at.saturating_add(Impact::BYTES)
    }

    /// The first block the entry after this one may name.
    const fn next_free(self) -> usize {
        self.block.saturating_add(1)
    }

    /// The impact of `block`, which is this entry's or lies in the gap before it.
    const fn impact_of(self, block: usize) -> Impact {
        if self.block == block {
            self.impact
        } else {
            Impact::EMPTY
        }
    }
}

/// Walks `table` from its start; the last entry, or `None` when it has none.
///
/// # Errors
///
/// [`CorruptImpacts`] when the table does not end on an entry's end.
fn last_entry(table: &[u8]) -> Result<Option<Entry>, CorruptImpacts> {
    let (mut cursor, mut last) = (Cursor::START, None);
    while cursor.at < table.len() {
        let entry = Entry::read(table, cursor.at, cursor.free)
            .ok_or(CorruptImpacts { len: table.len() })?;
        (cursor, last) = (Cursor::after(entry), Some(entry));
    }
    Ok(last)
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

/// Where a reader stands in its table: the next entry to decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cursor {
    /// Offset of the entry.
    at: usize,
    /// The first block the entry may name: one past the previous entry's block.
    free: usize,
}

impl Cursor {
    const START: Self = Self { at: 0, free: 0 };

    /// The cursor at the entry after `entry`.
    const fn after(entry: Entry) -> Self {
        Self {
            at: entry.end(),
            free: entry.next_free(),
        }
    }
}

/// Walks `table` forward from `cursor` to the first entry naming `block` or a later block.
/// Returns the cursor at that entry with the entry, or the cursor at the table's end with `None`.
fn seek(table: &[u8], mut cursor: Cursor, block: usize) -> (Cursor, Option<Entry>) {
    while let Some(entry) = Entry::read(table, cursor.at, cursor.free) {
        if entry.block >= block {
            return (cursor, Some(entry));
        }
        cursor = Cursor::after(entry);
    }
    (cursor, None)
}

/// A term's impact table, read from stored bytes. Lookups of ascending blocks walk the table
/// once; a lookup behind the last one starts over from the table's start.
#[derive(Clone, Debug)]
pub struct Impacts<'a> {
    table: &'a [u8],
    cursor: Cursor,
}

impl<'a> Impacts<'a> {
    /// The table stored as `bytes`.
    ///
    /// # Errors
    ///
    /// [`CorruptImpacts`] when `bytes` does not decode as whole entries.
    pub fn new(bytes: &'a [u8]) -> Result<Self, CorruptImpacts> {
        let _last = last_entry(bytes)?;
        Ok(Self::trusted(bytes))
    }

    /// A reader over a table known to decode.
    const fn trusted(table: &'a [u8]) -> Self {
        Self {
            table,
            cursor: Cursor::START,
        }
    }

    /// The impact of docid block `block`: [`Impact::EMPTY`] for a block before the table's last
    /// entry that holds no postings, `None` past the last entry, where nothing is known.
    pub fn get(&mut self, block: usize) -> Option<Impact> {
        if block < self.cursor.free {
            self.cursor = Cursor::START;
        }
        let (cursor, entry) = seek(self.table, self.cursor, block);
        self.cursor = cursor;
        entry.map(|entry| entry.impact_of(block))
    }
}

/// A term's impact table under construction, grown as postings arrive.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpactsBuf {
    bytes: Vec<u8>,
    /// The table's last entry: its block and the offset of its impact.
    last: Option<(usize, usize)>,
}

impl ImpactsBuf {
    /// An empty table.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            last: None,
        }
    }

    /// A table to extend, from its stored bytes.
    ///
    /// # Errors
    ///
    /// [`CorruptImpacts`] when `bytes` does not decode as whole entries.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, CorruptImpacts> {
        let last = last_entry(&bytes)?.map(|entry| (entry.block, entry.impact_at));
        Ok(Self { bytes, last })
    }

    /// Covers a posting of `docid` with frequency `tf` in a document of norm `norm`. Postings
    /// may arrive in any order; ascending docids cost O(1) each, an earlier block a walk of the
    /// table.
    pub fn record(&mut self, docid: u32, tf: u8, norm: FieldNorm) {
        let block = docid_block(docid);
        let posting = Impact::EMPTY.covering(tf, norm);
        match self.last {
            Some((last, impact_at)) if last == block => self.widen(impact_at, posting),
            Some((last, _)) if last > block => self.insert(block, posting),
            _ => {
                let free = self.last.map_or(0, |(last, _)| last.saturating_add(1));
                push_gap(&mut self.bytes, gap_between(free, block));
                self.last = Some((block, self.bytes.len()));
                self.bytes.extend_from_slice(&posting.to_bytes());
            }
        }
    }

    /// Widens the impact stored at offset `impact_at` to cover `posting`.
    fn widen(&mut self, impact_at: usize, posting: Impact) {
        let Some(stored) = impact_at
            .checked_add(Impact::BYTES)
            .and_then(|end| self.bytes.get_mut(impact_at..end))
            .and_then(|bytes| bytes.first_chunk_mut::<{ Impact::BYTES }>())
        else {
            return;
        };
        let widened = Impact::from_bytes(*stored).covering(posting.max_tf, posting.min_norm);
        *stored = widened.to_bytes();
    }

    /// Covers `posting` in `block`, which lies before the last entry's block: widens the entry
    /// for `block`, or splits the gap of the first entry past it around a new one.
    fn insert(&mut self, block: usize, posting: Impact) {
        match seek(&self.bytes, Cursor::START, block) {
            (_, Some(entry)) if entry.block == block => self.widen(entry.impact_at, posting),
            (cursor, Some(entry)) => self.split(cursor.free, entry, block, posting),
            (_, None) => {}
        }
    }

    /// Replaces the gap of `entry`, which counts from block `free`, with an entry for `block`
    /// holding `posting` and the shorter gap from it to `entry`.
    fn split(&mut self, free: usize, entry: Entry, block: usize, posting: Impact) {
        let (Some(head), Some(tail)) = (
            self.bytes.get(..entry.start),
            self.bytes.get(entry.impact_at..),
        ) else {
            return;
        };
        let mut fresh = Vec::with_capacity(2 * MAX_GAP_BYTES + Impact::BYTES);
        push_gap(&mut fresh, gap_between(free, block));
        fresh.extend_from_slice(&posting.to_bytes());
        push_gap(
            &mut fresh,
            gap_between(block.saturating_add(1), entry.block),
        );
        let grown = fresh
            .len()
            .saturating_sub(entry.impact_at.saturating_sub(entry.start));
        self.bytes = [head, &fresh, tail].concat();
        if let Some((_, impact_at)) = &mut self.last {
            *impact_at = impact_at.saturating_add(grown);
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
        Impacts::trusted(&self.bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn stores_only_blocks_with_postings() {
        let mut buf = ImpactsBuf::new();
        buf.record(300, 2, FieldNorm::from_len(10));
        buf.record(260, 5, FieldNorm::from_len(40));
        buf.record(5, 1, FieldNorm::from_len(3));
        // Block 0, then block 2 after a gap of one.
        assert_eq!(buf.as_bytes(), [0, 1, 3, 1, 5, 10]);
        let mut impacts = buf.impacts();
        let third = impacts.get(2).unwrap();
        assert_eq!(
            (third.max_tf(), third.min_norm()),
            (5, FieldNorm::from_len(10))
        );
        assert_eq!(impacts.get(1), Some(Impact::EMPTY));
        assert_eq!(impacts.get(0).unwrap().max_tf(), 1);
        assert_eq!(impacts.get(3), None);
        assert_eq!(impacts.get(usize::MAX), None);
        assert_eq!(ImpactsBuf::from_bytes(buf.as_bytes().to_vec()), Ok(buf));
    }

    #[test]
    fn a_late_rare_term_costs_one_entry() {
        let mut buf = ImpactsBuf::new();
        buf.record(1_000_000, 1, FieldNorm::from_len(8));
        // Block 7812 needs a two-byte gap.
        assert_eq!(buf.as_bytes().len(), 2 + Impact::BYTES);
        let mut impacts = buf.impacts();
        assert_eq!(impacts.get(7811), Some(Impact::EMPTY));
        assert_eq!(impacts.get(7812).unwrap().max_tf(), 1);
    }

    #[test]
    fn inserting_before_the_last_block_splits_a_gap() {
        let mut buf = ImpactsBuf::new();
        buf.record(10 * 128, 1, FieldNorm::from_len(4));
        buf.record(3 * 128, 2, FieldNorm::from_len(4));
        buf.record(3 * 128 + 1, 3, FieldNorm::from_len(2));
        // Appending after an insert still widens the last entry in place.
        buf.record(10 * 128 + 5, 4, FieldNorm::from_len(4));
        assert_eq!(buf.as_bytes(), [3, 3, 2, 6, 4, 4]);
        assert_eq!(ImpactsBuf::from_bytes(buf.as_bytes().to_vec()), Ok(buf));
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
    fn gaps_round_trip_and_reject_overflow() {
        for gap in [0, 1, 127, 128, 16_383, 16_384, u32::MAX] {
            let mut bytes = Vec::new();
            push_gap(&mut bytes, gap);
            assert_eq!(read_gap(&bytes), Some((gap, bytes.len())));
        }
        assert_eq!(read_gap(&[0x80]), None);
        assert_eq!(read_gap(&[0xFF, 0xFF, 0xFF, 0xFF, 0x10]), None);
        assert_eq!(read_gap(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x00]), None);
    }

    #[test]
    fn damaged_tables_are_corrupt() {
        for damaged in [&[1u8, 2][..], &[0x80], &[0, 1, 2, 0x81]] {
            let err = Impacts::new(damaged).unwrap_err();
            assert_eq!(err.bytes(), damaged.len());
        }
        assert_eq!(
            Impacts::new(&[1, 2]).unwrap_err().to_string(),
            "impact table of 2 bytes does not decode as whole entries"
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

    /// Any bytes either fail to open or answer every lookup without panicking.
    #[kani::proof]
    #[kani::unwind(8)]
    fn reading_any_table_is_total() {
        let bytes: [u8; 6] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= bytes.len());
        if let Ok(mut impacts) = Impacts::new(&bytes[..len]) {
            let (first, second): (usize, usize) = (kani::any(), kani::any());
            let _ = impacts.get(first);
            let _ = impacts.get(second);
        }
    }

    /// A gap decodes back to itself.
    #[kani::proof]
    #[kani::unwind(7)]
    fn gaps_round_trip() {
        let gap: u32 = kani::any();
        let mut bytes = Vec::new();
        push_gap(&mut bytes, gap);
        assert!(read_gap(&bytes) == Some((gap, bytes.len())));
    }
}
