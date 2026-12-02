//! Positions: where in its field each occurrence of a term stands, for phrase queries.
//!
//! A field that keeps positions ([`Positions::Kept`](crate::Positions::Kept)) stores, after each
//! term's posting list, one entry per posting in list order:
//!
//! ```text
//! positions  block starts: (blocks - 1) × u32, the offset of each later block's first entry
//!            from the end of the table | entries
//! entry      bytes (varint) | positions (varints): the first, then each minus the one before
//! ```
//!
//! Blocks are the posting list's own: [`LOGICAL_BLOCK_SIZE`] postings each, so the entry of the
//! posting at list position `n` is found from its block's start by skipping fewer than a block
//! of entries, each by its length alone. An entry depends only on its own document, so a merge
//! copies it as it is.

use crate::bytes::{Cursor, put_bytes, put_varint};
use crate::error::{BuildError, CorruptSegment};
use alloc::borrow::Cow;
use alloc::vec::Vec;
use concorde_index::LOGICAL_BLOCK_SIZE;

/// Bytes of one block start.
const START_BYTES: usize = 4;

/// The positions of a term's postings being written, an entry per posting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PositionsWriter {
    starts: Vec<u8>,
    entries: Vec<u8>,
    count: u32,
}

impl PositionsWriter {
    /// Appends the entry of the next posting: its `positions`, strictly increasing.
    ///
    /// # Errors
    ///
    /// [`BuildError::BlockTooLarge`] when its block would start past a `u32` offset.
    pub(crate) fn push(&mut self, positions: &[u32]) -> Result<(), BuildError> {
        self.open_entry()?;
        let mut gaps = Vec::with_capacity(positions.len());
        let mut before = 0u32;
        for &position in positions {
            put_varint(&mut gaps, u64::from(position.saturating_sub(before)));
            before = position;
        }
        put_bytes(&mut self.entries, &gaps);
        Ok(())
    }

    /// Appends the next posting's entry as another list stored it ([`PositionLists::entries`]).
    ///
    /// # Errors
    ///
    /// [`BuildError::BlockTooLarge`] when its block would start past a `u32` offset.
    pub(crate) fn push_stored(&mut self, entry: &[u8]) -> Result<(), BuildError> {
        self.open_entry()?;
        self.entries.extend_from_slice(entry);
        Ok(())
    }

    /// Counts a new entry, and records its block's start when it opens one.
    fn open_entry(&mut self) -> Result<(), BuildError> {
        if self.count > 0 && self.count.is_multiple_of(LOGICAL_BLOCK_SIZE) {
            let start = u32::try_from(self.entries.len()).map_err(|_| BuildError::BlockTooLarge)?;
            self.starts.extend_from_slice(&start.to_le_bytes());
        }
        self.count = self.count.saturating_add(1);
        Ok(())
    }

    /// Appends the positions as stored: the block starts, then the entries.
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.starts);
        out.extend_from_slice(&self.entries);
    }

    /// Forgets every entry, keeping the memory.
    pub(crate) fn clear(&mut self) {
        self.starts.clear();
        self.entries.clear();
        self.count = 0;
    }
}

/// The positions of one term's postings in a segment, an entry per posting in list order.
#[derive(Clone, Debug)]
pub struct PositionLists<'a> {
    bytes: Cow<'a, [u8]>,
    /// Postings in the list.
    count: u32,
    /// Bytes of the block starts.
    table: usize,
}

impl<'a> PositionLists<'a> {
    /// The positions stored as `bytes` for a list of `count` postings.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Truncated`] when the block starts do not fit.
    pub(crate) fn new(bytes: Cow<'a, [u8]>, count: u32) -> Result<Self, CorruptSegment> {
        let blocks = count.div_ceil(LOGICAL_BLOCK_SIZE).saturating_sub(1);
        let table = usize::try_from(blocks)
            .ok()
            .and_then(|blocks| blocks.checked_mul(START_BYTES))
            .ok_or(CorruptSegment::Length)?;
        if table > bytes.len() {
            return Err(CorruptSegment::Truncated { offset: 0 });
        }
        Ok(Self {
            bytes,
            count,
            table,
        })
    }

    /// Postings the list holds an entry for.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    /// Whether the list holds no entry.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The positions of the posting at list position `index` (as
    /// [`PostingReader::pos`](concorde_index::PostingReader::pos) counts), ascending, in place of
    /// what `out` held.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Order`] past the last posting, and [`CorruptSegment`] when the entries
    /// on the way are damaged.
    pub fn get(&self, index: u32, out: &mut Vec<u32>) -> Result<(), CorruptSegment> {
        out.clear();
        if index >= self.count {
            return Err(CorruptSegment::Order);
        }
        let block = index.checked_div(LOGICAL_BLOCK_SIZE).unwrap_or(0);
        let within = index.checked_rem(LOGICAL_BLOCK_SIZE).unwrap_or(0);
        let mut cursor = Cursor::new(self.bytes.get(self.table..).unwrap_or_default());
        if let Some(previous) = block.checked_sub(1) {
            let at = usize::try_from(previous)
                .ok()
                .and_then(|at| at.checked_mul(START_BYTES))
                .ok_or(CorruptSegment::Length)?;
            let start = Cursor::new(self.bytes.get(at..).unwrap_or_default()).u32()?;
            let start = usize::try_from(start).map_err(|_| CorruptSegment::Length)?;
            let _skipped = cursor.take(start)?;
        }
        for _ in 0..within {
            let _skipped = cursor.bytes()?;
        }
        let mut gaps = Cursor::new(cursor.bytes()?);
        let mut position = 0u32;
        while !gaps.is_done() {
            let gap = gaps.varint_u32()?;
            position = position.checked_add(gap).ok_or(CorruptSegment::Order)?;
            if !out.is_empty() && gap == 0 {
                return Err(CorruptSegment::Order);
            }
            out.push(position);
        }
        Ok(())
    }

    /// Each posting's entry as stored, in list order, for a merge to copy.
    pub(crate) fn entries(&self) -> Entries<'_> {
        let all = self.bytes.get(self.table..).unwrap_or_default();
        Entries {
            all,
            cursor: Cursor::new(all),
            left: self.count,
        }
    }
}

/// The stored entries of a [`PositionLists`], in list order.
#[derive(Debug)]
pub(crate) struct Entries<'a> {
    all: &'a [u8],
    cursor: Cursor<'a>,
    left: u32,
}

impl<'a> Iterator for Entries<'a> {
    type Item = Result<&'a [u8], CorruptSegment>;

    fn next(&mut self) -> Option<Self::Item> {
        self.left = self.left.checked_sub(1)?;
        let start = self.cursor.offset();
        Some(self.cursor.bytes().and_then(|_| {
            self.all
                .get(start..self.cursor.offset())
                .ok_or(CorruptSegment::Truncated { offset: start })
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(lists: &[Vec<u32>]) -> Vec<u8> {
        let mut writer = PositionsWriter::default();
        for positions in lists {
            writer.push(positions).unwrap();
        }
        let mut out = Vec::new();
        writer.write(&mut out);
        out
    }

    #[test]
    fn entries_read_back_by_position_across_blocks() {
        let lists: Vec<Vec<u32>> = (0..300u32)
            .map(|n| (0..n % 4).map(|k| n + k * 1000).collect())
            .collect();
        let bytes = written(&lists);
        let count = u32::try_from(lists.len()).unwrap();
        let read = PositionLists::new(Cow::Borrowed(&bytes), count).unwrap();
        assert_eq!(read.len(), 300);
        assert!(!read.is_empty());
        let mut out = alloc::vec![7];
        for (index, expected) in (0u32..).zip(&lists) {
            read.get(index, &mut out).unwrap();
            assert_eq!(&out, expected, "{index}");
        }
        assert_eq!(read.get(300, &mut out), Err(CorruptSegment::Order));
        // Copying the stored entries writes the same bytes.
        let mut copy = PositionsWriter::default();
        for entry in read.entries() {
            copy.push_stored(entry.unwrap()).unwrap();
        }
        let mut out = Vec::new();
        copy.write(&mut out);
        assert_eq!(out, bytes);
        copy.clear();
        assert_eq!(copy, PositionsWriter::default());
    }

    #[test]
    fn damaged_positions_are_errors() {
        let mut out = Vec::new();
        assert!(PositionLists::new(Cow::Borrowed(&[1, 2]), 129).is_err());
        let empty = PositionLists::new(Cow::Borrowed(&[]), 0).unwrap();
        assert!(empty.is_empty());
        // An entry claiming more bytes than there are.
        let short = PositionLists::new(Cow::Borrowed(&[5, 1]), 1).unwrap();
        assert!(short.get(0, &mut out).is_err());
        assert!(short.entries().next().unwrap().is_err());
        // A repeated position.
        let repeated = PositionLists::new(Cow::Borrowed(&[2, 3, 0]), 1).unwrap();
        assert_eq!(repeated.get(0, &mut out), Err(CorruptSegment::Order));
        // A block start past the entries.
        let mut bytes = written(&alloc::vec![alloc::vec![1]; 129]);
        bytes[0] = 0xff;
        let far = PositionLists::new(Cow::Owned(bytes), 129).unwrap();
        assert!(far.get(128, &mut out).is_err());
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Reading any three bytes as the positions of a list of up to two postings never panics,
    /// and gives no more positions than bytes.
    #[kani::proof]
    #[kani::unwind(5)]
    fn reading_is_total() {
        let bytes: [u8; 3] = kani::any();
        let count: u32 = kani::any();
        kani::assume(count <= 2);
        let index: u32 = kani::any();
        if let Ok(lists) = PositionLists::new(Cow::Borrowed(&bytes), count) {
            let mut out = Vec::with_capacity(bytes.len());
            let _read = lists.get(index, &mut out);
            assert!(out.len() <= bytes.len());
        }
    }

    /// Walking the stored entries of any three bytes never panics.
    #[kani::proof]
    #[kani::unwind(5)]
    fn walking_entries_is_total() {
        let bytes: [u8; 3] = kani::any();
        let count: u32 = kani::any();
        kani::assume(count <= 2);
        if let Ok(lists) = PositionLists::new(Cow::Borrowed(&bytes), count) {
            for entry in lists.entries() {
                let _entry = entry;
            }
        }
    }

    /// An entry of one position of up to two varint bytes reads back as written.
    #[kani::proof]
    #[kani::unwind(6)]
    fn entries_round_trip() {
        let position: u32 = kani::any();
        kani::assume(position < 1 << 14);
        let mut writer = PositionsWriter::default();
        assert!(writer.push(&[position]).is_ok());
        let mut bytes = Vec::with_capacity(4);
        writer.write(&mut bytes);
        let mut out = Vec::with_capacity(1);
        let read =
            PositionLists::new(Cow::Borrowed(&bytes), 1).and_then(|lists| lists.get(0, &mut out));
        assert!(read.is_ok());
        assert!(out == [position]);
    }
}
