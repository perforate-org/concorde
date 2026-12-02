//! Restart groups, shared by key blocks and dictionary blocks: a block's entries are front-coded
//! in groups of [`GROUP`], each group starting with a whole key, behind a table with one fixed-size
//! record per group after the first. A record starts with the group's offset into the entries
//! (`u32`); the block's own format may add fields after it. A lookup binary-searches the groups'
//! first keys and decodes one group instead of the block from its start.

use crate::bytes::Cursor;
use crate::error::{BuildError, CorruptSegment};
use crate::front::FrontCoded;
use alloc::vec::Vec;
use core::ops::Range;

/// Entries per group: the most a lookup decodes.
pub(crate) const GROUP: usize = 16;

/// Bytes of a record's entry offset.
pub(crate) const OFFSET_BYTES: usize = 4;

/// Whether the entry after the first `written` starts a new group (after the first).
pub(crate) const fn starts_group(written: usize) -> bool {
    written > 0 && written.is_multiple_of(GROUP)
}

/// Appends a record's entry offset.
///
/// # Errors
///
/// [`BuildError::BlockTooLarge`] past a `u32` offset.
pub(crate) fn put_offset(table: &mut Vec<u8>, entries: usize) -> Result<(), BuildError> {
    let offset = u32::try_from(entries).map_err(|_| BuildError::BlockTooLarge)?;
    table.extend_from_slice(&offset.to_le_bytes());
    Ok(())
}

/// The group holding entry `index`, and the entry's position in it.
pub(crate) const fn locate(index: usize) -> (usize, usize) {
    match (index.checked_div(GROUP), index.checked_rem(GROUP)) {
        (Some(group), Some(within)) => (group, within),
        _ => (0, 0),
    }
}

/// A block's groups as read: `count` entries, the first of which is `first`.
#[derive(Debug)]
pub(crate) struct Groups<'a> {
    first: &'a [u8],
    count: usize,
    table: &'a [u8],
    record: usize,
    entries: &'a [u8],
}

impl<'a> Groups<'a> {
    /// Splits `bytes` into the table, `record` bytes per group after the first, and the entries.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Truncated`] when the table does not fit.
    pub(crate) fn new(
        bytes: &'a [u8],
        first: &'a [u8],
        count: usize,
        record: usize,
    ) -> Result<Self, CorruptSegment> {
        let len = count
            .div_ceil(GROUP)
            .saturating_sub(1)
            .saturating_mul(record);
        let (table, entries) = bytes
            .split_at_checked(len)
            .ok_or(CorruptSegment::Truncated { offset: 0 })?;
        Ok(Self {
            first,
            count,
            table,
            record,
            entries,
        })
    }

    /// The number of entries.
    pub(crate) const fn count(&self) -> usize {
        self.count
    }

    /// The entries of `group`.
    pub(crate) fn range(&self, group: usize) -> Range<usize> {
        let start = group.saturating_mul(GROUP);
        start..self.count.min(start.saturating_add(GROUP))
    }

    /// The last group whose first key is at most `key` (the first group when none is).
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a group's first key cannot be read.
    pub(crate) fn search(&self, key: &[u8]) -> Result<usize, CorruptSegment> {
        let (mut low, mut high) = (0, self.count.div_ceil(GROUP));
        while high.saturating_sub(low) > 1 {
            let middle = low.saturating_add(high.saturating_sub(low).checked_div(2).unwrap_or(0));
            if self.first_of(middle)? <= key {
                low = middle;
            } else {
                high = middle;
            }
        }
        Ok(low)
    }

    /// Whether `key` sorts before the first key of the group after `group` (always, for the
    /// last group): a key at or after `group`'s first lies in `group`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when that first key cannot be read.
    pub(crate) fn before_next(&self, group: usize, key: &[u8]) -> Result<bool, CorruptSegment> {
        let next = group.saturating_add(1);
        if next >= self.count.div_ceil(GROUP) {
            return Ok(true);
        }
        Ok(key < self.first_of(next)?)
    }

    /// A reader at the start of `group` with its decoder, and the rest of its record (empty for
    /// the first group, whose fields are all zero).
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the record or the offset does not fit.
    pub(crate) fn open(
        &self,
        group: usize,
    ) -> Result<(Cursor<'a>, FrontCoded<'a>, Option<Cursor<'a>>), CorruptSegment> {
        let Some(mut record) = self.record(group)? else {
            return Ok((Cursor::new(self.entries), FrontCoded::new(self.first), None));
        };
        let offset = usize::try_from(record.u32()?).map_err(|_| CorruptSegment::Length)?;
        let entries = self
            .entries
            .get(offset..)
            .ok_or(CorruptSegment::Truncated { offset })?;
        Ok((Cursor::new(entries), FrontCoded::restart(), Some(record)))
    }

    /// Before entry `index` of a scan from the start, with `cursor` there: the rest of the record
    /// of the group it starts, if it starts one, after checking the group's offset.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Order`] when the table puts the group elsewhere.
    pub(crate) fn check(
        &self,
        index: usize,
        cursor: &Cursor<'_>,
    ) -> Result<Option<Cursor<'a>>, CorruptSegment> {
        if !starts_group(index) {
            return Ok(None);
        }
        let (group, _) = locate(index);
        let Some(mut record) = self.record(group)? else {
            return Ok(None);
        };
        let offset = usize::try_from(record.u32()?).map_err(|_| CorruptSegment::Length)?;
        if offset == cursor.offset() {
            Ok(Some(record))
        } else {
            Err(CorruptSegment::Order)
        }
    }

    /// The whole key that starts `group` (after the first), read in place.
    fn first_of(&self, group: usize) -> Result<&'a [u8], CorruptSegment> {
        let (mut cursor, _, _) = self.open(group)?;
        if cursor.len()? != 0 {
            return Err(CorruptSegment::Order);
        }
        cursor.bytes()
    }

    /// The record of `group`, or `None` for the first group.
    fn record(&self, group: usize) -> Result<Option<Cursor<'a>>, CorruptSegment> {
        let Some(at) = group.checked_sub(1) else {
            return Ok(None);
        };
        let start = at.saturating_mul(self.record);
        let bytes = self
            .table
            .get(start..start.saturating_add(self.record))
            .ok_or(CorruptSegment::Truncated { offset: start })?;
        Ok(Some(Cursor::new(bytes)))
    }
}
