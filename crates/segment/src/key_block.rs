//! One block of document keys, front-coded in restart groups ([`crate::groups`]) whose records
//! hold only the entry offset.
//!
//! ```text
//! block   group records: (groups - 1) × entry offset u32 | entries
//! entry   bytes shared with the previous key of the group (varint) | the rest (bytes)
//! ```

use crate::error::{BuildError, CorruptSegment};
use crate::front::put_front_coded;
use crate::groups::{Groups, OFFSET_BYTES, locate, put_offset, starts_group};
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Appends `keys` (strictly increasing, at most one block) as one key block.
///
/// # Errors
///
/// [`BuildError::BlockTooLarge`] when a group would start past a `u32` offset.
pub(crate) fn put_key_block(out: &mut Vec<u8>, keys: &[Vec<u8>]) -> Result<(), BuildError> {
    let mut entries = Vec::new();
    let mut table = Vec::new();
    let mut previous: &[u8] = &[];
    for (index, key) in keys.iter().enumerate() {
        if starts_group(index) {
            put_offset(&mut table, entries.len())?;
            previous = &[];
        }
        put_front_coded(&mut entries, previous, key);
        previous = key;
    }
    out.append(&mut table);
    out.append(&mut entries);
    Ok(())
}

/// A key block as read.
#[derive(Debug)]
pub(crate) struct KeyGroups<'a> {
    groups: Groups<'a>,
}

impl<'a> KeyGroups<'a> {
    /// The block in `bytes`, holding `count` keys of which the first is `first`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Truncated`] when its table does not fit.
    pub(crate) fn new(
        bytes: &'a [u8],
        first: &'a [u8],
        count: usize,
    ) -> Result<Self, CorruptSegment> {
        Ok(Self {
            groups: Groups::new(bytes, first, count, OFFSET_BYTES)?,
        })
    }

    /// The key at `index`, or `None` past the block's last.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when its group is damaged.
    pub(crate) fn key(&self, index: usize) -> Result<Option<Vec<u8>>, CorruptSegment> {
        if index >= self.groups.count() {
            return Ok(None);
        }
        let (group, within) = locate(index);
        let (mut cursor, mut keys, _) = self.groups.open(group)?;
        let mut key = keys.next_key(&mut cursor)?;
        for _ in 0..within {
            key = keys.next_key(&mut cursor)?;
        }
        Ok(Some(key.to_vec()))
    }

    /// The position of `key` in the block, or `None` when the block does not hold it.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a group it reads is damaged.
    pub(crate) fn position(&self, key: &[u8]) -> Result<Option<usize>, CorruptSegment> {
        let group = self.groups.search(key)?;
        let (mut cursor, mut keys, _) = self.groups.open(group)?;
        for index in self.groups.range(group) {
            match keys.next_key(&mut cursor)?.cmp(key) {
                Ordering::Less => {}
                Ordering::Equal => return Ok(Some(index)),
                Ordering::Greater => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Every key in order, checking that groups start where the table says and the entries end
    /// with the last.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the block is damaged or out of order.
    pub(crate) fn scan(&self, mut visit: impl FnMut(&[u8])) -> Result<(), CorruptSegment> {
        let (mut cursor, mut keys, _) = self.groups.open(0)?;
        for index in 0..self.groups.count() {
            let _record = self.groups.check(index, &cursor)?;
            visit(keys.next_key(&mut cursor)?);
        }
        cursor.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groups::GROUP;

    fn keys(count: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|n| alloc::format!("key{:05}", n.saturating_mul(3)).into_bytes())
            .collect()
    }

    #[test]
    fn groups_answer_lookups_and_scans() {
        for count in [1, GROUP, GROUP.saturating_add(1), 200] {
            let keys = keys(count);
            let mut bytes = Vec::new();
            put_key_block(&mut bytes, &keys).unwrap();
            let block = KeyGroups::new(&bytes, &keys[0], count).unwrap();
            for (index, key) in keys.iter().enumerate() {
                assert_eq!(block.key(index).unwrap().as_ref(), Some(key));
                assert_eq!(block.position(key).unwrap(), Some(index));
                let mut absent = key.clone();
                absent.push(b'!');
                assert_eq!(block.position(&absent).unwrap(), None);
            }
            assert_eq!(block.key(count).unwrap(), None);
            assert_eq!(block.position(b"a").unwrap(), None);
            assert_eq!(block.position(b"z").unwrap(), None);
            let mut scanned = Vec::new();
            block.scan(|key| scanned.push(key.to_vec())).unwrap();
            assert_eq!(scanned, keys);
        }
    }

    #[test]
    fn a_misplaced_group_start_is_an_error() {
        let keys = keys(GROUP.saturating_add(1));
        let mut bytes = Vec::new();
        put_key_block(&mut bytes, &keys).unwrap();
        // The table's one start, moved a byte on.
        bytes[0] = bytes[0].wrapping_add(1);
        let block = KeyGroups::new(&bytes, &keys[0], keys.len()).unwrap();
        assert!(block.scan(|_| {}).is_err());
        assert!(KeyGroups::new(&bytes[..2], &keys[0], keys.len()).is_err());
    }
}
