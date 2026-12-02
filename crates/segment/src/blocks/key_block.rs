//! One block of document keys, front-coded in restart groups ([`super::groups`]) whose records
//! hold only the entry offset.
//!
//! ```text
//! block   group records: (groups - 1) × entry offset u32 | entries
//! entry   bytes shared with the previous key of the group (varint) | the rest (bytes)
//! ```

use super::front::{FrontCoded, put_front_coded};
use super::groups::{Groups, OFFSET_BYTES, locate, put_offset, starts_group};
use crate::bytes::Cursor;
use crate::error::{BuildError, CorruptSegment};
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

    /// The keys at `indexes` (ascending), visited with their index, each group decoded at most
    /// once from its start; indexes past the block's last are skipped.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a group it reads is damaged.
    pub(crate) fn keys_at(
        &self,
        indexes: impl IntoIterator<Item = usize>,
        mut visit: impl FnMut(usize, &[u8]),
    ) -> Result<(), CorruptSegment> {
        let mut walk: Option<Walk<'a>> = None;
        for index in indexes {
            if index >= self.groups.count() {
                continue;
            }
            let walk = self.walk_in(&mut walk, locate(index).0, |walk| walk.next <= index)?;
            visit(index, walk.key_at(index)?);
        }
        Ok(())
    }

    /// The positions of `keys` (ascending) that the block holds, visited with the key's position
    /// in `keys`; consecutive keys in one group share its decoding.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a group it reads is damaged.
    pub(crate) fn positions<K: AsRef<[u8]>>(
        &self,
        keys: impl IntoIterator<Item = (usize, K)>,
        mut visit: impl FnMut(usize, usize),
    ) -> Result<(), CorruptSegment> {
        let mut walk: Option<Walk<'a>> = None;
        for (at, key) in keys {
            let key = key.as_ref();
            // Ascending keys mostly stay in the group walked, past its key: one comparison instead
            // of a search.
            let group = match &walk {
                Some(open)
                    if open.keys.current().is_some_and(|current| current <= key)
                        && self.groups.before_next(open.group, key)? =>
                {
                    open.group
                }
                _ => self.groups.search(key)?,
            };
            // A walk in the group that has not passed `key` goes on from where it is.
            let walk = self.walk_in(&mut walk, group, |walk| {
                walk.keys.current().is_none_or(|current| current <= key)
            })?;
            if let Some(index) = walk.seek(key, self.groups.range(group).end)? {
                visit(at, index);
            }
        }
        Ok(())
    }

    /// The walk `walk` holds when it is in `group` and `usable`, else one opened at the start of
    /// `group`.
    fn walk_in<'w>(
        &self,
        walk: &'w mut Option<Walk<'a>>,
        group: usize,
        usable: impl FnOnce(&Walk<'a>) -> bool,
    ) -> Result<&'w mut Walk<'a>, CorruptSegment> {
        if let Some(open) = walk.take()
            && open.group == group
            && usable(&open)
        {
            return Ok(walk.insert(open));
        }
        let (cursor, keys, _) = self.groups.open(group)?;
        Ok(walk.insert(Walk {
            group,
            next: self.groups.range(group).start,
            cursor,
            keys,
        }))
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

/// A decoding of one group in progress.
struct Walk<'a> {
    group: usize,
    /// The block index of the next key to decode.
    next: usize,
    cursor: Cursor<'a>,
    keys: FrontCoded<'a>,
}

impl Walk<'_> {
    /// Decodes on to block index `index`, which the walk has not passed, and returns its key.
    fn key_at(&mut self, index: usize) -> Result<&[u8], CorruptSegment> {
        while self.next < index {
            let _passed = self.keys.next_key(&mut self.cursor)?;
            self.next = self.next.saturating_add(1);
        }
        self.next = self.next.saturating_add(1);
        self.keys.next_key(&mut self.cursor)
    }

    /// Decodes on to the first key at least `key`, stopping before block index `end`, and returns
    /// the block index of `key` when that is the key it reached.
    fn seek(&mut self, key: &[u8], end: usize) -> Result<Option<usize>, CorruptSegment> {
        loop {
            if let Some(current) = self.keys.current().filter(|current| *current >= key) {
                return Ok((current == key).then(|| self.next.saturating_sub(1)));
            }
            if self.next >= end {
                return Ok(None);
            }
            let _passed = self.keys.next_key(&mut self.cursor)?;
            self.next = self.next.saturating_add(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blocks::groups::GROUP;

    fn keys(count: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|n| alloc::format!("key{:05}", n.saturating_mul(3)).into_bytes())
            .collect()
    }

    fn keys_at(block: &KeyGroups<'_>, indexes: &[usize]) -> Vec<(usize, Vec<u8>)> {
        let mut read = Vec::new();
        block
            .keys_at(indexes.iter().copied(), |index, key| {
                read.push((index, key.to_vec()));
            })
            .unwrap();
        read
    }

    fn positions(block: &KeyGroups<'_>, keys: &[Vec<u8>]) -> Vec<(usize, usize)> {
        let mut found = Vec::new();
        block
            .positions(keys.iter().enumerate(), |at, index| found.push((at, index)))
            .unwrap();
        found
    }

    /// `key` without its last byte, then `key`.
    fn probe(key: &[u8]) -> [Vec<u8>; 2] {
        let before = key.get(..key.len().saturating_sub(1)).unwrap_or_default();
        [before.to_vec(), key.to_vec()]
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
            // Every third key, then all of them, in batches.
            for step in [3, 1] {
                let wanted: Vec<usize> = (0..count.saturating_add(2)).step_by(step).collect();
                let held: Vec<usize> = wanted.iter().copied().filter(|&n| n < count).collect();
                let expected: Vec<(usize, Vec<u8>)> =
                    held.iter().map(|&n| (n, keys[n].clone())).collect();
                assert_eq!(keys_at(&block, &wanted), expected);
                // The empty key, each held key after a probe just below it, then one past every
                // key.
                let mut probes: Vec<Vec<u8>> = alloc::vec![Vec::new()];
                probes.extend(held.iter().flat_map(|&n| probe(&keys[n])));
                probes.push(b"z".to_vec());
                let expected: Vec<(usize, usize)> = held
                    .iter()
                    .enumerate()
                    .map(|(n, &index)| (n.saturating_mul(2).saturating_add(2), index))
                    .collect();
                assert_eq!(positions(&block, &probes), expected);
            }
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
