//! One block of document keys, front-coded in restart groups ([`super::groups`]) whose records
//! hold only the entry offset.
//!
//! ```text
//! block   group records: (groups - 1) × entry offset u32 | entries
//! entry   bytes shared with the previous key of the group (varint) | the rest (bytes)
//! ```

use super::front::{FrontCoded, put_front_coded};
use super::groups::{Groups, OFFSET_BYTES, Past, locate, put_offset, starts_group};
use super::key::Key;
use crate::bytes::{Cursor, compare};
use crate::error::{BuildError, CorruptSegment};
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Keys per restart group: the most a lookup decodes. Key lookups by docid jump to scattered
/// entries, so groups are small; a whole key every eight costs about a byte per key.
pub(crate) const KEY_GROUP: usize = 8;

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
        if starts_group::<KEY_GROUP>(index) {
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
    groups: Groups<'a, KEY_GROUP>,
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
    pub(crate) fn key(&self, index: usize) -> Result<Option<Key>, CorruptSegment> {
        if index >= self.groups.count() {
            return Ok(None);
        }
        let (group, within) = locate::<KEY_GROUP>(index);
        let (mut cursor, mut keys, _) = self.groups.open(group)?;
        let mut key = keys.next_key(&mut cursor)?;
        for _ in 0..within {
            key = keys.next_key(&mut cursor)?;
        }
        Ok(Some(Key::copied(key)))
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
            match compare(keys.next_key(&mut cursor)?, key) {
                Ordering::Less => {}
                Ordering::Equal => return Ok(Some(index)),
                Ordering::Greater => return Ok(None),
            }
        }
        Ok(None)
    }

    /// The keys at `indexes` (ascending), visited with their index, each entry decoded at most
    /// once; indexes past the block's last are skipped.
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
            let (group, within) = locate::<KEY_GROUP>(index);
            // Decoding on from the walk costs no more than from the group's start: groups' entries
            // follow one another, and a group's first key is whole.
            let walk = match walk.take() {
                Some(open)
                    if index
                        .checked_sub(open.next)
                        .is_some_and(|ahead| ahead <= within) =>
                {
                    walk.insert(open)
                }
                _ => self.open(&mut walk, group)?,
            };
            visit(index, walk.key_at(index)?);
        }
        Ok(())
    }

    /// The positions of `keys` (ascending) that the block holds, visited with the key's position
    /// in `keys`. Keys in one group or in consecutive ones share one decoding.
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
            // Ascending keys go on from the walk; one before it starts again.
            let walk = match walk.take() {
                Some(open)
                    if open
                        .keys
                        .current()
                        .is_none_or(|current| compare(current, key).is_le()) =>
                {
                    walk.insert(open)
                }
                _ => self.open(&mut walk, self.groups.search(key)?)?,
            };
            if let Some(index) = self.seek(walk, key)? {
                visit(at, index);
            }
        }
        Ok(())
    }

    /// Moves `walk` on to `key` and returns its block index when the block holds it: through the
    /// walk's group, then into the group that can hold `key`, decoding on when that is the next.
    fn seek(&self, walk: &mut Walk<'a>, key: &[u8]) -> Result<Option<usize>, CorruptSegment> {
        loop {
            match walk.seek(key, self.groups.range(walk.group).end)? {
                Seek::Found(index) => return Ok(Some(index)),
                Seek::Absent => return Ok(None),
                Seek::Past => {}
            }
            match self.groups.past(walk.group, key)? {
                Past::Gap => return Ok(None),
                Past::Next => walk.group = walk.group.saturating_add(1),
                Past::Jump(group) => *walk = self.walk_at(group)?,
            }
        }
    }

    /// A walk opened at the start of `group`, stored in `walk`.
    fn open<'w>(
        &self,
        walk: &'w mut Option<Walk<'a>>,
        group: usize,
    ) -> Result<&'w mut Walk<'a>, CorruptSegment> {
        Ok(walk.insert(self.walk_at(group)?))
    }

    /// A walk at the start of `group`.
    fn walk_at(&self, group: usize) -> Result<Walk<'a>, CorruptSegment> {
        let (cursor, keys, _) = self.groups.open(group)?;
        Ok(Walk {
            group,
            next: self.groups.range(group).start,
            cursor,
            keys,
        })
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

    /// Decodes on to the first key at least `key`, stopping before block index `end`.
    fn seek(&mut self, key: &[u8], end: usize) -> Result<Seek, CorruptSegment> {
        loop {
            let ordering = self.keys.current().map(|current| compare(current, key));
            if let Some(reached @ (Ordering::Equal | Ordering::Greater)) = ordering {
                return Ok(Seek::reached(reached, self.next.saturating_sub(1)));
            }
            if self.next >= end {
                return Ok(Seek::Past);
            }
            let _passed = self.keys.next_key(&mut self.cursor)?;
            self.next = self.next.saturating_add(1);
        }
    }
}

/// Where a [`Walk`] seeking a key stopped.
enum Seek {
    /// At the key, with its block index.
    Found(usize),
    /// At a greater key: the block does not hold it.
    Absent,
    /// At the end of the range, every key decoded smaller.
    Past,
}

impl Seek {
    /// Stopped at a key at least the one sought, at block index `index`, which compares to it
    /// as `ordering`.
    const fn reached(ordering: Ordering, index: usize) -> Self {
        match ordering {
            Ordering::Equal => Self::Found(index),
            Ordering::Less | Ordering::Greater => Self::Absent,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for count in [1, KEY_GROUP, KEY_GROUP.saturating_add(1), 200] {
            let keys = keys(count);
            let mut bytes = Vec::new();
            put_key_block(&mut bytes, &keys).unwrap();
            let block = KeyGroups::new(&bytes, &keys[0], count).unwrap();
            for (index, key) in keys.iter().enumerate() {
                assert_eq!(block.key(index).unwrap().as_deref(), Some(key.as_slice()));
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
        let keys = keys(KEY_GROUP.saturating_add(1));
        let mut bytes = Vec::new();
        put_key_block(&mut bytes, &keys).unwrap();
        // The table's one start, moved a byte on.
        bytes[0] = bytes[0].wrapping_add(1);
        let block = KeyGroups::new(&bytes, &keys[0], keys.len()).unwrap();
        assert!(block.scan(|_| {}).is_err());
        assert!(KeyGroups::new(&bytes[..2], &keys[0], keys.len()).is_err());
    }
}
