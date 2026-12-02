//! One block of the term dictionary, front-coded in restart groups ([`super::groups`]) whose
//! records also say where the group's first lists start.
//!
//! ```text
//! block   entry count (varint)
//!         | group records: (groups - 1) × (entry offset u32 | postings offset u64 | impacts offset u64)
//!         | entries
//! entry   bytes shared with the previous key of the group (varint) | the rest (bytes)
//!         | document frequency | posting list length | impact table length (varints)
//! ```
//!
//! List offsets count from the block's first lists, which the term index locates; a term's lists
//! follow its predecessors' in the block.

use super::front::put_front_coded;
use super::groups::{Groups, OFFSET_BYTES, put_offset, starts_group};
use crate::bytes::{Cursor, compare, put_bytes, put_len};
use crate::error::{BuildError, CorruptSegment};
use crate::source::Span;
use alloc::vec::Vec;
use core::cmp::Ordering;

/// Terms per restart group: the most a lookup decodes. A query looks up a few terms, so groups
/// favour a small dictionary.
pub(crate) const TERM_GROUP: usize = 16;

/// Bytes of a group record: the entry offset, then the two list offsets.
const RECORD_BYTES: usize = OFFSET_BYTES + 16;

/// A term's document frequency and where its lists are.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TermLists {
    df: u32,
    list: Span,
    impacts: Span,
}

impl TermLists {
    /// Its document frequency.
    pub(crate) const fn df(&self) -> u32 {
        self.df
    }

    /// Its posting list.
    pub(crate) const fn list(&self) -> Span {
        self.list
    }

    /// Its impact table.
    pub(crate) const fn impacts(&self) -> Span {
        self.impacts
    }
}

/// Where a block's lists start: the postings and impacts sections, from its first lists on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListBase {
    postings: Span,
    impacts: Span,
}

impl ListBase {
    /// The block whose first posting list starts at `first_postings` of `postings` and first
    /// impact table at `first_impacts` of `impacts`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Truncated`] when either lies past its section.
    pub(crate) fn new(
        postings: Span,
        first_postings: usize,
        impacts: Span,
        first_impacts: usize,
    ) -> Result<Self, CorruptSegment> {
        let rest = |section: Span, at: usize| section.sub(at, section.len().saturating_sub(at));
        Ok(Self {
            postings: rest(postings, first_postings)?,
            impacts: rest(impacts, first_impacts)?,
        })
    }
}

/// Where the next entry's lists start, from the block's first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Offsets {
    postings: usize,
    impacts: usize,
}

impl Offsets {
    /// The offsets a group record holds after its entry offset.
    fn read(record: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        let length = |value: u64| usize::try_from(value).map_err(|_| CorruptSegment::Length);
        Ok(Self {
            postings: length(record.u64()?)?,
            impacts: length(record.u64()?)?,
        })
    }

    /// Reads the rest of an entry after its key and moves past its lists.
    fn entry(
        &mut self,
        cursor: &mut Cursor<'_>,
        base: ListBase,
    ) -> Result<TermLists, CorruptSegment> {
        let df = cursor.varint_u32()?;
        let (list_len, impacts_len) = (cursor.len()?, cursor.len()?);
        let lists = TermLists {
            df,
            list: base.postings.sub(self.postings, list_len)?,
            impacts: base.impacts.sub(self.impacts, impacts_len)?,
        };
        self.postings = self.postings.saturating_add(list_len);
        self.impacts = self.impacts.saturating_add(impacts_len);
        Ok(lists)
    }
}

/// The open block of a dictionary being written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TermBlockWriter {
    entries: Vec<u8>,
    table: Vec<u8>,
    count: usize,
    previous: Vec<u8>,
    offsets: Offsets,
}

impl TermBlockWriter {
    /// Whether the block has no entry.
    pub(crate) const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Bytes of entries written so far.
    pub(crate) const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Appends the entry of `key` (greater than the block's previous) with document frequency
    /// `df` and lists of the given lengths.
    ///
    /// # Errors
    ///
    /// [`BuildError::BlockTooLarge`] when its group would start past a `u32` offset.
    pub(crate) fn push(
        &mut self,
        key: &[u8],
        df: usize,
        postings_len: usize,
        impacts_len: usize,
    ) -> Result<(), BuildError> {
        if starts_group::<TERM_GROUP>(self.count) {
            put_offset(&mut self.table, self.entries.len())?;
            self.table
                .extend_from_slice(&len_u64(self.offsets.postings).to_le_bytes());
            self.table
                .extend_from_slice(&len_u64(self.offsets.impacts).to_le_bytes());
            self.previous.clear();
        }
        put_front_coded(&mut self.entries, &self.previous, key);
        put_len(&mut self.entries, df);
        put_len(&mut self.entries, postings_len);
        put_len(&mut self.entries, impacts_len);
        self.previous.clear();
        self.previous.extend_from_slice(key);
        self.count = self.count.saturating_add(1);
        self.offsets.postings = self.offsets.postings.saturating_add(postings_len);
        self.offsets.impacts = self.offsets.impacts.saturating_add(impacts_len);
        Ok(())
    }

    /// Saves the open block: its entries and table so far, and where the next entry stands.
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        put_bytes(out, &self.entries);
        put_bytes(out, &self.table);
        put_len(out, self.count);
        put_bytes(out, &self.previous);
        put_len(out, self.offsets.postings);
        put_len(out, self.offsets.impacts);
    }

    /// Takes up a block [`Self::encode`] saved.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the saved bytes are damaged.
    pub(crate) fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        Ok(Self {
            entries: cursor.bytes()?.to_vec(),
            table: cursor.bytes()?.to_vec(),
            count: cursor.len()?,
            previous: cursor.bytes()?.to_vec(),
            offsets: Offsets {
                postings: cursor.len()?,
                impacts: cursor.len()?,
            },
        })
    }

    /// Appends the block to `out` and starts a new one.
    pub(crate) fn finish(&mut self, out: &mut Vec<u8>) {
        put_len(out, self.count);
        out.append(&mut self.table);
        out.append(&mut self.entries);
        *self = Self::default();
    }
}

/// A `usize` offset as a record's `u64`.
fn len_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

/// A dictionary block as read.
#[derive(Debug)]
pub(crate) struct TermGroups<'a> {
    groups: Groups<'a, TERM_GROUP>,
    base: ListBase,
}

impl<'a> TermGroups<'a> {
    /// The block in `bytes`, whose first key is `first` and whose lists start at `base`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when its count or table does not fit.
    pub(crate) fn new(
        bytes: &'a [u8],
        first: &'a [u8],
        base: ListBase,
    ) -> Result<Self, CorruptSegment> {
        let mut cursor = Cursor::new(bytes);
        let count = cursor.len()?;
        let rest = bytes.get(cursor.offset()..).unwrap_or_default();
        Ok(Self {
            groups: Groups::new(rest, first, count, RECORD_BYTES)?,
            base,
        })
    }

    /// The lists of `key`, or `None` when the block does not hold it.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a group it reads is damaged.
    pub(crate) fn find(&self, key: &[u8]) -> Result<Option<TermLists>, CorruptSegment> {
        let group = self.groups.search(key)?;
        let (mut cursor, mut keys, record) = self.groups.open(group)?;
        let mut offsets = record
            .map(|mut record| Offsets::read(&mut record))
            .transpose()?
            .unwrap_or_default();
        for _ in self.groups.range(group) {
            let order = compare(keys.next_key(&mut cursor)?, key);
            let lists = offsets.entry(&mut cursor, self.base)?;
            match order {
                Ordering::Less => {}
                Ordering::Equal => return Ok(Some(lists)),
                Ordering::Greater => return Ok(None),
            }
        }
        Ok(None)
    }

    /// Every entry in order with its key, checking that groups start where the table says and
    /// the entries end with the last.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the block is damaged or out of order.
    pub(crate) fn scan(
        &self,
        mut visit: impl FnMut(&[u8], TermLists),
    ) -> Result<(), CorruptSegment> {
        let (mut cursor, mut keys, _) = self.groups.open(0)?;
        let mut offsets = Offsets::default();
        for index in 0..self.groups.count() {
            if let Some(mut record) = self.groups.check(index, &cursor)?
                && Offsets::read(&mut record)? != offsets
            {
                return Err(CorruptSegment::Order);
            }
            let key = keys.next_key(&mut cursor)?;
            visit(key, offsets.entry(&mut cursor, self.base)?);
        }
        cursor.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block of `count` terms, term `n` with document frequency `n`, lists `n` and `2n` long,
    /// and a base over sections long enough for them.
    fn block(count: usize) -> (Vec<Vec<u8>>, Vec<u8>, ListBase) {
        let keys: Vec<Vec<u8>> = (0..count)
            .map(|n| alloc::format!("term{:04}", n.saturating_mul(2)).into_bytes())
            .collect();
        let mut writer = TermBlockWriter::default();
        for (n, key) in keys.iter().enumerate() {
            writer.push(key, n, n, n.saturating_mul(2)).unwrap();
        }
        let mut bytes = Vec::new();
        writer.finish(&mut bytes);
        assert!(writer.is_empty());
        let total = count.saturating_mul(count);
        let base = ListBase::new(
            Span::new(0, total.saturating_add(7)),
            7,
            Span::new(0, total.saturating_mul(2).saturating_add(3)),
            3,
        )
        .unwrap();
        (keys, bytes, base)
    }

    #[test]
    fn groups_find_entries_and_their_lists() {
        for count in [1, TERM_GROUP, TERM_GROUP.saturating_add(1), 100] {
            let (keys, bytes, base) = block(count);
            let groups = TermGroups::new(&bytes, &keys[0], base).unwrap();
            let mut postings = 0usize;
            for (n, key) in keys.iter().enumerate() {
                let lists = groups.find(key).unwrap().unwrap();
                assert_eq!(lists.df(), u32::try_from(n).unwrap());
                assert_eq!(lists.list(), Span::new(postings.saturating_add(7), n));
                assert_eq!(
                    lists.impacts(),
                    Span::new(
                        postings.saturating_mul(2).saturating_add(3),
                        n.saturating_mul(2)
                    )
                );
                postings = postings.saturating_add(n);
                let mut absent = key.clone();
                absent.push(b'!');
                assert!(groups.find(&absent).unwrap().is_none());
            }
            assert!(groups.find(b"a").unwrap().is_none());
            assert!(groups.find(b"z").unwrap().is_none());
            let mut scanned = Vec::new();
            groups
                .scan(|key, lists| scanned.push((key.to_vec(), lists.df())))
                .unwrap();
            assert_eq!(scanned.len(), count);
            assert!(scanned.iter().map(|(key, _)| key).eq(keys.iter()));
        }
    }

    #[test]
    fn a_misplaced_group_start_is_an_error() {
        let (keys, mut bytes, base) = block(TERM_GROUP.saturating_add(1));
        // The one record's postings offset, moved on: after the count byte and the entry offset.
        bytes[5] = bytes[5].wrapping_add(1);
        let groups = TermGroups::new(&bytes, &keys[0], base).unwrap();
        assert_eq!(groups.scan(|_, _| {}), Err(CorruptSegment::Order));
        assert!(TermGroups::new(&bytes[..3], &keys[0], base).is_err());
    }
}
