//! Reading a segment image: its fields and statistics, a term's postings, and the documents'
//! keys.

use crate::bytes::{Cursor, section};
use crate::error::CorruptSegment;
use crate::field::{FieldId, FieldSpec, Schema};
use crate::layout::{FieldEntry, KEY_BLOCK, Layout, build_impacts, split_term_key, term_key};
use crate::postings::ListReader;
use alloc::borrow::Cow;
use alloc::vec::Vec;
use concorde_index::Posting;
use concorde_rank::CollectionStats;

/// An opened segment image.
///
/// Opening checks that the sections add up and decodes the two small indexes (the first term of
/// each dictionary block, the first key of each key block); everything else is decoded when read,
/// and damage is an error at the read that meets it. [`Self::verify`] checks the whole image
/// against its checksum.
#[derive(Clone, Debug)]
pub struct Segment<'a> {
    layout: Layout<'a>,
    term_index: Vec<TermBlock<'a>>,
    key_index: Vec<KeyBlock<'a>>,
}

/// A dictionary block as the term index locates it.
#[derive(Clone, Copy, Debug)]
struct TermBlock<'a> {
    first: &'a [u8],
    block: usize,
    postings: usize,
    impacts: usize,
}

/// A key block as the key index locates it.
#[derive(Clone, Copy, Debug)]
struct KeyBlock<'a> {
    first: &'a [u8],
    offset: usize,
}

/// One field's statistics in a segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldStats {
    spec: FieldSpec,
    docs: u32,
    with_field: u32,
    total_len: u64,
    terms: u32,
}

impl FieldStats {
    /// The field.
    #[must_use]
    pub const fn spec(self) -> FieldSpec {
        self.spec
    }

    /// Documents with at least one unit in the field.
    #[must_use]
    pub const fn with_field(self) -> u32 {
        self.with_field
    }

    /// Distinct terms of the field.
    #[must_use]
    pub const fn terms(self) -> u32 {
        self.terms
    }

    /// The field's statistics for BM25: every document of the segment, deleted or not, and the
    /// total length of the field in them.
    #[must_use]
    pub fn collection(self) -> CollectionStats {
        CollectionStats::new(u64::from(self.docs), self.total_len)
    }
}

/// One term's postings in a segment.
#[derive(Clone, Copy, Debug)]
pub struct TermPostings<'a> {
    spec: FieldSpec,
    df: u32,
    list: &'a [u8],
    impacts: &'a [u8],
}

impl<'a> TermPostings<'a> {
    /// Documents of the segment containing the term, deleted or not.
    #[must_use]
    pub const fn df(self) -> u32 {
        self.df
    }

    /// A reader over the postings.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Postings`] when the list's header is damaged.
    pub fn reader(self) -> Result<ListReader<'a>, CorruptSegment> {
        Ok(ListReader::new(self.list, self.spec.frequencies())?)
    }

    /// Every posting, in docid order.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Postings`] when the list is damaged.
    pub fn postings(self) -> Result<Vec<Posting>, CorruptSegment> {
        Ok(self.reader()?.collect()?)
    }

    /// The list's impact table: stored for a list of more than one block, otherwise built from
    /// the postings and `norms`, the field's norms.
    pub(crate) fn impacts(self, norms: &[u8]) -> Result<Cow<'a, [u8]>, CorruptSegment> {
        if !self.impacts.is_empty() {
            return Ok(Cow::Borrowed(self.impacts));
        }
        Ok(Cow::Owned(build_impacts(
            self.postings()?,
            self.spec,
            norms,
        )))
    }
}

impl<'a> Segment<'a> {
    /// Opens `image`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when `image` is not a segment image of a format this version reads,
    /// or its sections or indexes are damaged.
    pub fn open(image: &'a [u8]) -> Result<Self, CorruptSegment> {
        let layout = Layout::parse(image)?;
        let term_index = read_term_index(layout.term_index(), layout.term_block_count())?;
        let key_blocks = usize::try_from(layout.doc_count())
            .map_err(|_| CorruptSegment::Length)?
            .div_ceil(KEY_BLOCK);
        let key_index = read_key_index(layout.key_index(), key_blocks)?;
        Ok(Self {
            layout,
            term_index,
            key_index,
        })
    }

    /// Checks the image against the checksum in its footer.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Checksum`] when they differ.
    pub fn verify(&self) -> Result<(), CorruptSegment> {
        if self.layout.checksum_matches() {
            Ok(())
        } else {
            Err(CorruptSegment::Checksum)
        }
    }

    /// Documents in the segment, deleted or not; their docids are `0..doc_count`.
    #[must_use]
    pub const fn doc_count(&self) -> u32 {
        self.layout.doc_count()
    }

    /// The segment's schema.
    #[must_use]
    pub fn schema(&self) -> Schema {
        self.layout.schema()
    }

    /// The statistics of `field`, or `None` when the segment does not have it.
    #[must_use]
    pub fn field(&self, field: FieldId) -> Option<FieldStats> {
        self.entry(field).map(|entry| FieldStats {
            spec: entry.spec(),
            docs: self.doc_count(),
            with_field: entry.with_field(),
            total_len: entry.total_len(),
            terms: entry.terms(),
        })
    }

    fn entry(&self, field: FieldId) -> Option<&FieldEntry<'a>> {
        self.layout.field(field)
    }

    /// The norm byte of each document in `field`, by docid; empty when the field keeps none.
    #[must_use]
    pub fn norms(&self, field: FieldId) -> &'a [u8] {
        self.entry(field).map_or(&[], FieldEntry::norms)
    }

    /// The length of each document in `field`, by docid.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the lengths are damaged.
    pub fn lengths(&self, field: FieldId) -> Result<Vec<u32>, CorruptSegment> {
        let Some(entry) = self.entry(field) else {
            return Ok(Vec::new());
        };
        let mut cursor = Cursor::new(entry.lengths());
        let count = usize::try_from(self.doc_count()).map_err(|_| CorruptSegment::Length)?;
        let lengths = (0..count)
            .map(|_| cursor.varint_u32())
            .collect::<Result<Vec<_>, _>>()?;
        if cursor.is_done() {
            Ok(lengths)
        } else {
            Err(CorruptSegment::Length)
        }
    }

    /// The postings of `term` in `field`, or `None` when the segment does not have the term.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the dictionary block holding it is damaged.
    pub fn term(
        &self,
        field: FieldId,
        term: &[u8],
    ) -> Result<Option<TermPostings<'a>>, CorruptSegment> {
        let target = term_key(field, term);
        let Some(entry) = self.entry(field) else {
            return Ok(None);
        };
        let spec = entry.spec();
        let block = self
            .term_index
            .partition_point(|block| block.first <= target.as_slice());
        let Some(at) = block.checked_sub(1) else {
            return Ok(None);
        };
        let mut found = None;
        self.scan_block(at, |key, postings| match key.cmp(target.as_slice()) {
            core::cmp::Ordering::Less => Scan::Continue,
            core::cmp::Ordering::Equal => {
                found = Some(postings.with(spec));
                Scan::Stop
            }
            core::cmp::Ordering::Greater => Scan::Stop,
        })?;
        Ok(found)
    }

    /// Every term key with its postings, in dictionary order.
    pub(crate) fn terms(&self) -> Result<Vec<(Vec<u8>, TermPostings<'a>)>, CorruptSegment> {
        let mut raw = Vec::new();
        for at in 0..self.term_index.len() {
            self.scan_block(at, |key, term| {
                raw.push((key.to_vec(), term));
                Scan::Continue
            })?;
        }
        raw.into_iter()
            .map(|(key, term)| {
                let spec = split_term_key(&key)
                    .and_then(|(field, _)| self.entry(field))
                    .ok_or(CorruptSegment::Order)?
                    .spec();
                Ok((key, term.with(spec)))
            })
            .collect()
    }

    /// Calls `visit` on each entry of dictionary block `at` until it says to stop.
    fn scan_block(
        &self,
        at: usize,
        mut visit: impl FnMut(&[u8], RawTerm<'a>) -> Scan,
    ) -> Result<(), CorruptSegment> {
        let block = self.term_index.get(at).ok_or(CorruptSegment::Order)?;
        let end = self
            .term_index
            .get(at.saturating_add(1))
            .map_or_else(|| self.layout.term_blocks().len(), |next| next.block);
        let bytes =
            self.layout
                .term_blocks()
                .get(block.block..end)
                .ok_or(CorruptSegment::Truncated {
                    offset: block.block,
                })?;
        let mut cursor = Cursor::new(bytes);
        let count = cursor.len()?;
        let mut key: Vec<u8> = Vec::new();
        let (mut postings_at, mut impacts_at) = (block.postings, block.impacts);
        for index in 0..count {
            let shared = cursor.len()?;
            let suffix = cursor.bytes()?;
            // The first key starts empty, so it shares nothing.
            if shared > key.len() {
                return Err(CorruptSegment::Order);
            }
            let previous = key.clone();
            key.truncate(shared);
            key.extend_from_slice(suffix);
            let ordered = if index == 0 {
                key.as_slice() == block.first
            } else {
                key > previous
            };
            if !ordered {
                return Err(CorruptSegment::Order);
            }
            let df = cursor.varint_u32()?;
            let list_len = cursor.len()?;
            let impacts_len = cursor.len()?;
            let list = section(self.layout.postings(), postings_at, list_len)?;
            let impacts = section(self.layout.impacts(), impacts_at, impacts_len)?;
            postings_at = postings_at.saturating_add(list_len);
            impacts_at = impacts_at.saturating_add(impacts_len);
            if visit(&key, RawTerm { df, list, impacts }) == Scan::Stop {
                return Ok(());
            }
        }
        if cursor.is_done() {
            Ok(())
        } else {
            Err(CorruptSegment::Length)
        }
    }

    /// The key of `docid`, or `None` past the last document.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the key block holding it is damaged.
    pub fn key(&self, docid: u32) -> Result<Option<Vec<u8>>, CorruptSegment> {
        let docid = usize::try_from(docid).map_err(|_| CorruptSegment::Length)?;
        let (block, within) = (
            docid.checked_div(KEY_BLOCK).unwrap_or(0),
            docid.checked_rem(KEY_BLOCK).unwrap_or(0),
        );
        if self.key_index.get(block).is_none() {
            return Ok(None);
        }
        let mut found = None;
        self.scan_keys(block, |index, key| {
            if index == within {
                found = Some(key.to_vec());
                Scan::Stop
            } else {
                Scan::Continue
            }
        })?;
        Ok(found)
    }

    /// The docid of the document with key `key`, or `None` when the segment has none.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the key block that would hold it is damaged.
    pub fn docid(&self, key: &[u8]) -> Result<Option<u32>, CorruptSegment> {
        let block = self.key_index.partition_point(|block| block.first <= key);
        let Some(at) = block.checked_sub(1) else {
            return Ok(None);
        };
        let mut found = None;
        self.scan_keys(at, |index, candidate| match candidate.cmp(key) {
            core::cmp::Ordering::Less => Scan::Continue,
            core::cmp::Ordering::Equal => {
                found = Some(index);
                Scan::Stop
            }
            core::cmp::Ordering::Greater => Scan::Stop,
        })?;
        let Some(index) = found else {
            return Ok(None);
        };
        let docid = at.saturating_mul(KEY_BLOCK).saturating_add(index);
        Ok(Some(
            u32::try_from(docid).map_err(|_| CorruptSegment::Length)?,
        ))
    }

    /// Every document key, in docid order.
    pub(crate) fn keys(&self) -> Result<Vec<Vec<u8>>, CorruptSegment> {
        let mut keys = Vec::new();
        for block in 0..self.key_index.len() {
            self.scan_keys(block, |_, key| {
                keys.push(key.to_vec());
                Scan::Continue
            })?;
        }
        if keys.len() == usize::try_from(self.doc_count()).unwrap_or(usize::MAX) {
            Ok(keys)
        } else {
            Err(CorruptSegment::Length)
        }
    }

    /// Calls `visit` with each key of key block `block` and its position in the block until it
    /// says to stop. Keys must strictly increase.
    fn scan_keys(
        &self,
        block: usize,
        mut visit: impl FnMut(usize, &[u8]) -> Scan,
    ) -> Result<(), CorruptSegment> {
        let entry = self.key_index.get(block).ok_or(CorruptSegment::Order)?;
        let end = self
            .key_index
            .get(block.saturating_add(1))
            .map_or_else(|| self.layout.keys().len(), |next| next.offset);
        let bytes = self
            .layout
            .keys()
            .get(entry.offset..end)
            .ok_or(CorruptSegment::Truncated {
                offset: entry.offset,
            })?;
        let docs = usize::try_from(self.doc_count()).map_err(|_| CorruptSegment::Length)?;
        let count = docs
            .saturating_sub(block.saturating_mul(KEY_BLOCK))
            .min(KEY_BLOCK);
        let mut cursor = Cursor::new(bytes);
        let mut key: Vec<u8> = Vec::new();
        for index in 0..count {
            let shared = cursor.len()?;
            let suffix = cursor.bytes()?;
            if shared > key.len() {
                return Err(CorruptSegment::Order);
            }
            let previous = key.clone();
            key.truncate(shared);
            key.extend_from_slice(suffix);
            let ordered = if index == 0 {
                key.as_slice() == entry.first
            } else {
                key > previous
            };
            if !ordered {
                return Err(CorruptSegment::Order);
            }
            if visit(index, &key) == Scan::Stop {
                return Ok(());
            }
        }
        if cursor.is_done() {
            Ok(())
        } else {
            Err(CorruptSegment::Length)
        }
    }
}

/// A dictionary entry before its field is known.
#[derive(Clone, Copy, Debug)]
struct RawTerm<'a> {
    df: u32,
    list: &'a [u8],
    impacts: &'a [u8],
}

impl<'a> RawTerm<'a> {
    /// The entry as postings of a field `spec`.
    const fn with(self, spec: FieldSpec) -> TermPostings<'a> {
        TermPostings {
            spec,
            df: self.df,
            list: self.list,
            impacts: self.impacts,
        }
    }
}

/// Whether a scan goes on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scan {
    Continue,
    Stop,
}

/// Decodes the term index: `count` blocks, first keys strictly increasing.
fn read_term_index(bytes: &[u8], count: u32) -> Result<Vec<TermBlock<'_>>, CorruptSegment> {
    let mut cursor = Cursor::new(bytes);
    let mut blocks: Vec<TermBlock<'_>> = Vec::new();
    for _ in 0..count {
        let block = TermBlock {
            first: cursor.bytes()?,
            block: cursor.len()?,
            postings: cursor.len()?,
            impacts: cursor.len()?,
        };
        if let Some(previous) = blocks.last()
            && (previous.first >= block.first
                || previous.block >= block.block
                || previous.postings >= block.postings
                || previous.impacts > block.impacts)
        {
            return Err(CorruptSegment::Order);
        }
        blocks.push(block);
    }
    if cursor.is_done() {
        Ok(blocks)
    } else {
        Err(CorruptSegment::Length)
    }
}

/// Decodes the key index: `count` blocks, first keys strictly increasing.
fn read_key_index(bytes: &[u8], count: usize) -> Result<Vec<KeyBlock<'_>>, CorruptSegment> {
    let mut cursor = Cursor::new(bytes);
    let mut blocks: Vec<KeyBlock<'_>> = Vec::new();
    for _ in 0..count {
        let block = KeyBlock {
            first: cursor.bytes()?,
            offset: cursor.len()?,
        };
        if let Some(previous) = blocks.last()
            && (previous.first >= block.first || previous.offset >= block.offset)
        {
            return Err(CorruptSegment::Order);
        }
        blocks.push(block);
    }
    if cursor.is_done() {
        Ok(blocks)
    } else {
        Err(CorruptSegment::Length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bytes::{put_bytes, put_len};

    fn term_index(entries: &[(&[u8], usize, usize, usize)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(first, block, postings, impacts) in entries {
            put_bytes(&mut out, first);
            put_len(&mut out, block);
            put_len(&mut out, postings);
            put_len(&mut out, impacts);
        }
        out
    }

    #[test]
    fn term_indexes_must_strictly_increase() {
        let good = term_index(&[(b"a", 0, 0, 0), (b"b", 10, 5, 0)]);
        assert_eq!(read_term_index(&good, 2).unwrap().len(), 2);
        assert_eq!(
            read_term_index(&good, 1).unwrap_err(),
            CorruptSegment::Length
        );
        for bad in [
            [(b"a", 0, 0, 0), (b"a", 10, 5, 0)],
            [(b"a", 10, 0, 0), (b"b", 10, 5, 0)],
            [(b"a", 0, 5, 0), (b"b", 10, 5, 0)],
            [(b"a", 0, 0, 3), (b"b", 10, 5, 2)],
        ] {
            let bytes = term_index(&bad.map(|(k, b, p, i)| (&k[..], b, p, i)));
            assert_eq!(
                read_term_index(&bytes, 2).unwrap_err(),
                CorruptSegment::Order
            );
        }
        // Impact tables may be empty, so their offsets may repeat.
        let repeat = term_index(&[(b"a", 0, 0, 3), (b"b", 10, 5, 3)]);
        assert!(read_term_index(&repeat, 2).is_ok());
    }

    #[test]
    fn long_lists_lend_their_stored_impacts_and_short_ones_build_them() {
        use crate::{Analyzer, Document, FieldSpec, SegmentWriter};
        let field = FieldId::new(0);
        let schema = Schema::new([FieldSpec::new(field, Analyzer::new(0, 0))]).unwrap();
        let mut writer = SegmentWriter::new(schema);
        for n in 0..200 {
            let mut doc = Document::new(alloc::format!("{n:03}").into_bytes());
            doc.add(
                field,
                if n < 3 {
                    ["all", "few"]
                } else {
                    ["all", "all"]
                },
            );
            writer.add(doc).unwrap();
        }
        let image = writer.finish().unwrap();
        let segment = Segment::open(&image).unwrap();
        let norms = segment.norms(field);
        let all = segment.term(field, b"all").unwrap().unwrap();
        assert!(matches!(all.impacts(norms).unwrap(), Cow::Borrowed(stored) if !stored.is_empty()));
        let few = segment.term(field, b"few").unwrap().unwrap();
        let built = few.impacts(norms).unwrap();
        assert!(matches!(built, Cow::Owned(_)));
        assert_eq!(
            *built,
            build_impacts(few.postings().unwrap(), few.spec, norms)
        );
        assert!(!built.is_empty());
    }

    #[test]
    fn key_indexes_must_strictly_increase() {
        let index = |entries: &[(&[u8], usize)]| {
            let mut out = Vec::new();
            for &(first, offset) in entries {
                put_bytes(&mut out, first);
                put_len(&mut out, offset);
            }
            out
        };
        assert!(read_key_index(&index(&[(b"a", 0), (b"b", 4)]), 2).is_ok());
        for bad in [
            [(&b"a"[..], 0), (&b"a"[..], 4)],
            [(&b"a"[..], 4), (&b"b"[..], 4)],
        ] {
            assert_eq!(
                read_key_index(&index(&bad), 2).unwrap_err(),
                CorruptSegment::Order
            );
        }
        assert_eq!(
            read_key_index(&index(&[(b"a", 0)]), 0).unwrap_err(),
            CorruptSegment::Length
        );
    }
}
