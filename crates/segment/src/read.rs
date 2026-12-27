//! Reading a segment image: its fields and statistics, a term's postings, and the documents'
//! keys.

use crate::blocks::{Key, KeyGroups};
use crate::blocks::{ListBase, TermGroups, TermLists};
use crate::bytes::{Cursor, compare};
use crate::error::CorruptSegment;
use crate::field::Positions;
use crate::field::{FieldId, FieldSpec, Schema};
use crate::layout::{
    FieldEntry, KEY_BLOCK, LIST_LEN_BYTES, Layout, build_impacts, split_positional, split_term_key,
    term_key,
};
use crate::postings::ListReader;
use crate::postings::PositionLists;
use crate::source::{Source, Span, read_span};
use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use concorde_index::Posting;
use concorde_rank::CollectionStats;
use core::ops::Range;

/// An opened segment image, read from its [`Source`].
///
/// Opening checks that the sections add up and keeps in memory what every query reads: the two
/// small indexes (the first term of each dictionary block, the first key of each key block), the
/// last key and each field's norms. Everything else is read from the source when needed, and damage is an
/// error at the read that meets it. [`Self::verify`] checks the whole image against its checksum.
#[derive(Clone, Debug)]
pub struct Segment<S> {
    source: S,
    layout: Layout,
    term_index: Vec<TermBlock>,
    key_index: Vec<KeyBlock>,
    /// The greatest key, empty without documents: a key above it needs no block read.
    last_key: Key,
    norms: BTreeMap<FieldId, Vec<u8>>,
}

/// What [`Segment::walk_terms`] does with the dictionary.
pub(crate) trait TermWalk {
    /// Takes `term` and where its lists are, and says where to go on.
    fn visit(&mut self, term: &[u8], lists: TermLists) -> Step;
}

/// Where a walk goes on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// To the next term.
    Next,
    /// To the first term at or after these bytes: none before them is wanted.
    Seek(Vec<u8>),
    /// No later term is wanted.
    Stop,
}

/// A walk through one dictionary block: the terms it wants start at `from` in `field`.
struct BlockWalk<'w, W> {
    field: FieldId,
    from: Vec<u8>,
    walk: &'w mut W,
    /// Where the walk stands after the entries so far.
    step: Result<Step, CorruptSegment>,
}

impl<W: TermWalk> BlockWalk<'_, W> {
    /// Hands the walk the entry of `key` if it is a term of the field at or after `from` and the
    /// walk goes on, moving `from` to where a seek asks. Terms of other fields pass unvisited;
    /// [`Segment::walk_terms`] stops at the first block past the field.
    fn entry(&mut self, key: &[u8], lists: TermLists) {
        let Ok(Step::Next | Step::Seek(_)) = self.step else {
            return;
        };
        let Some((of, term)) = split_term_key(key) else {
            self.step = Err(CorruptSegment::Order);
            return;
        };
        if of == self.field && term >= self.from.as_slice() {
            let next = self.walk.visit(term, lists);
            if let Step::Seek(target) = &next {
                self.from.clone_from(target);
            }
            self.step = Ok(next);
        }
    }
}

/// A dictionary block as the term index locates it.
#[derive(Clone, Debug)]
struct TermBlock {
    first: Vec<u8>,
    block: usize,
    postings: usize,
    impacts: usize,
}

/// A key block as the key index locates it.
#[derive(Clone, Debug)]
struct KeyBlock {
    first: Vec<u8>,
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

/// One term's postings in a segment, read from its source; their positions are read when asked
/// for.
#[derive(Clone, Debug)]
pub struct TermPostings<'s> {
    spec: FieldSpec,
    df: u32,
    list: Cow<'s, [u8]>,
    impacts: Cow<'s, [u8]>,
    positions: Option<Stored<'s>>,
}

/// Bytes of a source not read yet.
#[derive(Clone, Copy)]
struct Stored<'s> {
    source: &'s dyn Source,
    span: Span,
}

impl core::fmt::Debug for Stored<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Stored")
            .field("span", &self.span)
            .finish_non_exhaustive()
    }
}

impl<'s> TermPostings<'s> {
    /// Documents of the segment containing the term, deleted or not.
    #[must_use]
    pub const fn df(&self) -> u32 {
        self.df
    }

    /// A reader over the postings.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Postings`] when the list's header is damaged.
    pub fn reader(&self) -> Result<ListReader<'_>, CorruptSegment> {
        Ok(ListReader::new(&self.list, self.spec.frequencies())?)
    }

    /// Every posting, in docid order.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Postings`] when the list is damaged.
    pub fn postings(&self) -> Result<Vec<Posting>, CorruptSegment> {
        Ok(self.reader()?.collect()?)
    }

    /// The postings' positions, read from the source now; `None` when the field keeps none.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the list's header or the positions' block starts are damaged.
    pub fn positions(&self) -> Result<Option<PositionLists<'s>>, CorruptSegment> {
        let Some(stored) = self.positions else {
            return Ok(None);
        };
        let count = concorde_index::PostingReader::len(&self.reader()?);
        let bytes = read_span(stored.source, stored.span)?;
        PositionLists::new(bytes, count).map(Some)
    }

    /// The list's impact table: stored for a list of more than one block, otherwise built from
    /// the postings and `norms`, the field's norms.
    pub(crate) fn impacts(&self, norms: &[u8]) -> Result<Cow<'_, [u8]>, CorruptSegment> {
        if !self.impacts.is_empty() {
            return Ok(Cow::Borrowed(&self.impacts));
        }
        Ok(Cow::Owned(build_impacts(
            self.postings()?,
            self.spec,
            norms,
        )))
    }
}

impl<S: Source> Segment<S> {
    /// Opens the image in `source`.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when `source` does not hold a segment image of a format this version
    /// reads, or its sections or indexes are damaged.
    pub fn open(source: S) -> Result<Self, CorruptSegment> {
        let layout = Layout::parse(&source)?;
        let term_index = read_term_index(
            &read_span(&source, layout.term_index())?,
            layout.term_block_count(),
        )?;
        let key_blocks = usize::try_from(layout.doc_count())
            .map_err(|_| CorruptSegment::Length)?
            .div_ceil(KEY_BLOCK);
        let key_index = read_key_index(&read_span(&source, layout.key_index())?, key_blocks)?;
        let norms = layout
            .schema()
            .fields()
            .iter()
            .filter_map(|spec| layout.field(spec.id()))
            .map(|entry| {
                let norms = read_span(&source, entry.norms())?;
                Ok((entry.spec().id(), norms.into_owned()))
            })
            .collect::<Result<_, CorruptSegment>>()?;
        let mut segment = Self {
            source,
            layout,
            term_index,
            key_index,
            last_key: Key::default(),
            norms,
        };
        if let Some(last) = segment.doc_count().checked_sub(1) {
            segment.last_key = segment.key(last)?.ok_or(CorruptSegment::Length)?;
        }
        Ok(segment)
    }

    /// Checks the image against the checksum in its footer.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Checksum`] when they differ.
    pub fn verify(&self) -> Result<(), CorruptSegment> {
        if self.layout.checksum_matches(&self.source) {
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
        self.entry(field).map(|entry| {
            let totals = entry.totals();
            FieldStats {
                spec: entry.spec(),
                docs: self.doc_count(),
                with_field: totals.with_field(),
                total_len: totals.total_len(),
                terms: totals.terms(),
            }
        })
    }

    fn entry(&self, field: FieldId) -> Option<&FieldEntry> {
        self.layout.field(field)
    }

    /// Reads `span` of the image.
    fn read(&self, span: Span) -> Result<Cow<'_, [u8]>, CorruptSegment> {
        read_span(&self.source, span)
    }

    /// The norm byte of each document in `field`, by docid; empty when the field keeps none.
    #[must_use]
    pub fn norms(&self, field: FieldId) -> &[u8] {
        self.norms.get(&field).map_or(&[], Vec::as_slice)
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
        let bytes = self.read(entry.lengths())?;
        let mut cursor = Cursor::new(&bytes);
        let count = usize::try_from(self.doc_count()).map_err(|_| CorruptSegment::Length)?;
        let lengths = (0..count)
            .map(|_| cursor.varint_u32())
            .collect::<Result<Vec<_>, _>>()?;
        cursor.finish()?;
        Ok(lengths)
    }

    /// The postings of `term` in `field`, or `None` when the segment does not have the term.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the dictionary block holding it or its lists are damaged.
    pub fn term(
        &self,
        field: FieldId,
        term: &[u8],
    ) -> Result<Option<TermPostings<'_>>, CorruptSegment> {
        let Some(entry) = self.entry(field) else {
            return Ok(None);
        };
        let spec = entry.spec();
        self.term_lists(field, term)?
            .map(|lists| self.postings_of(lists, spec))
            .transpose()
    }

    /// Where the lists of `term` in `field` are, or `None` when the segment does not have it.
    pub(crate) fn term_lists(
        &self,
        field: FieldId,
        term: &[u8],
    ) -> Result<Option<TermLists>, CorruptSegment> {
        if self.entry(field).is_none() {
            return Ok(None);
        }
        let target = term_key(field, term);
        let block = self
            .term_index
            .partition_point(|block| block.first.as_slice() <= target.as_slice());
        let Some(at) = block.checked_sub(1) else {
            return Ok(None);
        };
        self.with_term_block(at, |block| block.find(&target))
    }

    /// Hands `walk` the terms of `field` from `from` on, in byte order, until it stops. A seek
    /// past the end of the block being read goes straight to the block holding its target, so
    /// the blocks between are never read.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a dictionary block it reads is damaged.
    pub(crate) fn walk_terms(
        &self,
        field: FieldId,
        from: &[u8],
        walk: &mut impl TermWalk,
    ) -> Result<(), CorruptSegment> {
        let mut from = from.to_vec();
        let mut at = self.block_of(field, &from);
        while let Some(block) = self.term_index.get(at) {
            if split_term_key(&block.first).is_some_and(|(of, _)| of > field) {
                return Ok(());
            }
            match self.walk_block(at, field, from, walk)? {
                (Step::Stop, _) => return Ok(()),
                (Step::Next | Step::Seek(_), last) => from = last,
            }
            at = self.block_of(field, &from).max(at.saturating_add(1));
        }
        Ok(())
    }

    /// The dictionary block that would hold `term` of `field`: the last whose first key is not
    /// after it, or the first.
    fn block_of(&self, field: FieldId, term: &[u8]) -> usize {
        let key = term_key(field, term);
        self.term_index
            .partition_point(|block| block.first.as_slice() <= key.as_slice())
            .saturating_sub(1)
    }

    /// Hands `walk` the terms of `field` from `from` on in dictionary block `at`, and says
    /// whether the walk goes on past the block, and from where.
    fn walk_block(
        &self,
        at: usize,
        field: FieldId,
        from: Vec<u8>,
        walk: &mut impl TermWalk,
    ) -> Result<(Step, Vec<u8>), CorruptSegment> {
        let mut entries = BlockWalk {
            field,
            from,
            walk,
            step: Ok(Step::Next),
        };
        self.with_term_block(at, |terms| {
            terms.scan(|key, lists| entries.entry(key, lists))
        })?;
        Ok((entries.step?, entries.from))
    }

    /// Dictionary blocks in the image.
    pub(crate) const fn term_block_count(&self) -> usize {
        self.term_index.len()
    }

    /// The entries of dictionary block `at`, in order: each term key, its field's spec and where
    /// its lists are.
    pub(crate) fn term_entries(
        &self,
        at: usize,
    ) -> Result<Vec<(Vec<u8>, FieldSpec, TermLists)>, CorruptSegment> {
        let mut raw = Vec::new();
        self.with_term_block(at, |block| {
            block.scan(|key, lists| raw.push((key.to_vec(), lists)))
        })?;
        raw.into_iter()
            .map(|(key, lists)| {
                let spec = split_term_key(&key)
                    .and_then(|(field, _)| self.entry(field))
                    .ok_or(CorruptSegment::Order)?
                    .spec();
                Ok((key, spec, lists))
            })
            .collect()
    }

    /// Reads the lists of a dictionary entry as postings of a field `spec`, all but the
    /// positions.
    pub(crate) fn postings_of(
        &self,
        lists: TermLists,
        spec: FieldSpec,
    ) -> Result<TermPostings<'_>, CorruptSegment> {
        let (list, positions) = match spec.positions() {
            Positions::Omitted => (lists.list(), None),
            Positions::Kept => {
                let stored = lists.list();
                let head = stored.sub(0, stored.len().min(LIST_LEN_BYTES))?;
                let (list, positions) = split_positional(stored, &self.read(head)?)?;
                let source: &dyn Source = &self.source;
                (
                    list,
                    Some(Stored {
                        source,
                        span: positions,
                    }),
                )
            }
        };
        Ok(TermPostings {
            spec,
            df: lists.df(),
            list: self.read(list)?,
            impacts: self.read(lists.impacts())?,
            positions,
        })
    }

    /// Reads dictionary block `at` and hands it to `read` with where its lists start.
    fn with_term_block<T>(
        &self,
        at: usize,
        read: impl FnOnce(&TermGroups<'_>) -> Result<T, CorruptSegment>,
    ) -> Result<T, CorruptSegment> {
        let block = self.term_index.get(at).ok_or(CorruptSegment::Order)?;
        let end = self
            .term_index
            .get(at.saturating_add(1))
            .map_or_else(|| self.layout.term_blocks().len(), |next| next.block);
        let blocks = self.layout.term_blocks();
        let bytes = self.read(blocks.sub(block.block, end.saturating_sub(block.block))?)?;
        let base = ListBase::new(
            self.layout.postings(),
            block.postings,
            self.layout.impacts(),
            block.impacts,
        )?;
        read(&TermGroups::new(&bytes, &block.first, base)?)
    }

    /// The key of `docid`, or `None` past the last document.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the key block holding it is damaged.
    pub fn key(&self, docid: u32) -> Result<Option<Key>, CorruptSegment> {
        let docid = usize::try_from(docid).map_err(|_| CorruptSegment::Length)?;
        let (block, within) = (
            docid.checked_div(KEY_BLOCK).unwrap_or(0),
            docid.checked_rem(KEY_BLOCK).unwrap_or(0),
        );
        if self.key_index.get(block).is_none() {
            return Ok(None);
        }
        self.with_key_block(block, |keys| keys.key(within))
    }

    /// The docid of the document with key `key`, or `None` when the segment has none.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when the key block that would hold it is damaged.
    pub fn docid(&self, key: &[u8]) -> Result<Option<u32>, CorruptSegment> {
        if key > self.last_key.as_bytes() {
            return Ok(None);
        }
        let block = self
            .key_index
            .partition_point(|block| compare(&block.first, key).is_le());
        let Some(at) = block.checked_sub(1) else {
            return Ok(None);
        };
        let Some(index) = self.with_key_block(at, |keys| keys.position(key))? else {
            return Ok(None);
        };
        let docid = at.saturating_mul(KEY_BLOCK).saturating_add(index);
        Ok(Some(
            u32::try_from(docid).map_err(|_| CorruptSegment::Length)?,
        ))
    }

    /// The docids of the documents whose keys start at `start` and end before `end`, or run to
    /// the last key when there is no end: they follow one another, as the keys do.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a key block that would hold a bound is damaged.
    pub fn docids_between(
        &self,
        start: &[u8],
        end: Option<&[u8]>,
    ) -> Result<Range<u32>, CorruptSegment> {
        let start = self.docid_from(start)?;
        let end = end.map_or_else(|| Ok(self.doc_count()), |end| self.docid_from(end))?;
        Ok(start..end.max(start))
    }

    /// The first docid whose key is `key` or after it: the document count when none is.
    fn docid_from(&self, key: &[u8]) -> Result<u32, CorruptSegment> {
        let after = self
            .key_index
            .partition_point(|block| compare(&block.first, key).is_le());
        let Some(at) = after.checked_sub(1) else {
            return Ok(0);
        };
        let first =
            u32::try_from(at.saturating_mul(KEY_BLOCK)).map_err(|_| CorruptSegment::Length)?;
        let block = u32::try_from(KEY_BLOCK).map_err(|_| CorruptSegment::Length)?;
        let docids: Vec<u32> = (first..first.saturating_add(block).min(self.doc_count())).collect();
        let keys = self.keys_of(&docids)?;
        let before = keys.partition_point(|held| compare(held, key).is_lt());
        Ok(first.saturating_add(u32::try_from(before).map_err(|_| CorruptSegment::Length)?))
    }

    /// The keys of `docids` (ascending), each key block read and each group decoded at most once.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Order`] when `docids` are not ascending or one is past the last
    /// document, and [`CorruptSegment`] when a key block holding one is damaged.
    pub fn keys_of(&self, docids: &[u32]) -> Result<Vec<Key>, CorruptSegment> {
        let mut keys: Vec<Key> = Vec::with_capacity(docids.len());
        let blocks = docids.chunk_by(|a, b| key_block_of(*a) == key_block_of(*b));
        for chunk in blocks {
            let Some(&first) = chunk.first() else {
                continue;
            };
            let block = key_block_of(first);
            let start = block.saturating_mul(KEY_BLOCK);
            let within = chunk.iter().map(|&docid| {
                usize::try_from(docid)
                    .unwrap_or(usize::MAX)
                    .saturating_sub(start)
            });
            self.with_key_block(block, |groups| {
                groups.keys_at(within, |_, key| keys.push(Key::copied(key)))
            })?;
        }
        if keys.len() == docids.len() && docids.is_sorted() {
            Ok(keys)
        } else {
            Err(CorruptSegment::Order)
        }
    }

    /// The docids of `keys` (ascending), `None` for each the segment does not hold; each key
    /// block is read at most once.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment`] when a key block that would hold one is damaged.
    pub fn docids_of<K: AsRef<[u8]>>(
        &self,
        keys: &[K],
    ) -> Result<Vec<Option<u32>>, CorruptSegment> {
        let mut docids = alloc::vec![None; keys.len()];
        // Only the keys within the segment's range need a lookup.
        let Some(first) = self.key_index.first() else {
            return Ok(docids);
        };
        let start = keys.partition_point(|key| compare(key.as_ref(), &first.first).is_lt());
        let end = keys.partition_point(|key| compare(key.as_ref(), &self.last_key).is_le());
        let (Some(mut rest), Some(mut slots)) = (keys.get(start..end), docids.get_mut(start..end))
        else {
            return Ok(docids);
        };
        // Blocks ascend with the keys: each run of keys in one block is found by one search.
        let mut block = 0;
        while let Some(key) = rest.first() {
            block = self.block_holding(block, key.as_ref());
            let run = self
                .key_index
                .get(block.saturating_add(1))
                .map_or(rest.len(), |next| {
                    rest.partition_point(|key| compare(key.as_ref(), &next.first).is_lt())
                });
            let ((chunk, after), (chunk_slots, after_slots)) = (
                rest.split_at_checked(run.max(1)).unwrap_or((rest, &[])),
                core::mem::take(&mut slots)
                    .split_at_mut_checked(run.max(1))
                    .unwrap_or_default(),
            );
            self.docids_in(block, chunk, chunk_slots)?;
            (rest, slots) = (after, after_slots);
        }
        Ok(docids)
    }

    /// The last key block at or after `from` whose first key is at most `key` (`from` when none
    /// after it is).
    fn block_holding(&self, from: usize, key: &[u8]) -> usize {
        let after = self
            .key_index
            .get(from..)
            .unwrap_or_default()
            .partition_point(|block| compare(&block.first, key).is_le());
        from.saturating_add(after.saturating_sub(1))
    }

    /// Writes the docids of `keys` (ascending), which key block `block` would hold, to `docids`:
    /// those it does not hold stay as they are.
    fn docids_in<K: AsRef<[u8]>>(
        &self,
        block: usize,
        keys: &[K],
        docids: &mut [Option<u32>],
    ) -> Result<(), CorruptSegment> {
        let base = block.saturating_mul(KEY_BLOCK);
        let mut visit = |at: usize, index: usize| {
            if let Some(slot) = docids.get_mut(at) {
                *slot = u32::try_from(base.saturating_add(index)).ok();
            }
        };
        self.with_key_block(block, |groups| {
            groups.positions(keys.iter().enumerate(), &mut visit)
        })
    }

    /// The keys of key block `block`, in docid order.
    pub(crate) fn key_block(&self, block: usize) -> Result<Vec<Vec<u8>>, CorruptSegment> {
        let mut keys = Vec::with_capacity(KEY_BLOCK);
        self.with_key_block(block, |groups| groups.scan(|key| keys.push(key.to_vec())))?;
        Ok(keys)
    }

    /// The lengths in `field` of `count` documents whose first length starts `offset` bytes into
    /// the field's lengths, and how many bytes they take; fewer past the last document.
    pub(crate) fn lengths_at(
        &self,
        field: FieldId,
        offset: usize,
        count: usize,
    ) -> Result<(Vec<u32>, usize), CorruptSegment> {
        let Some(entry) = self.entry(field) else {
            return Ok((alloc::vec![0; count], 0));
        };
        let section = entry.lengths();
        let len = section
            .len()
            .saturating_sub(offset)
            .min(count.saturating_mul(MAX_U32_VARINT));
        let bytes = self.read(section.sub(offset, len)?)?;
        let mut cursor = Cursor::new(&bytes);
        let mut lengths = Vec::with_capacity(count);
        while lengths.len() < count && !cursor.is_done() {
            lengths.push(cursor.varint_u32()?);
        }
        Ok((lengths, cursor.offset()))
    }

    /// The checksum in the image's footer, which names its bytes.
    pub(crate) const fn checksum(&self) -> u64 {
        self.layout.checksum()
    }

    /// Reads key block `block` and hands it to `read`.
    fn with_key_block<T>(
        &self,
        block: usize,
        read: impl FnOnce(&KeyGroups<'_>) -> Result<T, CorruptSegment>,
    ) -> Result<T, CorruptSegment> {
        let entry = self.key_index.get(block).ok_or(CorruptSegment::Order)?;
        let end = self
            .key_index
            .get(block.saturating_add(1))
            .map_or_else(|| self.layout.keys().len(), |next| next.offset);
        let keys = self.layout.keys();
        let bytes = self.read(keys.sub(entry.offset, end.saturating_sub(entry.offset))?)?;
        let docs = usize::try_from(self.doc_count()).map_err(|_| CorruptSegment::Length)?;
        let count = docs
            .saturating_sub(block.saturating_mul(KEY_BLOCK))
            .min(KEY_BLOCK);
        read(&KeyGroups::new(&bytes, &entry.first, count)?)
    }
}

/// The most bytes a `u32` takes as LEB128.
const MAX_U32_VARINT: usize = 5;

/// The key block holding `docid`.
fn key_block_of(docid: u32) -> usize {
    usize::try_from(docid)
        .unwrap_or(usize::MAX)
        .checked_div(KEY_BLOCK)
        .unwrap_or(0)
}

/// Decodes the term index: `count` blocks, first keys strictly increasing.
fn read_term_index(bytes: &[u8], count: u32) -> Result<Vec<TermBlock>, CorruptSegment> {
    let mut cursor = Cursor::new(bytes);
    let mut blocks: Vec<TermBlock> = Vec::new();
    for _ in 0..count {
        let block = TermBlock {
            first: cursor.bytes()?.to_vec(),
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
    cursor.finish()?;
    Ok(blocks)
}

/// Decodes the key index: `count` blocks, first keys strictly increasing.
fn read_key_index(bytes: &[u8], count: usize) -> Result<Vec<KeyBlock>, CorruptSegment> {
    let mut cursor = Cursor::new(bytes);
    let mut blocks: Vec<KeyBlock> = Vec::new();
    for _ in 0..count {
        let block = KeyBlock {
            first: cursor.bytes()?.to_vec(),
            offset: cursor.len()?,
        };
        if let Some(previous) = blocks.last()
            && (previous.first >= block.first || previous.offset >= block.offset)
        {
            return Err(CorruptSegment::Order);
        }
        blocks.push(block);
    }
    cursor.finish()?;
    Ok(blocks)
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
