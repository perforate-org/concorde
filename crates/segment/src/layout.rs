//! The segment image: one definition of its bytes, written by [`Draft::encode`] and read by
//! [`Layout::parse`].
//!
//! ```text
//! header     magic "CSEG" | format u16 | field count u16 | doc count u32 | term blocks u32
//!            | term index, term blocks, postings, impacts, key index, keys: length u64 each
//! fields     per field: id u16 | options u8 | analyzer id u32 | analyzer version u32
//!            | documents with the field u32 | total length u64 | terms u32 | lengths bytes u64
//! sections   term index | term blocks | postings | impacts | key index | keys
//!            | per field: norms (doc count bytes, when kept) | lengths (doc count varints)
//! footer     xxh3-64 of every byte before it, u64 | magic "CSEG"
//! ```
//!
//! Integers are little-endian; "varint" is LEB128 and "bytes" a varint length then the bytes.
//!
//! - **Term dictionary.** Terms sort by their term key (field number big-endian, then the term's
//!   bytes) and are packed into blocks of about [`TERM_BLOCK_BYTES`]: an entry count, then per
//!   term the bytes it shares with the previous term of the block (varint), the rest (bytes), its
//!   document frequency, and the lengths of its posting list and impact table (varints). The term
//!   index holds per block its first key (bytes) and the offsets of the block, of its first posting
//!   list and of its first impact table (varints); a term's lists follow its predecessors' in the
//!   block.
//! - **Postings.** Each term's list as `concorde-index` encodes it, with frequencies or without,
//!   as its field says. A list longer than one block of 128 postings has its `concorde-rank`
//!   impact table; a shorter one has none and builds it from the norms when read.
//! - **Documents.** Docids follow key order. Keys are packed [`KEY_BLOCK`] to a block, each as the
//!   bytes it shares with the previous key of the block (varint) and the rest (bytes); the key
//!   index holds per block its first key (bytes) and offset (varint). So docid → key is one block
//!   read and key → docid a binary search over the index, then one block.
//! - **Lengths.** Per field, each document's analyzed length; norms are the one-byte
//!   `FieldNorm` of each, for ranking. Lengths stay exact so merges keep exact statistics.

use crate::bytes::{Cursor, put_bytes, put_len, put_varint};
use crate::error::{BuildError, CorruptSegment};
use crate::field::{Analyzer, FieldId, FieldSpec, Frequencies, LengthNorms, Schema};
use crate::front::put_front_coded;
use crate::source::{Source, Span, read_span};
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use concorde_index::{LOGICAL_BLOCK_SIZE, Posting, encode_freq_varint, encode_varint};
use concorde_rank::{FieldNorm, ImpactsBuf};
use xxhash_rust::xxh3::{Xxh3Default, xxh3_64};

/// The bytes that start and end every image.
const MAGIC: [u8; 4] = *b"CSEG";
/// The format this version writes and reads.
pub(crate) const FORMAT: u16 = 1;
/// Bytes of the header before the field table.
const HEADER_BYTES: usize = 64;
/// Bytes of one field's entry in the field table.
const FIELD_BYTES: usize = 35;
/// Bytes of the footer: checksum and magic.
const FOOTER_BYTES: usize = 12;
/// The size a term block is closed at.
pub(crate) const TERM_BLOCK_BYTES: usize = 4096;
/// Bytes the checksum reads at a time (64 KiB).
const CHECKSUM_CHUNK: usize = 0x1_0000;
/// Document keys per key block.
pub(crate) const KEY_BLOCK: usize = 256;
/// Bytes of the field number that starts every term key.
const TERM_FIELD_BYTES: usize = 2;

/// The key a term sorts by in the dictionary: its field's number, big-endian, then its bytes, so
/// a field's terms are contiguous and in byte order.
pub(crate) fn term_key(field: FieldId, term: &[u8]) -> Vec<u8> {
    let mut key = Vec::with_capacity(term.len().saturating_add(TERM_FIELD_BYTES));
    key.extend_from_slice(&field.get().to_be_bytes());
    key.extend_from_slice(term);
    key
}

/// The field and term of a term key, or `None` for a key shorter than a field number.
pub(crate) fn split_term_key(key: &[u8]) -> Option<(FieldId, &[u8])> {
    let (field, term) = key.split_first_chunk::<TERM_FIELD_BYTES>()?;
    Some((FieldId::new(u16::from_be_bytes(*field)), term))
}

/// Everything a segment holds, before layout: documents in key order with their lengths, and
/// each term's postings.
///
/// The writer builds one from documents and the merger from segments; both lay it out with
/// [`Self::encode`], so a merge writes exactly the bytes the writer would for the documents that
/// survive it.
#[derive(Clone, Debug)]
pub(crate) struct Draft {
    schema: Schema,
    /// Document keys, strictly increasing; a document's docid is its position.
    keys: Vec<Vec<u8>>,
    /// `lengths[field][docid]`, by the field's position in the schema.
    lengths: Vec<Vec<u32>>,
    /// Each term key's postings, in any order until [`Self::encode`] sorts them.
    terms: BTreeMap<Vec<u8>, Vec<Posting>>,
}

impl Draft {
    /// A draft of no documents over `schema`.
    pub(crate) fn new(schema: Schema) -> Self {
        let lengths = schema.fields().iter().map(|_| Vec::new()).collect();
        Self {
            schema,
            keys: Vec::new(),
            lengths,
            terms: BTreeMap::new(),
        }
    }

    /// Adds the document `key`, whose length in each field `length` gives, and returns its
    /// docid. Keys must arrive strictly increasing.
    pub(crate) fn add_document(
        &mut self,
        key: Vec<u8>,
        length: impl Fn(FieldId) -> u32,
    ) -> Result<u32, BuildError> {
        if self.keys.last().is_some_and(|last| *last >= key) {
            return Err(BuildError::DuplicateKey(key));
        }
        let docid = u32::try_from(self.keys.len()).map_err(|_| BuildError::TooManyDocuments)?;
        for (column, spec) in self.lengths.iter_mut().zip(self.schema.fields()) {
            column.push(length(spec.id()));
        }
        self.keys.push(key);
        Ok(docid)
    }

    /// Records that the term `term_key` occurs `tf` times in `docid`.
    pub(crate) fn add_posting(&mut self, term_key: &[u8], docid: u32, tf: u8) {
        let posting = Posting::new(docid, tf);
        if let Some(postings) = self.terms.get_mut(term_key) {
            postings.push(posting);
        } else {
            let _absent = self.terms.insert(term_key.to_vec(), alloc::vec![posting]);
        }
    }

    /// The image of this draft.
    ///
    /// # Errors
    ///
    /// [`BuildError::UnknownField`] when a term belongs to no field of the schema, and
    /// [`BuildError::Postings`] when a list cannot be encoded.
    pub(crate) fn encode(mut self) -> Result<Vec<u8>, BuildError> {
        let doc_count = u32::try_from(self.keys.len()).map_err(|_| BuildError::TooManyDocuments)?;
        let norms = self.norms();
        let mut stats = alloc::vec![0u32; self.schema.fields().len()];
        let mut dictionary = Dictionary::default();
        for (key, postings) in &mut self.terms {
            postings.sort_unstable_by_key(|posting| posting.docid());
            let (field, _term) =
                split_term_key(key).ok_or(BuildError::UnknownField(FieldId::new(0)))?;
            let position = self
                .schema
                .position(field)
                .ok_or(BuildError::UnknownField(field))?;
            let spec = self
                .schema
                .fields()
                .get(position)
                .ok_or(BuildError::UnknownField(field))?;
            if let Some(count) = stats.get_mut(position) {
                *count = count.saturating_add(1);
            }
            let column = norms.get(position).map_or(&[][..], Vec::as_slice);
            dictionary.push(key, postings, *spec, column)?;
        }
        let (term_index, term_blocks, term_block_count) = dictionary.finish();
        let (key_index, keys) = self.key_sections();
        let lengths: Vec<Vec<u8>> = self
            .lengths
            .iter()
            .map(|column| {
                let mut out = Vec::new();
                for &len in column {
                    put_varint(&mut out, u64::from(len));
                }
                out
            })
            .collect();

        let mut image = Vec::new();
        image.extend_from_slice(&MAGIC);
        image.extend_from_slice(&FORMAT.to_le_bytes());
        let field_count = u16::try_from(self.schema.fields().len()).unwrap_or(u16::MAX);
        image.extend_from_slice(&field_count.to_le_bytes());
        image.extend_from_slice(&doc_count.to_le_bytes());
        image.extend_from_slice(&term_block_count.to_le_bytes());
        let sections = [
            &term_index,
            &term_blocks,
            &dictionary.postings,
            &dictionary.impacts,
            &key_index,
            &keys,
        ];
        for bytes in sections {
            image.extend_from_slice(&len_u64(bytes.len()).to_le_bytes());
        }
        for (position, spec) in self.schema.fields().iter().enumerate() {
            let column = self.lengths.get(position).map_or(&[][..], Vec::as_slice);
            let with_field = column.iter().filter(|&&len| len > 0).count();
            let total = column
                .iter()
                .fold(0u64, |sum, &len| sum.saturating_add(u64::from(len)));
            image.extend_from_slice(&spec.id().get().to_le_bytes());
            image.push(spec.options());
            image.extend_from_slice(&spec.analyzer().to_bytes());
            image.extend_from_slice(&u32::try_from(with_field).unwrap_or(u32::MAX).to_le_bytes());
            image.extend_from_slice(&total.to_le_bytes());
            image.extend_from_slice(&stats.get(position).copied().unwrap_or(0).to_le_bytes());
            let lengths_len = lengths.get(position).map_or(0, Vec::len);
            image.extend_from_slice(&len_u64(lengths_len).to_le_bytes());
        }
        for bytes in sections {
            image.extend_from_slice(bytes);
        }
        for (position, spec) in self.schema.fields().iter().enumerate() {
            if spec.norms() == LengthNorms::Kept {
                image.extend_from_slice(norms.get(position).map_or(&[][..], Vec::as_slice));
            }
            image.extend_from_slice(lengths.get(position).map_or(&[][..], Vec::as_slice));
        }
        let checksum = xxh3_64(&image);
        image.extend_from_slice(&checksum.to_le_bytes());
        image.extend_from_slice(&MAGIC);
        Ok(image)
    }

    /// Each field's norm bytes, by docid.
    fn norms(&self) -> Vec<Vec<u8>> {
        self.lengths
            .iter()
            .map(|column| {
                column
                    .iter()
                    .map(|&len| FieldNorm::from_len(len).to_byte())
                    .collect()
            })
            .collect()
    }

    /// The key index and the key blocks.
    fn key_sections(&self) -> (Vec<u8>, Vec<u8>) {
        let mut index = Vec::new();
        let mut blocks = Vec::new();
        for block in self.keys.chunks(KEY_BLOCK) {
            put_bytes(&mut index, block.first().map_or(&[][..], Vec::as_slice));
            put_len(&mut index, blocks.len());
            let mut previous: &[u8] = &[];
            for key in block {
                put_front_coded(&mut blocks, previous, key);
                previous = key;
            }
        }
        (index, blocks)
    }
}

/// A length as the header's `u64`.
fn len_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

/// The term dictionary and the lists it points to, as they are written.
#[derive(Debug, Default)]
struct Dictionary {
    index: Vec<u8>,
    blocks: Vec<u8>,
    postings: Vec<u8>,
    impacts: Vec<u8>,
    block_count: u32,
    /// The open block: its entries, its entry count and the previous key in it.
    open: Vec<u8>,
    open_entries: u32,
    previous: Vec<u8>,
}

impl Dictionary {
    /// Writes one term's postings and impacts and its dictionary entry.
    fn push(
        &mut self,
        key: &[u8],
        postings: &[Posting],
        spec: FieldSpec,
        norms: &[u8],
    ) -> Result<(), BuildError> {
        if self.open_entries == 0 {
            put_bytes(&mut self.index, key);
            put_len(&mut self.index, self.blocks.len());
            put_len(&mut self.index, self.postings.len());
            put_len(&mut self.index, self.impacts.len());
            self.previous.clear();
        }
        let docids: Vec<u32> = postings.iter().map(|posting| posting.docid()).collect();
        let list = match spec.frequencies() {
            Frequencies::Kept => {
                let tfs: Vec<u32> = postings.iter().map(|p| u32::from(p.tf())).collect();
                encode_freq_varint(&docids, &tfs)?
            }
            Frequencies::Omitted => encode_varint(&docids)?,
        };
        let impacts = impacts_of(postings, spec, norms);
        put_front_coded(&mut self.open, &self.previous, key);
        put_len(&mut self.open, postings.len());
        put_len(&mut self.open, list.len());
        put_len(&mut self.open, impacts.len());
        self.postings.extend_from_slice(&list);
        self.impacts.extend_from_slice(&impacts);
        self.previous.clear();
        self.previous.extend_from_slice(key);
        self.open_entries = self.open_entries.saturating_add(1);
        if self.open.len() >= TERM_BLOCK_BYTES {
            self.close();
        }
        Ok(())
    }

    /// Closes the open block, if it has entries.
    fn close(&mut self) {
        if self.open_entries == 0 {
            return;
        }
        put_varint(&mut self.blocks, u64::from(self.open_entries));
        self.blocks.append(&mut self.open);
        self.open_entries = 0;
        self.block_count = self.block_count.saturating_add(1);
    }

    /// The term index, the term blocks and the number of blocks.
    fn finish(&mut self) -> (Vec<u8>, Vec<u8>, u32) {
        self.close();
        (
            core::mem::take(&mut self.index),
            core::mem::take(&mut self.blocks),
            self.block_count,
        )
    }
}

/// The stored impact table of a list: none for a list of one block, which builds it when read.
fn impacts_of(postings: &[Posting], spec: FieldSpec, norms: &[u8]) -> Vec<u8> {
    if postings.len() <= usize::try_from(LOGICAL_BLOCK_SIZE).unwrap_or(usize::MAX) {
        return Vec::new();
    }
    build_impacts(postings.iter().copied(), spec, norms)
}

/// The impact table of postings, in list order, with norms from `norms` (`norms[docid]`).
pub(crate) fn build_impacts(
    postings: impl IntoIterator<Item = Posting>,
    spec: FieldSpec,
    norms: &[u8],
) -> Vec<u8> {
    let norms = concorde_rank::Norms::new(norms);
    let mut table = ImpactsBuf::new();
    for (position, posting) in (0u32..).zip(postings) {
        let tf = match spec.frequencies() {
            Frequencies::Kept => posting.tf(),
            Frequencies::Omitted => 1,
        };
        let norm = match spec.norms() {
            LengthNorms::Kept => norms.get(posting.docid()),
            LengthNorms::Omitted => FieldNorm::SHORTEST,
        };
        table.record(position, tf, norm);
    }
    table.as_bytes().to_vec()
}

/// A field as the image describes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FieldEntry {
    spec: FieldSpec,
    with_field: u32,
    total_len: u64,
    terms: u32,
    norms: Span,
    lengths: Span,
}

impl FieldEntry {
    pub(crate) const fn spec(&self) -> FieldSpec {
        self.spec
    }

    pub(crate) const fn with_field(&self) -> u32 {
        self.with_field
    }

    pub(crate) const fn total_len(&self) -> u64 {
        self.total_len
    }

    pub(crate) const fn terms(&self) -> u32 {
        self.terms
    }

    /// Norm bytes by docid; empty when the field keeps none.
    pub(crate) const fn norms(&self) -> Span {
        self.norms
    }

    /// Lengths by docid, as varints.
    pub(crate) const fn lengths(&self) -> Span {
        self.lengths
    }
}

/// Where an image's sections are, checked to add up but not yet read.
#[derive(Clone, Debug)]
pub(crate) struct Layout {
    doc_count: u32,
    term_block_count: u32,
    fields: Vec<FieldEntry>,
    term_index: Span,
    term_blocks: Span,
    postings: Span,
    impacts: Span,
    key_index: Span,
    keys: Span,
    /// Every byte the checksum covers.
    covered: Span,
    checksum: u64,
}

impl Layout {
    /// Reads the header, field table and footer of the image in `source`.
    pub(crate) fn parse<S: Source + ?Sized>(source: &S) -> Result<Self, CorruptSegment> {
        let body_len = source
            .size()
            .checked_sub(FOOTER_BYTES)
            .ok_or(CorruptSegment::BadMagic)?;
        let covered = Span::new(0, body_len);
        let footer = read_span(source, Span::new(body_len, FOOTER_BYTES))?;
        let mut tail = Cursor::new(&footer);
        let checksum = tail.u64()?;
        if tail.take(MAGIC.len())? != MAGIC {
            return Err(CorruptSegment::BadMagic);
        }
        let head = read_span(source, covered.sub(0, HEADER_BYTES)?)?;
        let mut header = Cursor::new(&head);
        if header.take(MAGIC.len())? != MAGIC {
            return Err(CorruptSegment::BadMagic);
        }
        let format = header.u16()?;
        if format != FORMAT {
            return Err(CorruptSegment::UnsupportedFormat { format });
        }
        let field_count = usize::from(header.u16()?);
        let doc_count = header.u32()?;
        let term_block_count = header.u32()?;
        let mut lens = [0usize; 6];
        for len in &mut lens {
            *len = usize::try_from(header.u64()?).map_err(|_| CorruptSegment::Length)?;
        }
        let table = covered.sub(HEADER_BYTES, field_count.saturating_mul(FIELD_BYTES))?;
        let table = read_span(source, table)?;
        let mut table = Cursor::new(&table);
        let raw_fields = (0..field_count)
            .map(|_| RawField::read(&mut table))
            .collect::<Result<Vec<_>, _>>()?;
        let mut at = HEADER_BYTES.saturating_add(field_count.saturating_mul(FIELD_BYTES));
        let mut next = |len: usize| -> Result<Span, CorruptSegment> {
            let span = covered.sub(at, len)?;
            at = at.checked_add(len).ok_or(CorruptSegment::Length)?;
            Ok(span)
        };
        let [ti, tb, po, im, ki, ke] = lens;
        let (term_index, term_blocks, postings, impacts, key_index, keys) = (
            next(ti)?,
            next(tb)?,
            next(po)?,
            next(im)?,
            next(ki)?,
            next(ke)?,
        );
        let docs = usize::try_from(doc_count).map_err(|_| CorruptSegment::Length)?;
        let mut fields = Vec::with_capacity(field_count);
        for raw in raw_fields {
            let norms = match raw.spec.norms() {
                LengthNorms::Kept => next(docs)?,
                LengthNorms::Omitted => Span::default(),
            };
            let lengths = next(raw.lengths_len)?;
            fields.push(FieldEntry {
                spec: raw.spec,
                with_field: raw.with_field,
                total_len: raw.total_len,
                terms: raw.terms,
                norms,
                lengths,
            });
        }
        if at != covered.len() {
            return Err(CorruptSegment::Length);
        }
        if fields
            .windows(2)
            .any(|pair| pair.first().map(|f| f.spec.id()) >= pair.last().map(|f| f.spec.id()))
        {
            return Err(CorruptSegment::Order);
        }
        Ok(Self {
            doc_count,
            term_block_count,
            fields,
            term_index,
            term_blocks,
            postings,
            impacts,
            key_index,
            keys,
            covered,
            checksum,
        })
    }

    pub(crate) const fn doc_count(&self) -> u32 {
        self.doc_count
    }

    pub(crate) const fn term_block_count(&self) -> u32 {
        self.term_block_count
    }

    /// The schema of the image's fields.
    pub(crate) fn schema(&self) -> Schema {
        // `parse` checked the fields strictly increase, so they are a schema as they stand.
        Schema::from_sorted(self.fields.iter().map(FieldEntry::spec).collect())
    }

    /// The entry of `field`, when the image has it.
    pub(crate) fn field(&self, field: FieldId) -> Option<&FieldEntry> {
        let at = self
            .fields
            .binary_search_by_key(&field, |entry| entry.spec.id())
            .ok()?;
        self.fields.get(at)
    }

    pub(crate) const fn term_index(&self) -> Span {
        self.term_index
    }

    pub(crate) const fn term_blocks(&self) -> Span {
        self.term_blocks
    }

    pub(crate) const fn postings(&self) -> Span {
        self.postings
    }

    pub(crate) const fn impacts(&self) -> Span {
        self.impacts
    }

    pub(crate) const fn key_index(&self) -> Span {
        self.key_index
    }

    pub(crate) const fn keys(&self) -> Span {
        self.keys
    }

    /// Whether the footer's checksum matches the bytes before it, read from `source` a chunk at
    /// a time.
    pub(crate) fn checksum_matches<S: Source + ?Sized>(&self, source: &S) -> bool {
        let mut hasher = Xxh3Default::new();
        let mut at = 0;
        while at < self.covered.len() {
            let len = CHECKSUM_CHUNK.min(self.covered.len().saturating_sub(at));
            match self
                .covered
                .sub(at, len)
                .and_then(|span| read_span(source, span))
            {
                Ok(chunk) => hasher.update(&chunk),
                Err(_) => return false,
            }
            at = at.saturating_add(len);
        }
        hasher.digest() == self.checksum
    }
}

/// A field-table entry before its sections are located.
struct RawField {
    spec: FieldSpec,
    with_field: u32,
    total_len: u64,
    terms: u32,
    lengths_len: usize,
}

impl RawField {
    fn read(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        let id = FieldId::new(cursor.u16()?);
        let options = cursor.u8()?;
        let analyzer = Analyzer::new(cursor.u32()?, cursor.u32()?);
        let spec = FieldSpec::from_options(id, analyzer, options)
            .ok_or(CorruptSegment::UnsupportedOptions { field: id, options })?;
        Ok(Self {
            spec,
            with_field: cursor.u32()?,
            total_len: cursor.u64()?,
            terms: cursor.u32()?,
            lengths_len: usize::try_from(cursor.u64()?).map_err(|_| CorruptSegment::Length)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::Analyzer;

    fn draft(terms: usize, postings: u32) -> Vec<u8> {
        let field = FieldId::new(1);
        let schema = Schema::new([FieldSpec::new(field, Analyzer::new(0, 0))]).unwrap();
        let mut draft = Draft::new(schema);
        for docid in 0..postings {
            let key = alloc::format!("doc{docid:04}").into_bytes();
            assert_eq!(draft.add_document(key, |_| 3), Ok(docid));
        }
        for term in 0..terms {
            // Scattered spellings: neighbours share a prefix of a few bytes only.
            let spelling = u64::try_from(term)
                .unwrap()
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let key = term_key(field, alloc::format!("{spelling:032x}").as_bytes());
            for docid in 0..postings {
                draft.add_posting(&key, docid, 1);
            }
        }
        draft.encode().unwrap()
    }

    #[test]
    fn term_blocks_close_near_their_size() {
        // 400 terms of about 40 bytes each fill several blocks of 4 KiB, not one per term.
        let image = draft(400, 1);
        let layout = Layout::parse(&image).unwrap();
        let blocks = layout.term_block_count();
        assert!(blocks > 1 && blocks < 10, "{blocks} blocks");
        // Front coding: each 32-digit term repeats most of the previous one.
        assert!(
            layout.term_blocks().len() < 400 * 20,
            "{}",
            layout.term_blocks().len()
        );
    }

    #[test]
    fn only_lists_longer_than_a_block_store_impacts() {
        let short = draft(1, 128);
        assert_eq!(Layout::parse(&short).unwrap().impacts().len(), 0);
        let long = draft(1, 129);
        assert_ne!(Layout::parse(&long).unwrap().impacts().len(), 0);
    }

    #[test]
    fn keys_must_arrive_increasing() {
        let schema = Schema::new([]).unwrap();
        let mut draft = Draft::new(schema);
        assert_eq!(draft.add_document(b"b".to_vec(), |_| 0), Ok(0));
        assert_eq!(
            draft.add_document(b"a".to_vec(), |_| 0),
            Err(BuildError::DuplicateKey(b"a".to_vec()))
        );
    }
}
