//! The segment image: one definition of its bytes, written by the stages of [`crate::write::build`] and
//! read by [`Layout::parse`].
//!
//! ```text
//! sections   keys | postings | impacts | term blocks | term index | key index
//!            | per field: norms (doc count bytes, when kept) | lengths (doc count varints)
//! header     magic "CSEG" | format u16 | doc count u32 | term blocks u32
//!            | keys, postings, impacts, term blocks, term index, key index: length u64 each
//! fields     per field: id u16 | options u8 | analyzer id u32 | analyzer version u32
//!            | documents with the field u32 | total length u64 | terms u32 | lengths bytes u64
//! footer     field count u16 | checksum u64 | magic "CSEG"
//! ```
//!
//! Integers are little-endian; "varint" is LEB128 and "bytes" a varint length then the bytes.
//!
//! Sections come in the order a writer produces them, the header after them: a merge streams
//! the two large sections, the keys and then the postings, straight to their place in the image,
//! and only the smaller ones pass through scratch ([`Spool`](crate::Spool)). The checksum chains
//! `xxh3-64` over the image in [`CHECKSUM_CHUNK`] chunks, each chunk's digest seeding the next
//! ([`chain`]), so a writer that stops between chunks keeps one `u64` of it.
//!
//! - **Term dictionary.** Terms sort by their term key (field number big-endian, then the term's
//!   bytes) and are packed into blocks of about [`TERM_BLOCK_BYTES`], front-coded in restart
//!   groups behind a table of group starts ([`crate::blocks`]); each entry holds its document
//!   frequency and the lengths of its posting list and impact table. The term index holds per
//!   block its first key (bytes) and the offsets of the block, of its first posting list and of
//!   its first impact table (varints); a term's lists follow its predecessors' in the block.
//! - **Postings.** Each term's list as `concorde-index` encodes it, with frequencies or without,
//!   as its field says. A list longer than one block of 128 postings has its `concorde-rank`
//!   impact table; a shorter one has none and builds it from the norms when read. A field that
//!   keeps positions stores the list's length (varint) before it and the list's positions
//!   ([`crate::postings`]) after it, all three as the term's posting list in the dictionary; a
//!   query that wants no positions reads the length and the list only.
//! - **Documents.** Docids follow key order. Keys are packed [`KEY_BLOCK`] to a block, front-coded
//!   in restart groups behind a table of group starts ([`crate::blocks`]); the key index holds per
//!   block its first key (bytes) and offset (varint). So docid → key is one block read and one
//!   group decoded, and key → docid a binary search over the index, then over the block's groups,
//!   then one group.
//! - **Lengths.** Per field, each document's analyzed length; norms are the one-byte
//!   `FieldNorm` of each, for ranking. Lengths stay exact so merges keep exact statistics.

use crate::bytes::Cursor;
use crate::bytes::put_len;
use crate::error::CorruptSegment;
use crate::field::{Analyzer, FieldId, FieldSpec, Frequencies, LengthNorms, Schema};
use crate::postings::PositionsWriter;
use crate::source::{Source, Span, read_span};
use alloc::vec::Vec;
use concorde_index::{LOGICAL_BLOCK_SIZE, Posting};
use concorde_rank::{FieldNorm, ImpactsBuf};
use xxhash_rust::xxh3::xxh3_64_with_seed;

/// The bytes that start the header and end every image.
const MAGIC: [u8; 4] = *b"CSEG";
/// The format this version writes and reads.
pub(crate) const FORMAT: u16 = 1;
/// Bytes of the header before the field table.
const HEADER_BYTES: usize = 62;
/// Bytes of one field's entry in the field table.
const FIELD_BYTES: usize = 35;
/// Bytes of the footer: field count, checksum and magic.
const FOOTER_BYTES: usize = 14;
/// Bytes of the footer the checksum does not cover: itself and the magic.
const SEAL_BYTES: usize = 12;
/// The size a term block is closed at. A term lookup reads its whole block from the source, so
/// blocks are small; the term index, held in memory, has one entry per block.
pub(crate) const TERM_BLOCK_BYTES: usize = 1024;
/// Bytes of one link of the checksum's chain (64 KiB).
pub(crate) const CHECKSUM_CHUNK: usize = 0x1_0000;
/// Document keys per key block.
pub(crate) const KEY_BLOCK: usize = 256;
/// Bytes of the field number that starts every term key.
const TERM_FIELD_BYTES: usize = 2;

/// The checksum after `chunk`, the next [`CHECKSUM_CHUNK`] bytes (fewer for the last), when it
/// was `digest` before them. The chain starts from 0.
pub(crate) fn chain(digest: u64, chunk: &[u8]) -> u64 {
    xxh3_64_with_seed(chunk, digest)
}

/// The sections' lengths, in image order: keys, postings, impacts, term blocks, term index and
/// key index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sections([u64; 6]);

impl Sections {
    pub(crate) const fn new(lens: [u64; 6]) -> Self {
        Self(lens)
    }
}

/// What the field table says of one field besides its spec: the statistics of its documents and
/// terms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FieldTotals {
    with_field: u32,
    total_len: u64,
    terms: u32,
}

impl FieldTotals {
    /// Totals as stored.
    pub(crate) const fn new(with_field: u32, total_len: u64, terms: u32) -> Self {
        Self {
            with_field,
            total_len,
            terms,
        }
    }

    /// Counts a document whose field has `len` units.
    pub(crate) fn add_document(&mut self, len: u32) {
        if len > 0 {
            self.with_field = self.with_field.saturating_add(1);
        }
        self.total_len = self.total_len.saturating_add(u64::from(len));
    }

    /// Counts a term of the field.
    pub(crate) const fn add_term(&mut self) {
        self.terms = self.terms.saturating_add(1);
    }

    /// Documents with at least one unit in the field.
    pub(crate) const fn with_field(self) -> u32 {
        self.with_field
    }

    /// Units of the field over every document.
    pub(crate) const fn total_len(self) -> u64 {
        self.total_len
    }

    /// Distinct terms of the field.
    pub(crate) const fn terms(self) -> u32 {
        self.terms
    }
}

/// What the header says besides the format: the counts and the sections' lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    doc_count: u32,
    term_block_count: u32,
    sections: Sections,
}

impl Header {
    pub(crate) const fn new(doc_count: u32, term_block_count: u32, sections: Sections) -> Self {
        Self {
            doc_count,
            term_block_count,
            sections,
        }
    }
}

/// Everything after the sections but the checksum and magic: the header, the field table and the
/// field count. `totals` and `lengths` (each field's lengths section in bytes) are by schema
/// position.
pub(crate) fn trailer(
    schema: &Schema,
    header: Header,
    totals: &[FieldTotals],
    lengths: &[u64],
) -> Vec<u8> {
    let fields = schema.fields();
    let mut out = Vec::with_capacity(
        HEADER_BYTES
            .saturating_add(FIELD_BYTES.saturating_mul(fields.len()))
            .saturating_add(2),
    );
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT.to_le_bytes());
    out.extend_from_slice(&header.doc_count.to_le_bytes());
    out.extend_from_slice(&header.term_block_count.to_le_bytes());
    for len in header.sections.0 {
        out.extend_from_slice(&len.to_le_bytes());
    }
    for (position, spec) in fields.iter().enumerate() {
        let field = totals.get(position).copied().unwrap_or_default();
        out.extend_from_slice(&spec.id().get().to_le_bytes());
        out.push(spec.options());
        out.extend_from_slice(&spec.analyzer().to_bytes());
        out.extend_from_slice(&field.with_field().to_le_bytes());
        out.extend_from_slice(&field.total_len().to_le_bytes());
        out.extend_from_slice(&field.terms().to_le_bytes());
        out.extend_from_slice(&lengths.get(position).copied().unwrap_or(0).to_le_bytes());
    }
    let field_count = u16::try_from(fields.len()).unwrap_or(u16::MAX);
    out.extend_from_slice(&field_count.to_le_bytes());
    out
}

/// The image's last bytes: the checksum of everything before them, and the magic.
pub(crate) const fn seal(checksum: u64) -> [u8; SEAL_BYTES] {
    let mut out = [0; SEAL_BYTES];
    let (digest, magic) = out.split_at_mut(8);
    digest.copy_from_slice(&checksum.to_le_bytes());
    magic.copy_from_slice(&MAGIC);
    out
}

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

/// The most bytes the length before a positional term's list takes: a `u64` varint.
pub(crate) const LIST_LEN_BYTES: usize = 10;

/// A positional field's term as the postings section holds it: the posting list's length, the
/// list, then its positions.
pub(crate) fn put_positional(out: &mut Vec<u8>, list: &[u8], positions: &PositionsWriter) {
    put_len(out, list.len());
    out.extend_from_slice(list);
    positions.write(out);
}

/// The posting list and the positions of a positional term stored as `span`, whose first bytes
/// (at most [`LIST_LEN_BYTES`] of them) are `head`.
///
/// # Errors
///
/// [`CorruptSegment`] when the length is damaged or the list runs past the span.
pub(crate) fn split_positional(span: Span, head: &[u8]) -> Result<(Span, Span), CorruptSegment> {
    let mut cursor = Cursor::new(head);
    let list_len = cursor.len()?;
    let list_at = cursor.offset();
    let list = span.sub(list_at, list_len)?;
    let positions_at = list_at.saturating_add(list_len);
    let positions = span.sub(positions_at, span.len().saturating_sub(positions_at))?;
    Ok((list, positions))
}

/// The stored impact table of a list: none for a list of one block, which builds it when read.
pub(crate) fn stored_impacts(postings: &[Posting], spec: FieldSpec, norms: &[u8]) -> Vec<u8> {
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
    totals: FieldTotals,
    norms: Span,
    lengths: Span,
}

impl FieldEntry {
    pub(crate) const fn spec(&self) -> FieldSpec {
        self.spec
    }

    pub(crate) const fn totals(&self) -> FieldTotals {
        self.totals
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
    /// Reads the footer, header and field table of the image in `source`.
    pub(crate) fn parse<S: Source + ?Sized>(source: &S) -> Result<Self, CorruptSegment> {
        let footer_at = source
            .size()
            .checked_sub(FOOTER_BYTES)
            .ok_or(CorruptSegment::BadMagic)?;
        let footer = read_span(source, Span::new(footer_at, FOOTER_BYTES))?;
        let mut tail = Cursor::new(&footer);
        let field_count = usize::from(tail.u16()?);
        let checksum = tail.u64()?;
        if tail.take(MAGIC.len())? != MAGIC {
            return Err(CorruptSegment::BadMagic);
        }
        let covered = Span::new(0, footer_at.saturating_add(FOOTER_BYTES - SEAL_BYTES));
        let trailer_len = field_count
            .checked_mul(FIELD_BYTES)
            .and_then(|table| table.checked_add(HEADER_BYTES))
            .ok_or(CorruptSegment::Length)?;
        let header_at = footer_at
            .checked_sub(trailer_len)
            .ok_or(CorruptSegment::Length)?;
        let trailer = read_span(source, Span::new(header_at, trailer_len))?;
        let mut header = Cursor::new(&trailer);
        if header.take(MAGIC.len())? != MAGIC {
            return Err(CorruptSegment::BadMagic);
        }
        let format = header.u16()?;
        if format != FORMAT {
            return Err(CorruptSegment::UnsupportedFormat { format });
        }
        let doc_count = header.u32()?;
        let term_block_count = header.u32()?;
        let mut lens = [0usize; 6];
        for len in &mut lens {
            *len = usize::try_from(header.u64()?).map_err(|_| CorruptSegment::Length)?;
        }
        let raw_fields = (0..field_count)
            .map(|_| RawField::read(&mut header))
            .collect::<Result<Vec<_>, _>>()?;
        let sections = Span::new(0, header_at);
        let mut at = 0usize;
        let mut next = |len: usize| -> Result<Span, CorruptSegment> {
            let span = sections.sub(at, len)?;
            at = at.checked_add(len).ok_or(CorruptSegment::Length)?;
            Ok(span)
        };
        let [ke, po, im, tb, ti, ki] = lens;
        let (keys, postings, impacts, term_blocks, term_index, key_index) = (
            next(ke)?,
            next(po)?,
            next(im)?,
            next(tb)?,
            next(ti)?,
            next(ki)?,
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
                totals: raw.totals,
                norms,
                lengths,
            });
        }
        if at != sections.len() {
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

    /// The checksum the footer holds: it names the image's bytes.
    pub(crate) const fn checksum(&self) -> u64 {
        self.checksum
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
        let mut digest = 0;
        let mut at = 0;
        while at < self.covered.len() {
            let len = CHECKSUM_CHUNK.min(self.covered.len().saturating_sub(at));
            match self
                .covered
                .sub(at, len)
                .and_then(|span| read_span(source, span))
            {
                Ok(chunk) => digest = chain(digest, &chunk),
                Err(_) => return false,
            }
            at = at.saturating_add(len);
        }
        digest == self.checksum
    }
}

/// A field-table entry before its sections are located.
struct RawField {
    spec: FieldSpec,
    totals: FieldTotals,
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
            totals: FieldTotals {
                with_field: cursor.u32()?,
                total_len: cursor.u64()?,
                terms: cursor.u32()?,
            },
            lengths_len: usize::try_from(cursor.u64()?).map_err(|_| CorruptSegment::Length)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Document, SegmentWriter};

    /// `docs` documents each holding every one of `terms` scattered terms.
    fn image(terms: usize, docs: u32) -> Vec<u8> {
        let field = FieldId::new(1);
        let schema = Schema::new([FieldSpec::new(field, Analyzer::new(0, 0))]).unwrap();
        let mut writer = SegmentWriter::new(schema);
        // Scattered spellings: neighbours share a prefix of a few bytes only.
        let spellings: Vec<alloc::string::String> = (0..terms)
            .map(|term| {
                let spelling = u64::try_from(term)
                    .unwrap()
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15);
                alloc::format!("{spelling:032x}")
            })
            .collect();
        for docid in 0..docs {
            let mut document = Document::new(alloc::format!("doc{docid:04}"));
            document.add(field, &spellings);
            writer.add(document).unwrap();
        }
        writer.finish().unwrap()
    }

    #[test]
    fn term_blocks_close_near_their_size() {
        // 400 terms of about 40 bytes each fill several blocks, about one per block size of
        // entries, not one per term.
        let image = image(400, 1);
        let layout = Layout::parse(&image).unwrap();
        let blocks = usize::try_from(layout.term_block_count()).unwrap();
        let full = layout.term_blocks().len().div_ceil(TERM_BLOCK_BYTES);
        assert!(
            blocks > 1 && blocks <= full + 1,
            "{blocks} blocks, {full} full"
        );
        // Front coding: each 32-digit term repeats most of the previous one, except that every
        // 16th is written whole after its group start.
        assert!(
            layout.term_blocks().len() < 400 * 24,
            "{}",
            layout.term_blocks().len()
        );
    }

    #[test]
    fn only_lists_longer_than_a_block_store_impacts() {
        let short = image(1, 128);
        assert_eq!(Layout::parse(&short).unwrap().impacts().len(), 0);
        let long = image(1, 129);
        assert_ne!(Layout::parse(&long).unwrap().impacts().len(), 0);
    }

    #[test]
    fn the_checksum_chains_over_chunks() {
        let bytes: Vec<u8> = (0..CHECKSUM_CHUNK * 2 + 5)
            .map(|n| u8::try_from(n % 251).unwrap())
            .collect();
        let (first, rest) = bytes.split_at(CHECKSUM_CHUNK);
        let (second, last) = rest.split_at(CHECKSUM_CHUNK);
        let chained = chain(chain(chain(0, first), second), last);
        assert_ne!(chained, xxhash_rust::xxh3::xxh3_64(&bytes));
        assert_ne!(chained, chain(chain(0, second), first));
    }
}
