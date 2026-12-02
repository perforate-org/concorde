//! Writing a segment image a piece at a time, in three stages that each take the one before as a
//! value: [`DocStage`] takes the documents in key order, [`TermStage`] the terms in dictionary
//! order, and [`Assembly`] copies the scratch streams after them and seals the image. The writer
//! runs the stages in one go; a [`Merge`](crate::Merge) runs them over many steps, saving a stage
//! between two with `encode` and taking it up again with `decode`.
//!
//! The keys and the postings go straight to their place in [`Stream::IMAGE`]; the smaller
//! sections go to scratch streams first ([`crate::layout`] orders the image so). Small writes
//! collect in memory and reach the spool in large ones; a stage hands everything to the spool
//! ([`DocStage::flush`] and the like) before it is saved, so a saved stage is a few numbers, the
//! open key block and the open dictionary block.

use crate::blocks::{TermBlockWriter, put_key_block};
use crate::bytes::{Cursor, put_bytes, put_len, put_varint};
use crate::error::SpoolError;
use crate::error::{BuildError, CorruptSegment};
use crate::field::{Analyzer, FieldId, FieldSpec, Frequencies, LengthNorms, Positions, Schema};
use crate::layout::{
    CHECKSUM_CHUNK, FieldTotals, Header, KEY_BLOCK, Sections, TERM_BLOCK_BYTES, chain,
    put_positional, seal, split_term_key, stored_impacts, trailer,
};
use crate::postings::PositionsWriter;
use crate::source::{Spool, Stream};
use alloc::vec::Vec;
use concorde_index::{Posting, encode_freq_varint, encode_varint};
use concorde_rank::FieldNorm;

/// The impact tables, before they follow the postings.
const IMPACTS: Stream = Stream::new(1);
/// The dictionary blocks.
const TERM_BLOCKS: Stream = Stream::new(2);
/// The term index.
const TERM_INDEX: Stream = Stream::new(3);
/// The key index.
const KEY_INDEX: Stream = Stream::new(4);
/// Where each document came from, for a merge ([`DocStage::add_origin`]).
const ORIGINS: Stream = Stream::new(5);
/// The number of the first field's lengths; field `p` of the schema writes to `p` after it.
const FIRST_LENGTHS: u32 = 6;
/// Bytes collected for one stream before they go to the spool.
const FLUSH_BYTES: usize = 0x1_0000;
/// Bytes one assembly step copies, and the work it counts.
const COPY_BYTES: usize = 0x1_0000;

/// The lengths stream of the field at `position` in the schema.
fn lengths_stream(position: usize) -> Stream {
    let position = u32::try_from(position).unwrap_or(u32::MAX);
    Stream::new(FIRST_LENGTHS.saturating_add(position))
}

/// How much work a step has done, and when to ask whether to go on.
pub(crate) struct Pace<F> {
    go_on: F,
    spent: u32,
}

impl<F: FnMut() -> bool> Pace<F> {
    /// Work between two questions: about a block of postings decoded and encoded again.
    const QUESTION_EVERY: u32 = 1024;
    /// The work of one document: its key compared and copied, its lengths and its origin.
    pub(crate) const DOCUMENT: u32 = 16;
    /// The work of one posting.
    pub(crate) const POSTING: u32 = 1;

    /// A pace that asks `go_on` once every so much work.
    pub(crate) const fn new(go_on: F) -> Self {
        Self { go_on, spent: 0 }
    }

    /// Counts `work`; whether to go on.
    pub(crate) fn spend(&mut self, work: u32) -> bool {
        self.spent = self.spent.saturating_add(work);
        if self.spent < Self::QUESTION_EVERY {
            return true;
        }
        self.spent = 0;
        (self.go_on)()
    }
}

/// The streams being written: their lengths, the bytes not yet in the spool, and the image's
/// checksum over the chunks already written.
#[derive(Clone, Debug)]
struct Streams {
    /// Bytes of each stream, by number, those still collected included.
    lens: Vec<u64>,
    /// Bytes collected for each stream, by number, not yet in the spool.
    collected: Vec<Vec<u8>>,
    /// Image bytes the checksum has taken, a multiple of [`CHECKSUM_CHUNK`].
    hashed: u64,
    digest: u64,
}

impl Streams {
    fn new(fields: usize) -> Self {
        let count = usize::try_from(FIRST_LENGTHS)
            .unwrap_or(usize::MAX)
            .saturating_add(fields);
        Self {
            lens: alloc::vec![0; count],
            collected: alloc::vec![Vec::new(); count],
            hashed: 0,
            digest: 0,
        }
    }

    fn index(stream: Stream) -> usize {
        usize::try_from(stream.get()).unwrap_or(usize::MAX)
    }

    /// Bytes written to `stream`.
    fn len(&self, stream: Stream) -> u64 {
        self.lens.get(Self::index(stream)).copied().unwrap_or(0)
    }

    /// Appends `bytes` to `stream`.
    fn put<P: Spool + ?Sized>(
        &mut self,
        spool: &mut P,
        stream: Stream,
        bytes: &[u8],
    ) -> Result<(), BuildError> {
        let at = Self::index(stream);
        if let Some(len) = self.lens.get_mut(at) {
            *len = len.saturating_add(len_u64(bytes.len()));
        }
        let full = self.collected.get_mut(at).is_some_and(|collected| {
            collected.extend_from_slice(bytes);
            collected.len() >= FLUSH_BYTES
        });
        if full {
            self.flush_stream(spool, at)?;
        }
        Ok(())
    }

    /// Hands the bytes collected for stream number `at` to the spool.
    fn flush_stream<P: Spool + ?Sized>(
        &mut self,
        spool: &mut P,
        at: usize,
    ) -> Result<(), BuildError> {
        let (Some(collected), Some(&len)) = (self.collected.get_mut(at), self.lens.get(at)) else {
            return Ok(());
        };
        if collected.is_empty() {
            return Ok(());
        }
        let offset = len.saturating_sub(len_u64(collected.len()));
        let stream = Stream::new(u32::try_from(at).unwrap_or(u32::MAX));
        spool.write(stream, offset, collected)?;
        collected.clear();
        Ok(())
    }

    /// Hands every collected byte to the spool, then takes the image's whole chunks into the
    /// checksum.
    fn flush<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<(), BuildError> {
        for at in 0..self.collected.len() {
            self.flush_stream(spool, at)?;
        }
        let chunk = len_u64(CHECKSUM_CHUNK);
        while self.hashed.saturating_add(chunk) <= self.len(Stream::IMAGE) {
            self.digest = chain(
                self.digest,
                &spool.read(Stream::IMAGE, self.hashed, CHECKSUM_CHUNK),
            );
            self.hashed = self.hashed.saturating_add(chunk);
        }
        Ok(())
    }

    /// The checksum of the whole image as written: its whole chunks and the rest.
    fn checksum<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<u64, BuildError> {
        self.flush(spool)?;
        let rest = self.len(Stream::IMAGE).saturating_sub(self.hashed);
        if rest == 0 {
            return Ok(self.digest);
        }
        let rest = usize::try_from(rest).map_err(|_| SpoolError::new())?;
        Ok(chain(
            self.digest,
            &spool.read(Stream::IMAGE, self.hashed, rest),
        ))
    }

    /// Reads `len` bytes at `offset` of `stream`, which must be flushed.
    fn read<P: Spool + ?Sized>(
        spool: &P,
        stream: Stream,
        offset: u64,
        len: usize,
    ) -> Result<alloc::borrow::Cow<'_, [u8]>, BuildError> {
        let bytes = spool.read(stream, offset, len);
        if bytes.len() == len {
            Ok(bytes)
        } else {
            Err(SpoolError::new().into())
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        put_len(out, self.lens.len());
        for &len in &self.lens {
            put_varint(out, len);
        }
        put_varint(out, self.hashed);
        out.extend_from_slice(&self.digest.to_le_bytes());
    }

    fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        let count = cursor.len()?;
        let lens = (0..count)
            .map(|_| cursor.varint())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            collected: alloc::vec![Vec::new(); lens.len()],
            lens,
            hashed: cursor.varint()?,
            digest: cursor.u64()?,
        })
    }
}

/// What every stage carries: the schema, the streams, and the documents and fields so far.
#[derive(Clone, Debug)]
struct Core {
    schema: Schema,
    streams: Streams,
    docs: u32,
    /// By schema position.
    totals: Vec<FieldTotals>,
}

impl Core {
    fn new(schema: Schema) -> Self {
        let fields = schema.fields().len();
        Self {
            schema,
            streams: Streams::new(fields),
            docs: 0,
            totals: alloc::vec![FieldTotals::default(); fields],
        }
    }

    /// Each field's norm bytes by docid, from the lengths written.
    fn norms<P: Spool + ?Sized>(&self, spool: &P) -> Result<Vec<Vec<u8>>, BuildError> {
        (0..self.schema.fields().len())
            .map(|position| {
                let stream = lengths_stream(position);
                let len =
                    usize::try_from(self.streams.len(stream)).map_err(|_| SpoolError::new())?;
                let bytes = Streams::read(spool, stream, 0, len)?;
                let mut cursor = Cursor::new(&bytes);
                let mut norms = Vec::with_capacity(usize::try_from(self.docs).unwrap_or(0));
                while !cursor.is_done() {
                    let len = cursor.varint_u32().map_err(|_| SpoolError::new())?;
                    norms.push(FieldNorm::from_len(len).to_byte());
                }
                Ok(norms)
            })
            .collect()
    }

    fn encode(&self, out: &mut Vec<u8>) {
        put_len(out, self.schema.fields().len());
        for spec in self.schema.fields() {
            out.extend_from_slice(&spec.id().get().to_le_bytes());
            out.push(spec.options());
            out.extend_from_slice(&spec.analyzer().to_bytes());
        }
        self.streams.encode(out);
        put_varint(out, u64::from(self.docs));
        for totals in &self.totals {
            put_varint(out, u64::from(totals.with_field()));
            put_varint(out, totals.total_len());
            put_varint(out, u64::from(totals.terms()));
        }
    }

    fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        let fields = cursor.len()?;
        let specs = (0..fields)
            .map(|_| {
                let id = FieldId::new(cursor.u16()?);
                let options = cursor.u8()?;
                let analyzer = Analyzer::new(cursor.u32()?, cursor.u32()?);
                FieldSpec::from_options(id, analyzer, options)
                    .ok_or(CorruptSegment::UnsupportedOptions { field: id, options })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let schema = Schema::new(specs).map_err(|_| CorruptSegment::Order)?;
        let streams = Streams::decode(cursor)?;
        let docs = cursor.varint_u32()?;
        let totals = (0..fields)
            .map(|_| {
                Ok(FieldTotals::new(
                    cursor.varint_u32()?,
                    cursor.varint()?,
                    cursor.varint_u32()?,
                ))
            })
            .collect::<Result<Vec<_>, CorruptSegment>>()?;
        Ok(Self {
            schema,
            streams,
            docs,
            totals,
        })
    }
}

/// The first stage: documents in key order, their keys straight to the image.
#[derive(Clone, Debug)]
pub(crate) struct DocStage {
    core: Core,
    /// The keys of the key block being filled, fewer than [`KEY_BLOCK`].
    open_keys: Vec<Vec<u8>>,
    /// The last key added, which the next must exceed.
    last: Vec<u8>,
}

impl DocStage {
    pub(crate) fn new(schema: Schema) -> Self {
        Self {
            core: Core::new(schema),
            open_keys: Vec::new(),
            last: Vec::new(),
        }
    }

    /// The schema being written.
    pub(crate) const fn schema(&self) -> &Schema {
        &self.core.schema
    }

    /// Adds the document `key`, greater than every key before it, whose fields have `lengths`
    /// units (by schema position), and returns its docid.
    ///
    /// # Errors
    ///
    /// [`BuildError::DuplicateKey`] when `key` does not follow the last key,
    /// [`BuildError::TooManyDocuments`] past `u32::MAX` documents, and [`BuildError::Spool`]
    /// when the spool refuses a write.
    pub(crate) fn add<P: Spool + ?Sized>(
        &mut self,
        spool: &mut P,
        key: &[u8],
        lengths: &[u32],
    ) -> Result<u32, BuildError> {
        let docid = self.core.docs;
        if docid > 0 && key <= self.last.as_slice() {
            return Err(BuildError::DuplicateKey(key.to_vec()));
        }
        self.core.docs = docid.checked_add(1).ok_or(BuildError::TooManyDocuments)?;
        for (position, totals) in self.core.totals.iter_mut().enumerate() {
            let len = lengths.get(position).copied().unwrap_or(0);
            totals.add_document(len);
            let mut varint = Vec::with_capacity(5);
            put_varint(&mut varint, u64::from(len));
            self.core
                .streams
                .put(spool, lengths_stream(position), &varint)?;
        }
        self.open_keys.push(key.to_vec());
        self.last.clear();
        self.last.extend_from_slice(key);
        if self.open_keys.len() >= KEY_BLOCK {
            self.close_key_block(spool)?;
        }
        Ok(docid)
    }

    /// Records that the last document added came from docid `docid` of merge input `input`.
    pub(crate) fn add_origin<P: Spool + ?Sized>(
        &mut self,
        spool: &mut P,
        input: usize,
        docid: u32,
    ) -> Result<(), BuildError> {
        let mut origin = Vec::with_capacity(10);
        put_len(&mut origin, input);
        put_varint(&mut origin, u64::from(docid));
        self.core.streams.put(spool, ORIGINS, &origin)
    }

    /// Writes the open key block and its key index entry.
    fn close_key_block<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<(), BuildError> {
        let Some(first) = self.open_keys.first() else {
            return Ok(());
        };
        let mut entry = Vec::new();
        put_bytes(&mut entry, first);
        put_varint(&mut entry, self.core.streams.len(Stream::IMAGE));
        self.core.streams.put(spool, KEY_INDEX, &entry)?;
        let mut block = Vec::new();
        put_key_block(&mut block, &self.open_keys)?;
        self.open_keys.clear();
        self.core.streams.put(spool, Stream::IMAGE, &block)
    }

    /// Hands everything collected to the spool, so the stage can be saved.
    pub(crate) fn flush<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<(), BuildError> {
        self.core.streams.flush(spool)
    }

    /// Ends the documents: the last key block is written, and the terms follow.
    pub(crate) fn end<P: Spool + ?Sized>(mut self, spool: &mut P) -> Result<TermStage, BuildError> {
        self.close_key_block(spool)?;
        self.core.streams.flush(spool)?;
        let keys_end = self.core.streams.len(Stream::IMAGE);
        Ok(TermStage {
            core: self.core,
            keys_end,
            term_blocks: 0,
            open: TermBlockWriter::default(),
            norms: None,
        })
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        self.core.encode(out);
        put_len(out, self.open_keys.len());
        for key in &self.open_keys {
            put_bytes(out, key);
        }
        put_bytes(out, &self.last);
    }

    pub(crate) fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        let core = Core::decode(cursor)?;
        let count = cursor.len()?;
        if count >= KEY_BLOCK {
            return Err(CorruptSegment::Length);
        }
        let open_keys = (0..count)
            .map(|_| cursor.bytes().map(<[u8]>::to_vec))
            .collect::<Result<Vec<_>, _>>()?;
        let last = cursor.bytes()?.to_vec();
        Ok(Self {
            core,
            open_keys,
            last,
        })
    }
}

/// The second stage: terms in dictionary order, their postings straight to the image.
#[derive(Clone, Debug)]
pub(crate) struct TermStage {
    core: Core,
    /// Where the keys end and the postings start.
    keys_end: u64,
    term_blocks: u32,
    open: TermBlockWriter,
    /// Each field's norms, read from the lengths once a step needs them.
    norms: Option<Vec<Vec<u8>>>,
}

impl TermStage {
    /// Where each document came from, as [`DocStage::add_origin`] recorded: by docid, the merge
    /// input and its docid there.
    pub(crate) fn origins<P: Spool + ?Sized>(
        &self,
        spool: &P,
    ) -> Result<Vec<(usize, u32)>, BuildError> {
        let len = usize::try_from(self.core.streams.len(ORIGINS)).map_err(|_| SpoolError::new())?;
        let bytes = Streams::read(spool, ORIGINS, 0, len)?;
        let mut cursor = Cursor::new(&bytes);
        let mut origins = Vec::with_capacity(usize::try_from(self.core.docs).unwrap_or(0));
        while !cursor.is_done() {
            let input = cursor.len().map_err(|_| SpoolError::new())?;
            let docid = cursor.varint_u32().map_err(|_| SpoolError::new())?;
            origins.push((input, docid));
        }
        Ok(origins)
    }

    /// Adds the term `key` (a term key, greater than the last) with `postings`, which are not
    /// empty and increase by docid, and, when its field keeps them, `positions`: an entry per
    /// posting. A field without positions ignores them.
    ///
    /// # Errors
    ///
    /// [`BuildError::UnknownField`] when the term's field is not in the schema,
    /// [`BuildError::Postings`] when the list cannot be encoded, and [`BuildError::Spool`] when
    /// the spool refuses a write.
    pub(crate) fn push<P: Spool + ?Sized>(
        &mut self,
        spool: &mut P,
        key: &[u8],
        postings: &[Posting],
        positions: &PositionsWriter,
    ) -> Result<(), BuildError> {
        let (field, _term) =
            split_term_key(key).ok_or(BuildError::UnknownField(FieldId::new(0)))?;
        let position = self
            .core
            .schema
            .position(field)
            .ok_or(BuildError::UnknownField(field))?;
        let spec = *self
            .core
            .schema
            .fields()
            .get(position)
            .ok_or(BuildError::UnknownField(field))?;
        if self.norms.is_none() {
            self.norms = Some(self.core.norms(spool)?);
        }
        let norms = self
            .norms
            .as_ref()
            .and_then(|norms| norms.get(position))
            .map_or(&[][..], Vec::as_slice);
        let docids: Vec<u32> = postings.iter().map(|posting| posting.docid()).collect();
        let list = match spec.frequencies() {
            Frequencies::Kept => {
                let tfs: Vec<u32> = postings.iter().map(|p| u32::from(p.tf())).collect();
                encode_freq_varint(&docids, &tfs)?
            }
            Frequencies::Omitted => encode_varint(&docids)?,
        };
        let list = match spec.positions() {
            Positions::Omitted => list,
            Positions::Kept => {
                let mut stored = Vec::new();
                put_positional(&mut stored, &list, positions);
                stored
            }
        };
        let impacts = stored_impacts(postings, spec, norms);
        let streams = &mut self.core.streams;
        if self.open.is_empty() {
            let mut entry = Vec::new();
            put_bytes(&mut entry, key);
            put_varint(&mut entry, streams.len(TERM_BLOCKS));
            put_varint(
                &mut entry,
                streams.len(Stream::IMAGE).saturating_sub(self.keys_end),
            );
            put_varint(&mut entry, streams.len(IMPACTS));
            streams.put(spool, TERM_INDEX, &entry)?;
        }
        self.open
            .push(key, postings.len(), list.len(), impacts.len())?;
        streams.put(spool, Stream::IMAGE, &list)?;
        streams.put(spool, IMPACTS, &impacts)?;
        if let Some(totals) = self.core.totals.get_mut(position) {
            totals.add_term();
        }
        if self.open.len() >= TERM_BLOCK_BYTES {
            self.close_term_block(spool)?;
        }
        Ok(())
    }

    /// Writes the open dictionary block, if it has entries.
    fn close_term_block<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<(), BuildError> {
        if self.open.is_empty() {
            return Ok(());
        }
        let mut block = Vec::new();
        self.open.finish(&mut block);
        self.term_blocks = self.term_blocks.saturating_add(1);
        self.core.streams.put(spool, TERM_BLOCKS, &block)
    }

    /// Hands everything collected to the spool, so the stage can be saved.
    pub(crate) fn flush<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<(), BuildError> {
        self.core.streams.flush(spool)
    }

    /// Ends the terms: the last dictionary block is written, and the scratch streams follow.
    pub(crate) fn end<P: Spool + ?Sized>(mut self, spool: &mut P) -> Result<Assembly, BuildError> {
        self.close_term_block(spool)?;
        self.core.streams.flush(spool)?;
        let postings_end = self.core.streams.len(Stream::IMAGE);
        Ok(Assembly {
            core: self.core,
            keys_end: self.keys_end,
            postings_end,
            term_blocks: self.term_blocks,
            part: 0,
            offset: 0,
            norms: self.norms,
        })
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        self.core.encode(out);
        put_varint(out, self.keys_end);
        put_varint(out, u64::from(self.term_blocks));
        self.open.encode(out);
    }

    pub(crate) fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        Ok(Self {
            core: Core::decode(cursor)?,
            keys_end: cursor.varint()?,
            term_blocks: cursor.varint_u32()?,
            open: TermBlockWriter::decode(cursor)?,
            norms: None,
        })
    }
}

/// One part the assembly copies into the image after the postings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// A scratch stream, as it is.
    Stream(Stream),
    /// The norms of the field at this schema position, made from its lengths.
    Norms(usize),
}

/// The last stage: the scratch streams copied after the postings, a chunk at a time, then the
/// trailer and the checksum.
#[derive(Clone, Debug)]
pub(crate) struct Assembly {
    core: Core,
    keys_end: u64,
    postings_end: u64,
    term_blocks: u32,
    /// The part being copied, by its place in [`Self::parts`].
    part: usize,
    /// Bytes of it copied.
    offset: u64,
    norms: Option<Vec<Vec<u8>>>,
}

impl Assembly {
    /// The parts after the postings, in image order.
    fn parts(&self) -> Vec<Part> {
        let mut parts = alloc::vec![
            Part::Stream(IMPACTS),
            Part::Stream(TERM_BLOCKS),
            Part::Stream(TERM_INDEX),
            Part::Stream(KEY_INDEX),
        ];
        for (position, spec) in self.core.schema.fields().iter().enumerate() {
            if spec.norms() == LengthNorms::Kept {
                parts.push(Part::Norms(position));
            }
            parts.push(Part::Stream(lengths_stream(position)));
        }
        parts
    }

    /// Copies on while `pace` says to; the image's length once it is sealed.
    ///
    /// # Errors
    ///
    /// [`BuildError::Spool`] when the spool refuses a write or does not give back what was
    /// written.
    pub(crate) fn step<P: Spool + ?Sized, F: FnMut() -> bool>(
        &mut self,
        spool: &mut P,
        pace: &mut Pace<F>,
    ) -> Result<Option<u64>, BuildError> {
        let parts = self.parts();
        while let Some(&part) = parts.get(self.part) {
            let chunk = self.chunk(spool, part)?;
            if chunk.is_empty() {
                self.part = self.part.saturating_add(1);
                self.offset = 0;
                continue;
            }
            self.offset = self.offset.saturating_add(len_u64(chunk.len()));
            self.core.streams.put(spool, Stream::IMAGE, &chunk)?;
            if !pace.spend(Pace::<F>::QUESTION_EVERY) {
                self.core.streams.flush(spool)?;
                return Ok(None);
            }
        }
        self.seal(spool).map(Some)
    }

    /// The next bytes of `part` to copy, empty once it is copied whole.
    fn chunk<P: Spool + ?Sized>(&mut self, spool: &P, part: Part) -> Result<Vec<u8>, BuildError> {
        let start = usize::try_from(self.offset).map_err(|_| SpoolError::new())?;
        match part {
            Part::Stream(stream) => {
                let len = self.core.streams.len(stream).saturating_sub(self.offset);
                let len = usize::try_from(len).unwrap_or(usize::MAX).min(COPY_BYTES);
                Ok(Streams::read(spool, stream, self.offset, len)?.into_owned())
            }
            Part::Norms(position) => {
                if self.norms.is_none() {
                    self.norms = Some(self.core.norms(spool)?);
                }
                let norms = self
                    .norms
                    .as_ref()
                    .and_then(|norms| norms.get(position))
                    .map_or(&[][..], Vec::as_slice);
                let rest = norms.get(start..).unwrap_or_default();
                Ok(rest.get(..COPY_BYTES).unwrap_or(rest).to_vec())
            }
        }
    }

    /// Writes the trailer and the checksum; the image's length.
    fn seal<P: Spool + ?Sized>(&mut self, spool: &mut P) -> Result<u64, BuildError> {
        let streams = &self.core.streams;
        let sections = Sections::new([
            self.keys_end,
            self.postings_end.saturating_sub(self.keys_end),
            streams.len(IMPACTS),
            streams.len(TERM_BLOCKS),
            streams.len(TERM_INDEX),
            streams.len(KEY_INDEX),
        ]);
        let lengths: Vec<u64> = (0..self.core.schema.fields().len())
            .map(|position| streams.len(lengths_stream(position)))
            .collect();
        let trailer = trailer(
            &self.core.schema,
            Header::new(self.core.docs, self.term_blocks, sections),
            &self.core.totals,
            &lengths,
        );
        self.core.streams.put(spool, Stream::IMAGE, &trailer)?;
        let checksum = self.core.streams.checksum(spool)?;
        self.core
            .streams
            .put(spool, Stream::IMAGE, &seal(checksum))?;
        self.core.streams.flush(spool)?;
        Ok(self.core.streams.len(Stream::IMAGE))
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        self.core.encode(out);
        put_varint(out, self.keys_end);
        put_varint(out, self.postings_end);
        put_varint(out, u64::from(self.term_blocks));
        put_len(out, self.part);
        put_varint(out, self.offset);
    }

    pub(crate) fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        Ok(Self {
            core: Core::decode(cursor)?,
            keys_end: cursor.varint()?,
            postings_end: cursor.varint()?,
            term_blocks: cursor.varint_u32()?,
            part: cursor.len()?,
            offset: cursor.varint()?,
            norms: None,
        })
    }
}

/// A length as a stream offset.
fn len_u64(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paces_ask_once_every_so_much_work() {
        let asked = core::cell::Cell::new(0u32);
        let mut pace = Pace::new(|| {
            asked.set(asked.get().saturating_add(1));
            false
        });
        for _ in 1..Pace::<fn() -> bool>::QUESTION_EVERY {
            assert!(pace.spend(1));
        }
        assert!(!pace.spend(1));
        assert!(pace.spend(1));
        assert!(!pace.spend(Pace::<fn() -> bool>::QUESTION_EVERY));
        assert_eq!(asked.get(), 2);
    }

    #[test]
    fn documents_must_come_in_key_order() {
        let field = FieldId::new(1);
        let schema = Schema::new([FieldSpec::new(field, Analyzer::new(0, 0))]).unwrap();
        let mut stage = DocStage::new(schema);
        let mut spool = crate::write::MemorySpool::default();
        assert_eq!(stage.add(&mut spool, b"", &[1]), Ok(0));
        assert_eq!(stage.add(&mut spool, b"b", &[1]), Ok(1));
        for key in [&b"b"[..], b"a"] {
            assert_eq!(
                stage.add(&mut spool, key, &[1]),
                Err(BuildError::DuplicateKey(key.to_vec()))
            );
        }
    }
}
