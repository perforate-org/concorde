//! Merging segments: their live documents become one new segment, deleted ones are dropped.
//!
//! A [`Merge`] runs in steps, each as long as its caller allows, and between two steps is a few
//! numbers it can save ([`Merge::state`]) and take up again ([`Merge::from_state`]), in another
//! process if need be. It walks the inputs twice, as the image is laid out:
//!
//! 1. **Documents.** The inputs' keys in order, a cursor per input; at each key the newest
//!    input's live document is kept and the others dropped. Each kept document's key and lengths
//!    are written, and where it came from (input and docid) goes to a scratch stream.
//! 2. **Terms.** The inputs' dictionaries in order, a cursor per input; each term's postings are
//!    renumbered (old docid → new, from the recorded origins, held in memory during the stage)
//!    and written. A step handles whole terms, so its least work is the largest term's postings.
//! 3. **Assembly.** The scratch streams are copied after the postings, and the image is sealed.
//!
//! Everything a step decides comes from the inputs, the deletions and the state, never from
//! when the caller stops it: the image is the same however the work is split into steps, and the
//! same as [`SegmentWriter`](crate::SegmentWriter) writes for the surviving documents.

use crate::blocks::TermLists;
use crate::bytes::{Cursor, compare, put_len, put_varint, varint_len};
use crate::error::{CorruptSegment, MergeError};
use crate::field::{FieldId, FieldSpec};
use crate::layout::KEY_BLOCK;
use crate::read::Segment;
use crate::search::View;
use crate::source::Source;
use crate::source::Spool;
use crate::write::MemorySpool;
use crate::write::build::{Assembly, DocStage, Pace, TermStage};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use concorde_index::Posting;

/// The bytes that start a saved merge state.
const STATE_MAGIC: [u8; 4] = *b"CMRG";
/// The state layout this version saves and reads.
const STATE_VERSION: u8 = 1;

/// The image of one segment holding the live documents of `inputs`, oldest input first.
///
/// When live documents of two inputs have the same key, the newer input's is kept: an update
/// whose older version was not marked deleted is still applied once. The output is exactly the
/// image [`SegmentWriter`](crate::SegmentWriter) writes for the documents it keeps. This is a
/// [`Merge`] run to its end in memory.
///
/// # Errors
///
/// [`MergeError::NoInputs`] for no inputs, [`MergeError::SchemaMismatch`] when the inputs'
/// schemas differ, [`MergeError::Corrupt`] when an input is damaged, and [`MergeError::Build`]
/// when the output cannot be written.
pub fn merge<S: Source>(inputs: &[View<'_, S>]) -> Result<Vec<u8>, MergeError> {
    let mut job = Merge::new(inputs)?;
    let mut spool = MemorySpool::default();
    while job.step(inputs, &mut spool, || true)? == Progress::Running {}
    Ok(spool.into_image())
}

/// How far a [`Merge`] got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Progress {
    /// It stopped because it was told to; another step goes on.
    Running,
    /// The image is written: the first this many bytes of [`Stream::IMAGE`](crate::Stream::IMAGE).
    Done(u64),
}

/// A merge of segments run a step at a time, which writes its image to a [`Spool`].
///
/// Start one with [`Self::new`], call [`Self::step`] until it reports [`Progress::Done`], and
/// save [`Self::state`] after each step to take it up after a restart with
/// [`Self::from_state`]. Every step takes the same inputs, in the same order, with the same
/// deletions: what was deleted after the merge started must be applied to its output by the
/// caller (by key, once the merge is done). A step that fails leaves the merge unusable; take it
/// up again from the last saved state.
#[derive(Clone, Debug)]
pub struct Merge {
    inputs: Vec<Fingerprint>,
    phase: Phase,
    /// Old docid → new, by input: read from the origins when the terms stage first needs it.
    remap: Option<Remap>,
}

/// What a merge knows of an input to tell it from another.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fingerprint {
    docs: u32,
    checksum: u64,
}

impl Fingerprint {
    const fn of<S: Source>(segment: &Segment<S>) -> Self {
        Self {
            docs: segment.doc_count(),
            checksum: segment.checksum(),
        }
    }
}

/// Where a merge stands.
#[derive(Clone, Debug)]
enum Phase {
    Docs {
        stage: DocStage,
        cursors: Vec<DocCursor>,
    },
    Terms {
        stage: TermStage,
        cursors: Vec<TermCursor>,
    },
    Assemble(Assembly),
    Done(u64),
}

/// An input's next document, and where its lengths start in each field.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DocCursor {
    next: u32,
    /// By schema position: bytes into the field's lengths.
    lengths: Vec<u64>,
}

impl DocCursor {
    fn encode(&self, out: &mut Vec<u8>) {
        put_varint(out, u64::from(self.next));
        self.lengths
            .iter()
            .for_each(|&offset| put_varint(out, offset));
    }

    fn decode(cursor: &mut Cursor<'_>, fields: usize) -> Result<Self, CorruptSegment> {
        Ok(Self {
            next: cursor.varint_u32()?,
            lengths: (0..fields)
                .map(|_| cursor.varint())
                .collect::<Result<Vec<_>, _>>()?,
        })
    }
}

/// An input's next term: its dictionary block, and its entry in the block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TermCursor {
    block: usize,
    entry: usize,
}

impl TermCursor {
    fn encode(self, out: &mut Vec<u8>) {
        put_len(out, self.block);
        put_len(out, self.entry);
    }

    fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        Ok(Self {
            block: cursor.len()?,
            entry: cursor.len()?,
        })
    }
}

/// What a step works with: the inputs, the spool, and how long it may go on.
struct Work<'a, 'v, S, P: ?Sized, F> {
    inputs: &'a [View<'v, S>],
    spool: &'a mut P,
    pace: Pace<F>,
}

/// What a phase's step leads to.
enum Next {
    /// The step stopped where it was told to.
    Stop,
    /// The phase ended; the merge goes on with this one.
    Phase(Box<Phase>),
}

impl Phase {
    /// Goes on with this phase.
    fn advance<S: Source, P: Spool + ?Sized, F: FnMut() -> bool>(
        &mut self,
        remap: &mut Option<Remap>,
        known: &[Fingerprint],
        work: &mut Work<'_, '_, S, P, F>,
    ) -> Result<Next, MergeError> {
        match self {
            Self::Docs { stage, cursors } => {
                if !merge_docs(stage, cursors, work)? {
                    stage.flush(work.spool)?;
                    return Ok(Next::Stop);
                }
                Ok(Next::Phase(Box::new(Self::Terms {
                    stage: stage.clone().end(work.spool)?,
                    cursors: alloc::vec![TermCursor::default(); cursors.len()],
                })))
            }
            Self::Terms { stage, cursors } => {
                if remap.is_none() {
                    *remap = Some(Remap::new(&stage.origins(work.spool)?, known)?);
                }
                let renumber = remap.as_ref().ok_or(MergeError::InputsChanged)?;
                if !merge_terms(stage, cursors, renumber, work)? {
                    stage.flush(work.spool)?;
                    return Ok(Next::Stop);
                }
                *remap = None;
                Ok(Next::Phase(Box::new(Self::Assemble(
                    stage.clone().end(work.spool)?,
                ))))
            }
            Self::Assemble(assembly) => Ok(assembly
                .step(work.spool, &mut work.pace)?
                .map_or(Next::Stop, |len| Next::Phase(Box::new(Self::Done(len))))),
            Self::Done(_) => Ok(Next::Stop),
        }
    }
}

impl Merge {
    /// A merge of `inputs`, oldest first, that has not started.
    ///
    /// # Errors
    ///
    /// [`MergeError::NoInputs`] for no inputs and [`MergeError::SchemaMismatch`] when the
    /// inputs' schemas differ.
    pub fn new<S: Source>(inputs: &[View<'_, S>]) -> Result<Self, MergeError> {
        let schema = inputs
            .first()
            .ok_or(MergeError::NoInputs)?
            .segment()
            .schema();
        if inputs.iter().any(|view| view.segment().schema() != schema) {
            return Err(MergeError::SchemaMismatch);
        }
        let fields = schema.fields().len();
        Ok(Self {
            inputs: inputs
                .iter()
                .map(|view| Fingerprint::of(view.segment()))
                .collect(),
            phase: Phase::Docs {
                stage: DocStage::new(schema),
                cursors: alloc::vec![
                    DocCursor {
                        next: 0,
                        lengths: alloc::vec![0; fields],
                    };
                    inputs.len()
                ],
            },
            remap: None,
        })
    }

    /// Goes on with the merge, writing to `spool`, until it is done or `go_on` says to stop.
    ///
    /// `go_on` is asked between pieces of work (a few dozen documents, a term, a chunk of
    /// copying); a step does at least one piece. After a step that reports
    /// [`Progress::Running`], everything the merge wrote is in the spool and [`Self::state`]
    /// saves where it stands.
    ///
    /// # Errors
    ///
    /// [`MergeError::InputsChanged`] when `inputs` are not the images the merge started with,
    /// [`MergeError::Corrupt`] when an input is damaged, and [`MergeError::Build`] when the
    /// output cannot be written (also when the spool refuses a write).
    pub fn step<S: Source, P: Spool + ?Sized>(
        &mut self,
        inputs: &[View<'_, S>],
        spool: &mut P,
        go_on: impl FnMut() -> bool,
    ) -> Result<Progress, MergeError> {
        let same = inputs.len() == self.inputs.len()
            && inputs
                .iter()
                .zip(&self.inputs)
                .all(|(view, known)| Fingerprint::of(view.segment()) == *known);
        if !same {
            return Err(MergeError::InputsChanged);
        }
        let mut work = Work {
            inputs,
            spool,
            pace: Pace::new(go_on),
        };
        loop {
            if let Phase::Done(len) = self.phase {
                return Ok(Progress::Done(len));
            }
            match self
                .phase
                .advance(&mut self.remap, &self.inputs, &mut work)?
            {
                Next::Stop => return Ok(Progress::Running),
                Next::Phase(next) => self.phase = *next,
            }
        }
    }

    /// Where the merge stands, to save between steps and take up with [`Self::from_state`].
    ///
    /// The bytes depend only on the inputs and on how far the merge got: two runs that stopped
    /// at the same place save the same bytes.
    #[must_use]
    pub fn state(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&STATE_MAGIC);
        out.push(STATE_VERSION);
        put_len(&mut out, self.inputs.len());
        for input in &self.inputs {
            put_varint(&mut out, u64::from(input.docs));
            out.extend_from_slice(&input.checksum.to_le_bytes());
        }
        match &self.phase {
            Phase::Docs { stage, cursors } => {
                out.push(0);
                stage.encode(&mut out);
                for cursor in cursors {
                    cursor.encode(&mut out);
                }
            }
            Phase::Terms { stage, cursors } => {
                out.push(1);
                stage.encode(&mut out);
                for cursor in cursors {
                    cursor.encode(&mut out);
                }
            }
            Phase::Assemble(assembly) => {
                out.push(2);
                assembly.encode(&mut out);
            }
            Phase::Done(len) => {
                out.push(3);
                put_varint(&mut out, *len);
            }
        }
        out
    }

    /// Takes up a merge where [`Self::state`] saved it.
    ///
    /// # Errors
    ///
    /// [`MergeError::BadState`] when `state` is damaged or of another layout.
    pub fn from_state(state: &[u8]) -> Result<Self, MergeError> {
        Self::decode(state).map_err(MergeError::BadState)
    }

    fn decode(bytes: &[u8]) -> Result<Self, CorruptSegment> {
        let mut cursor = Cursor::new(bytes);
        if cursor.take(STATE_MAGIC.len())? != STATE_MAGIC {
            return Err(CorruptSegment::BadMagic);
        }
        let version = cursor.u8()?;
        if version != STATE_VERSION {
            return Err(CorruptSegment::UnsupportedFormat {
                format: u16::from(version),
            });
        }
        let count = cursor.len()?;
        let inputs = (0..count)
            .map(|_| {
                Ok(Fingerprint {
                    docs: cursor.varint_u32()?,
                    checksum: cursor.u64()?,
                })
            })
            .collect::<Result<Vec<_>, CorruptSegment>>()?;
        let phase = match cursor.u8()? {
            0 => {
                let docs = DocStage::decode(&mut cursor)?;
                let fields = docs.schema().fields().len();
                let cursors = (0..count)
                    .map(|_| DocCursor::decode(&mut cursor, fields))
                    .collect::<Result<Vec<_>, _>>()?;
                Phase::Docs {
                    stage: docs,
                    cursors,
                }
            }
            1 => {
                let terms = TermStage::decode(&mut cursor)?;
                let cursors = (0..count)
                    .map(|_| TermCursor::decode(&mut cursor))
                    .collect::<Result<Vec<_>, _>>()?;
                Phase::Terms {
                    stage: terms,
                    cursors,
                }
            }
            2 => Phase::Assemble(Assembly::decode(&mut cursor)?),
            3 => Phase::Done(cursor.varint()?),
            _ => return Err(CorruptSegment::Order),
        };
        cursor.finish()?;
        Ok(Self {
            inputs,
            phase,
            remap: None,
        })
    }
}

/// Merges documents until the inputs run out (true) or `pace` says to stop (false).
fn merge_docs<S: Source, P: Spool + ?Sized, F: FnMut() -> bool>(
    stage: &mut DocStage,
    cursors: &mut [DocCursor],
    work: &mut Work<'_, '_, S, P, F>,
) -> Result<bool, MergeError> {
    let inputs = work.inputs;
    let fields: Vec<FieldId> = stage
        .schema()
        .fields()
        .iter()
        .map(|spec| spec.id())
        .collect();
    let mut readers: Vec<DocReader<'_, S>> = inputs
        .iter()
        .zip(cursors.iter())
        .map(|(view, cursor)| DocReader::new(view.segment(), cursor.clone(), &fields))
        .collect();
    let finished = loop {
        for reader in &mut readers {
            reader.fill()?;
        }
        let tied = tied_at_least(&readers, DocReader::head);
        if tied.is_empty() {
            break true;
        }
        // The newest input's live document wins; the others are dropped.
        let mut kept = None;
        for &at in &tied {
            let (Some(reader), Some(view)) = (readers.get_mut(at), inputs.get(at)) else {
                continue;
            };
            let doc = reader.pop().ok_or(CorruptSegment::Length)?;
            if !view.is_deleted(doc.docid) {
                kept = Some((at, doc));
            }
        }
        if let Some((at, doc)) = kept {
            let _docid = stage.add(work.spool, &doc.key, &doc.lengths)?;
            stage.add_origin(work.spool, at, doc.docid)?;
        }
        let spent = u32::try_from(tied.len())
            .unwrap_or(u32::MAX)
            .saturating_mul(Pace::<F>::DOCUMENT);
        if !work.pace.spend(spent) {
            break false;
        }
    };
    for (cursor, reader) in cursors.iter_mut().zip(readers) {
        *cursor = reader.cursor;
    }
    Ok(finished)
}

/// Merges terms until the inputs run out (true) or `pace` says to stop (false).
fn merge_terms<S: Source, P: Spool + ?Sized, F: FnMut() -> bool>(
    stage: &mut TermStage,
    cursors: &mut [TermCursor],
    remap: &Remap,
    work: &mut Work<'_, '_, S, P, F>,
) -> Result<bool, MergeError> {
    let mut readers = work
        .inputs
        .iter()
        .zip(cursors.iter())
        .map(|(view, &cursor)| TermReader::new(view.segment(), cursor))
        .collect::<Result<Vec<_>, _>>()?;
    let mut postings: Vec<Posting> = Vec::new();
    let finished = loop {
        let tied = tied_at_least(&readers, TermReader::head);
        let Some(key) = tied
            .first()
            .and_then(|&at| readers.get(at))
            .and_then(TermReader::head)
            .map(<[u8]>::to_vec)
        else {
            break true;
        };
        postings.clear();
        let mut read = 0u32;
        for &at in &tied {
            let Some(reader) = readers.get_mut(at) else {
                continue;
            };
            let list = reader.postings()?;
            read = read.saturating_add(u32::try_from(list.len()).unwrap_or(u32::MAX));
            postings.extend(list.iter().filter_map(|posting| {
                remap
                    .get(at, posting.docid())
                    .map(|new| Posting::new(new, posting.tf()))
            }));
            reader.advance()?;
        }
        // Each input's docids keep their order; inputs interleave.
        if tied.len() > 1 {
            postings.sort_unstable_by_key(|posting| posting.docid());
        }
        if !postings.is_empty() {
            stage.push(work.spool, &key, &postings)?;
        }
        if !work
            .pace
            .spend(read.saturating_mul(Pace::<F>::POSTING).max(1))
        {
            break false;
        }
    };
    for (cursor, reader) in cursors.iter_mut().zip(readers) {
        *cursor = reader.cursor;
    }
    Ok(finished)
}

/// The positions of the readers whose head is the least of all heads, in input order.
fn tied_at_least<R>(readers: &[R], head: impl Fn(&R) -> Option<&[u8]>) -> Vec<usize> {
    let Some(least) = readers
        .iter()
        .filter_map(&head)
        .min_by(|left, right| compare(left, right))
    else {
        return Vec::new();
    };
    readers
        .iter()
        .enumerate()
        .filter(|(_, reader)| head(reader).is_some_and(|key| key == least))
        .map(|(at, _)| at)
        .collect()
}

/// A document taken from an input.
struct Doc {
    docid: u32,
    key: Vec<u8>,
    /// By schema position.
    lengths: Vec<u32>,
}

/// An input's documents from its cursor on, a key block at a time.
struct DocReader<'a, S> {
    segment: &'a Segment<S>,
    fields: &'a [FieldId],
    cursor: DocCursor,
    /// The keys from the cursor's document on, to the end of its key block.
    keys: VecDeque<Vec<u8>>,
    /// Their lengths, a document's fields after one another.
    lengths: VecDeque<u32>,
}

impl<'a, S: Source> DocReader<'a, S> {
    const fn new(segment: &'a Segment<S>, cursor: DocCursor, fields: &'a [FieldId]) -> Self {
        Self {
            segment,
            fields,
            cursor,
            keys: VecDeque::new(),
            lengths: VecDeque::new(),
        }
    }

    /// Reads the cursor's key block when nothing of it is left and documents are.
    fn fill(&mut self) -> Result<(), CorruptSegment> {
        if !self.keys.is_empty() || self.cursor.next >= self.segment.doc_count() {
            return Ok(());
        }
        let next = usize::try_from(self.cursor.next).map_err(|_| CorruptSegment::Length)?;
        let (block, within) = (
            next.checked_div(KEY_BLOCK).unwrap_or(0),
            next.checked_rem(KEY_BLOCK).unwrap_or(0),
        );
        let keys = self.segment.key_block(block)?;
        self.keys = keys.into_iter().skip(within).collect();
        let count = self.keys.len();
        let mut columns = Vec::with_capacity(self.fields.len());
        for (&field, &offset) in self.fields.iter().zip(&self.cursor.lengths) {
            let offset = usize::try_from(offset).map_err(|_| CorruptSegment::Length)?;
            let (column, _) = self.segment.lengths_at(field, offset, count)?;
            if column.len() != count {
                return Err(CorruptSegment::Length);
            }
            columns.push(column);
        }
        self.lengths = (0..count)
            .flat_map(|doc| columns.iter().map(move |column| column.get(doc).copied()))
            .map(|len| len.ok_or(CorruptSegment::Length))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// The key of the cursor's document, once filled.
    fn head(&self) -> Option<&[u8]> {
        self.keys.front().map(Vec::as_slice)
    }

    /// Takes the cursor's document and moves on.
    fn pop(&mut self) -> Option<Doc> {
        let key = self.keys.pop_front()?;
        let lengths: Vec<u32> = (0..self.fields.len())
            .map(|_| self.lengths.pop_front().unwrap_or(0))
            .collect();
        for (offset, &len) in self.cursor.lengths.iter_mut().zip(&lengths) {
            *offset = offset.saturating_add(u64::try_from(varint_len(u64::from(len))).unwrap_or(0));
        }
        let docid = self.cursor.next;
        self.cursor.next = docid.saturating_add(1);
        Some(Doc {
            docid,
            key,
            lengths,
        })
    }
}

/// An input's terms from its cursor on, a dictionary block at a time.
struct TermReader<'a, S> {
    segment: &'a Segment<S>,
    cursor: TermCursor,
    /// The cursor's block.
    entries: Vec<(Vec<u8>, FieldSpec, TermLists)>,
}

impl<'a, S: Source> TermReader<'a, S> {
    fn new(segment: &'a Segment<S>, cursor: TermCursor) -> Result<Self, CorruptSegment> {
        let mut reader = Self {
            segment,
            cursor,
            entries: Vec::new(),
        };
        reader.load()?;
        Ok(reader)
    }

    /// Reads the cursor's block, moving past blocks that end before its entry.
    fn load(&mut self) -> Result<(), CorruptSegment> {
        self.entries.clear();
        while self.cursor.block < self.segment.term_block_count() {
            self.entries = self.segment.term_entries(self.cursor.block)?;
            if self.cursor.entry < self.entries.len() {
                return Ok(());
            }
            self.cursor = TermCursor {
                block: self.cursor.block.saturating_add(1),
                entry: 0,
            };
        }
        self.entries.clear();
        Ok(())
    }

    /// The cursor's term key, or `None` past the last.
    fn head(&self) -> Option<&[u8]> {
        self.entries
            .get(self.cursor.entry)
            .map(|(key, _, _)| key.as_slice())
    }

    /// The cursor's postings.
    fn postings(&self) -> Result<Vec<Posting>, CorruptSegment> {
        let Some(&(_, spec, lists)) = self.entries.get(self.cursor.entry) else {
            return Ok(Vec::new());
        };
        self.segment.postings_of(lists, spec)?.postings()
    }

    /// Moves to the next term.
    fn advance(&mut self) -> Result<(), CorruptSegment> {
        self.cursor.entry = self.cursor.entry.saturating_add(1);
        if self.cursor.entry < self.entries.len() {
            return Ok(());
        }
        self.cursor = TermCursor {
            block: self.cursor.block.saturating_add(1),
            entry: 0,
        };
        self.load()
    }
}

/// Each input's docids in the merged segment, `None` for a dropped document.
#[derive(Clone, Debug)]
struct Remap(Vec<Vec<Option<u32>>>);

impl Remap {
    /// The renumbering `origins` (by new docid, the input and old docid) records.
    fn new(origins: &[(usize, u32)], inputs: &[Fingerprint]) -> Result<Self, MergeError> {
        let mut remap: Vec<Vec<Option<u32>>> = inputs
            .iter()
            .map(|input| alloc::vec![None; usize::try_from(input.docs).unwrap_or(0)])
            .collect();
        for (new, &(input, old)) in (0u32..).zip(origins) {
            let slot = remap
                .get_mut(input)
                .and_then(|docs| docs.get_mut(usize::try_from(old).ok()?))
                .ok_or(MergeError::BadState(CorruptSegment::Order))?;
            *slot = Some(new);
        }
        Ok(Self(remap))
    }

    fn get(&self, input: usize, old: u32) -> Option<u32> {
        let old = usize::try_from(old).ok()?;
        self.0.get(input)?.get(old).copied().flatten()
    }
}
