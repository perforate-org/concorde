//! The documents stage of a merge: the inputs' keys in order, the newest live copy of each kept.

use super::{Work, tied_at_least};
use crate::bytes::{Cursor, put_varint, varint_len};
use crate::error::{CorruptSegment, MergeError};
use crate::field::FieldId;
use crate::layout::KEY_BLOCK;
use crate::read::Segment;
use crate::search::View;
use crate::source::{Source, Spool};
use crate::write::build::{DocStage, Pace};
use alloc::collections::VecDeque;
use alloc::vec::Vec;

/// An input's next document, and where its lengths start in each field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct DocCursor {
    next: u32,
    /// By schema position: bytes into the field's lengths.
    lengths: Vec<u64>,
}

impl DocCursor {
    /// The cursor at an input's first document.
    pub(super) fn start(fields: usize) -> Self {
        Self {
            next: 0,
            lengths: alloc::vec![0; fields],
        }
    }

    pub(super) fn encode(&self, out: &mut Vec<u8>) {
        put_varint(out, u64::from(self.next));
        self.lengths
            .iter()
            .for_each(|&offset| put_varint(out, offset));
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, fields: usize) -> Result<Self, CorruptSegment> {
        Ok(Self {
            next: cursor.varint_u32()?,
            lengths: (0..fields)
                .map(|_| cursor.varint())
                .collect::<Result<Vec<_>, _>>()?,
        })
    }
}

/// Merges documents until the inputs run out (true) or `pace` says to stop (false).
pub(super) fn merge_docs<S: Source, P: Spool + ?Sized, F: FnMut() -> bool>(
    stage: &mut DocStage,
    cursors: &mut [DocCursor],
    work: &mut Work<'_, '_, S, P, F>,
) -> Result<bool, MergeError> {
    let fields: Vec<FieldId> = stage
        .schema()
        .fields()
        .iter()
        .map(|spec| spec.id())
        .collect();
    let mut readers: Vec<DocReader<'_, S>> = work
        .inputs
        .iter()
        .zip(cursors.iter())
        .map(|(view, cursor)| DocReader::new(view.segment(), cursor.clone(), &fields))
        .collect();
    let finished = loop {
        readers.iter_mut().try_for_each(DocReader::fill)?;
        let tied = tied_at_least(&readers, DocReader::head);
        if tied.is_empty() {
            break true;
        }
        if let Some((at, doc)) = newest_live(&mut readers, work.inputs, &tied)? {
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

/// Takes the document at the least key from each of the `tied` readers, and returns the newest
/// input's one if it is live: the others are dropped.
fn newest_live<S: Source>(
    readers: &mut [DocReader<'_, S>],
    inputs: &[View<'_, S>],
    tied: &[usize],
) -> Result<Option<(usize, Doc)>, CorruptSegment> {
    let mut kept = None;
    for &at in tied {
        let (Some(reader), Some(view)) = (readers.get_mut(at), inputs.get(at)) else {
            continue;
        };
        let doc = reader.pop().ok_or(CorruptSegment::Length)?;
        if !view.is_deleted(doc.docid) {
            kept = Some((at, doc));
        }
    }
    Ok(kept)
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
