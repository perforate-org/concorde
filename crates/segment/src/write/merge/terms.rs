//! The terms stage of a merge: the inputs' dictionaries in order, each term's postings renumbered.

use super::{Fingerprint, Work, tied_at_least};
use crate::blocks::TermLists;
use crate::bytes::{Cursor, put_len};
use crate::error::{CorruptSegment, MergeError};
use crate::field::{FieldSpec, Positions};
use crate::postings::PositionsWriter;
use crate::read::Segment;
use crate::source::{Source, Spool};
use crate::write::build::{Pace, TermStage};
use alloc::vec::Vec;
use concorde_index::Posting;

/// An input's next term: its dictionary block, and its entry in the block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TermCursor {
    block: usize,
    entry: usize,
}

impl TermCursor {
    pub(super) fn encode(self, out: &mut Vec<u8>) {
        put_len(out, self.block);
        put_len(out, self.entry);
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>) -> Result<Self, CorruptSegment> {
        Ok(Self {
            block: cursor.len()?,
            entry: cursor.len()?,
        })
    }
}

/// Merges terms until the inputs run out (true) or `pace` says to stop (false).
pub(super) fn merge_terms<S: Source, P: Spool + ?Sized, F: FnMut() -> bool>(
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
    let mut positions = PositionsWriter::default();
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
        let keeps = tied
            .first()
            .and_then(|&at| readers.get(at))
            .map_or(Positions::Omitted, TermReader::positions_kept);
        let read = match keeps {
            Positions::Omitted => gather(&mut readers, &tied, remap, &mut postings)?,
            Positions::Kept => {
                gather_positions(&mut readers, &tied, remap, &mut postings, &mut positions)?
            }
        };
        if !postings.is_empty() {
            stage.push(work.spool, &key, &postings, &positions)?;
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

/// Replaces `postings` with the `tied` readers' postings of their current term, renumbered and
/// in docid order, and moves those readers on. Returns how many postings were read.
fn gather<S: Source>(
    readers: &mut [TermReader<'_, S>],
    tied: &[usize],
    remap: &Remap,
    postings: &mut Vec<Posting>,
) -> Result<u32, CorruptSegment> {
    postings.clear();
    let mut read = 0u32;
    for &at in tied {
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
    // Each input's docids keep their order; inputs interleave. A run already in order sorts in
    // one pass.
    postings.sort_unstable_by_key(|posting| posting.docid());
    Ok(read)
}

/// [`gather`] for a field that keeps positions: `positions` gets each posting's entry, copied as
/// stored.
fn gather_positions<S: Source>(
    readers: &mut [TermReader<'_, S>],
    tied: &[usize],
    remap: &Remap,
    postings: &mut Vec<Posting>,
    positions: &mut PositionsWriter,
) -> Result<u32, MergeError> {
    // Each kept posting, renumbered, with where its entry is in `entries`.
    let mut kept: Vec<(Posting, usize, usize)> = Vec::new();
    let mut entries: Vec<u8> = Vec::new();
    let mut read = 0u32;
    for &at in tied {
        let Some(reader) = readers.get_mut(at) else {
            continue;
        };
        let (list, stored) = reader.postings_with_positions()?;
        read = read.saturating_add(u32::try_from(list.len()).unwrap_or(u32::MAX));
        let stored = stored.ok_or(CorruptSegment::Order)?;
        let mut stored = stored.entries();
        for posting in &list {
            let entry = stored.next().ok_or(CorruptSegment::Order)??;
            if let Some(new) = remap.get(at, posting.docid()) {
                kept.push((Posting::new(new, posting.tf()), entries.len(), entry.len()));
                entries.extend_from_slice(entry);
            }
        }
        reader.advance()?;
    }
    kept.sort_unstable_by_key(|(posting, _, _)| posting.docid());
    postings.clear();
    positions.clear();
    for &(posting, start, len) in &kept {
        postings.push(posting);
        let entry = entries
            .get(start..start.saturating_add(len))
            .ok_or(CorruptSegment::Order)?;
        positions.push_stored(entry)?;
    }
    Ok(read)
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

    /// Whether the cursor's term keeps positions.
    fn positions_kept(&self) -> Positions {
        self.entries
            .get(self.cursor.entry)
            .map_or(Positions::Omitted, |(_, spec, _)| spec.positions())
    }

    /// The cursor's postings and their positions.
    fn postings_with_positions(
        &self,
    ) -> Result<(Vec<Posting>, Option<crate::postings::PositionLists<'a>>), CorruptSegment> {
        let Some(&(_, spec, lists)) = self.entries.get(self.cursor.entry) else {
            return Ok((Vec::new(), None));
        };
        let postings = self.segment.postings_of(lists, spec)?;
        Ok((postings.postings()?, postings.positions()?))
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
pub(super) struct Remap(Vec<Vec<Option<u32>>>);

impl Remap {
    /// The renumbering `origins` (by new docid, the input and old docid) records.
    pub(super) fn new(
        origins: &[(usize, u32)],
        inputs: &[Fingerprint],
    ) -> Result<Self, MergeError> {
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
