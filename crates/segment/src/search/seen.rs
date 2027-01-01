//! Which of a segment's documents a query sees, and which of them count.

mod live;

pub use live::LiveDocs;

use crate::field::FieldId;
use crate::postings::Deletions;
use concorde_index::{CorruptPostings, LOGICAL_BLOCK_SIZE, Posting, PostingReader};
use concorde_rank::CollectionStats;
use core::ops::RangeInclusive;

/// How many postings are read at once to count them.
const BATCH: usize = 128;

/// The documents of a segment a query sees: those that [count](Counted), less the deleted ones.
#[derive(Clone, Copy)]
pub(super) struct Seen<'s> {
    deleted: &'s dyn Deletions,
    counted: Counted<'s>,
}

impl<'s> Seen<'s> {
    /// Every document but the `deleted`.
    pub(super) const fn new(deleted: &'s dyn Deletions) -> Self {
        Self {
            deleted,
            counted: Counted {
                within: None,
                hidden: None,
                known: None,
            },
        }
    }

    /// The `live` ones, as if there were no others: how many they are and how long is known.
    pub(super) const fn of_live(live: &'s LiveDocs) -> Self {
        let every = Self::new(live);
        // A term's documents need no counting where every one counts.
        let seen = if live.are_all() {
            every
        } else {
            every.without(live)
        };
        Self {
            counted: Counted {
                known: Some(live),
                ..seen.counted
            },
            ..seen
        }
    }

    /// Of those from docid `start` on and before `end` alone.
    pub(super) const fn within(self, start: u32, end: u32) -> Self {
        Self {
            counted: Counted {
                within: Some((start, end)),
                known: None,
                ..self.counted
            },
            ..self
        }
    }

    /// As if there were none of those that `hidden` calls deleted.
    pub(super) const fn without(self, hidden: &'s dyn Deletions) -> Self {
        Self {
            counted: Counted {
                hidden: Some(hidden),
                known: None,
                ..self.counted
            },
            ..self
        }
    }

    /// With `deleted` in place of those deleted until now. What counts stays.
    pub(super) const fn hiding(self, deleted: &'s dyn Deletions) -> Self {
        Self { deleted, ..self }
    }

    /// The documents that count, deleted or not.
    pub(super) const fn counted(&self) -> &Counted<'s> {
        &self.counted
    }

    /// The deleted ones.
    pub(super) const fn deleted(&self) -> &'s dyn Deletions {
        self.deleted
    }
}

/// Those that do not count are deleted as far as the query can tell.
impl Deletions for Seen<'_> {
    fn live_run(&self, docid: u32) -> Option<RangeInclusive<u32>> {
        if self.counted.are_all() {
            return self.deleted.live_run(docid);
        }
        let mut from = docid;
        loop {
            let counted = self.counted.live_run(from)?;
            let live = self.deleted.live_run(*counted.start())?;
            if live.start() <= counted.end() {
                return Some(*live.start()..=*counted.end().min(live.end()));
            }
            from = *live.start();
        }
    }
}

/// The documents that make up the collection a query is asked of; the others leave no trace in
/// its answer.
#[derive(Clone, Copy)]
pub(super) struct Counted<'s> {
    /// The first docid of those it is asked of and the first after them; `None` for all.
    within: Option<(u32, u32)>,
    /// Those that do not count, as deletions.
    hidden: Option<&'s dyn Deletions>,
    /// Them, where how many and how long they are is known without reading.
    known: Option<&'s LiveDocs>,
}

impl Counted<'_> {
    /// Whether every document counts.
    pub(super) const fn are_all(&self) -> bool {
        self.within.is_none() && self.hidden.is_none()
    }

    /// The statistics of `field` in those that count, where they are known without reading.
    pub(super) fn known(&self, field: FieldId) -> Option<CollectionStats> {
        self.known.map(|live| live.collection(field))
    }

    /// Those that count before docid `end`, in order.
    pub(super) fn docids(&self, end: u32) -> impl Iterator<Item = u32> {
        let (start, end) = self
            .within
            .map_or((0, end), |(start, last)| (start, end.min(last)));
        let words = start >> 6..end.div_ceil(64);
        let docids = words.flat_map(move |word| {
            let first = word << 6;
            docids_of(first, self.live_word(first))
        });
        docids.take_while(move |&docid| docid < end)
    }

    /// How many postings of `list`, of a segment of `docs` documents, are of those that count.
    ///
    /// A run of them that likely holds blocks of the list is counted by the positions at its
    /// ends, and shorter ones posting by posting, a block at a time: a jump costs about a block.
    pub(super) fn of_list(
        &self,
        mut list: impl PostingReader,
        docs: u32,
    ) -> Result<u32, CorruptPostings> {
        let long = LOGICAL_BLOCK_SIZE
            .saturating_mul(docs)
            .checked_div(list.len())
            .unwrap_or(docs);
        let mut block = [Posting::new(0, 0); BATCH];
        let mut held = 0_u32;
        // A docid past the segment's is damage, and there may be no going past it.
        while let Some(docid) = list.peek()?.filter(|&docid| docid < docs) {
            let Some(run) = self.live_run(docid) else {
                break;
            };
            let _landed = list.advance(*run.start())?;
            let counted = if run.end().saturating_sub(*run.start()) > long {
                let from = list.pos();
                let next = list.advance(run.end().saturating_add(1))?;
                let to = next.map_or_else(|| list.len(), |_| list.pos());
                to.saturating_sub(from)
            } else {
                let read = list.next_block(&mut block)?;
                let read = block.iter().take(read);
                let counted = read.filter(|posting| !self.is_deleted(posting.docid()));
                u32::try_from(counted.count()).unwrap_or(u32::MAX)
            };
            held = held.saturating_add(counted);
        }
        Ok(held)
    }
}

/// The docids of the bits set in `word`, whose lowest is docid `first`.
fn docids_of(first: u32, word: u64) -> impl Iterator<Item = u32> {
    (0..word.count_ones()).scan(word, move |left, _| {
        let bit = left.trailing_zeros();
        *left &= left.wrapping_sub(1);
        Some(first.saturating_add(bit))
    })
}

/// Those that do not count are its deleted ones.
impl Deletions for Counted<'_> {
    fn live_run(&self, docid: u32) -> Option<RangeInclusive<u32>> {
        let (start, last) = match self.within {
            None => (0, u32::MAX),
            Some((start, end)) => (start, end.checked_sub(1)?),
        };
        let from = docid.max(start);
        if from > last {
            return None;
        }
        let run = self
            .hidden
            .map_or(Some(from..=last), |hidden| hidden.live_run(from))?;
        (*run.start() <= last).then(|| *run.start()..=last.min(*run.end()))
    }

    fn live_word(&self, first: u32) -> u64 {
        let word = self
            .hidden
            .map_or(u64::MAX, |hidden| hidden.live_word(first));
        let below = |docid: u32| {
            let bits = docid.saturating_sub(first);
            1_u64
                .checked_shl(bits)
                .map_or(u64::MAX, |bit| bit.wrapping_sub(1))
        };
        self.within
            .map_or(word, |(start, end)| word & below(end) & !below(start))
    }

    fn is_deleted(&self, docid: u32) -> bool {
        let outside = |(start, end)| docid < start || docid >= end;
        self.within.is_some_and(outside)
            || self.hidden.is_some_and(|hidden| hidden.is_deleted(docid))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::postings::DeletedDocs;
    use crate::{Analyzer, Document, FieldSpec, Schema, Segment, SegmentWriter};
    use alloc::vec::Vec;
    use concorde_index::PlainReader;

    /// Every docid below 200 that `seen` shows, read as a list's reader would.
    fn shown(seen: &dyn Deletions) -> Vec<u32> {
        (0..200).filter(|&docid| !seen.is_deleted(docid)).collect()
    }

    #[test]
    fn what_is_seen_counts_and_is_not_deleted() {
        let deleted: DeletedDocs = (0..200).filter(|docid| docid % 3 == 0).collect();
        let hidden: DeletedDocs = (0..200).filter(|docid| docid % 7 < 4).collect();
        let every = Seen::new(&deleted);
        let some = every.within(20, 130).without(&hidden);
        let expected = |keep: &dyn Fn(u32) -> bool| (0..200).filter(|&n| keep(n)).collect();
        let (whole, kept): (Vec<u32>, Vec<u32>) = (
            expected(&|n| n % 3 != 0),
            expected(&|n| n % 3 != 0 && n % 7 >= 4 && (20..130).contains(&n)),
        );
        assert_eq!(shown(&every), whole);
        assert_eq!(shown(&some), kept);
        assert_eq!(shown(&every.without(&hidden).within(20, 130)), kept);
        assert!(
            some.deleted().is_deleted(21) && !some.deleted().is_deleted(22),
            "as stored"
        );
    }

    #[test]
    fn every_document_counts_until_told_otherwise() {
        let none = DeletedDocs::new();
        let every = Seen::new(&none);
        assert!(every.counted().are_all());
        assert!(!every.within(0, 9).counted().are_all());
        assert!(!every.without(&none).counted().are_all());
    }

    #[test]
    fn the_docids_that_count_end_with_the_segment() {
        let hidden: DeletedDocs = (0..300).filter(|docid| docid % 7 < 4).collect();
        let none = DeletedDocs::new();
        let every = Seen::new(&none);
        let some = every.without(&hidden);
        let docids = |seen: Seen<'_>, docs| seen.counted().docids(docs).collect::<Vec<_>>();
        for (start, end) in [
            (0, 300),
            (3, 9),
            (60, 70),
            (64, 128),
            (65, 65),
            (9, 3),
            (0, 0),
        ] {
            for docs in [0, 1, 63, 64, 65, 128, 130, 299] {
                let within = |n: &u32| (start..end.min(docs)).contains(n);
                let whole: Vec<u32> = (0..300).filter(within).collect();
                let kept: Vec<u32> = whole.iter().copied().filter(|n| n % 7 >= 4).collect();
                let case = (start, end, docs);
                assert_eq!(docids(every.within(start, end), docs), whole, "{case:?}");
                assert_eq!(docids(some.within(start, end), docs), kept, "{case:?}");
            }
        }
    }

    #[test]
    fn a_damaged_list_ends_with_the_segment() {
        let none = DeletedDocs::new();
        let every = Seen::new(&none);
        let of = |docids: &[u32]| every.counted().of_list(PlainReader::new(docids), 9);
        assert_eq!(of(&[1, 2, u32::MAX]), Ok(2));
        assert_eq!(of(&[9]), Ok(0), "the segment has no such document");
    }

    /// A segment of `docs` documents of one word each, in one field.
    fn words(docs: u32) -> Segment<Vec<u8>> {
        let field = FieldSpec::new(FieldId::new(0), Analyzer::new(0, 0));
        let mut writer = SegmentWriter::new(Schema::new([field]).unwrap());
        for docid in 0..docs {
            let mut doc = Document::new(docid.to_be_bytes());
            doc.add(FieldId::new(0), ["word"]);
            writer.add(doc).unwrap();
        }
        Segment::open(writer.finish().unwrap()).unwrap()
    }

    #[test]
    fn how_many_live_ones_there_are_is_known_until_fewer_are_asked_of() {
        let segment = words(130);
        let field = FieldId::new(0);
        let mut live = LiveDocs::all_of(&segment);
        let known = |seen: Seen<'_>| seen.counted().known(field).map(CollectionStats::docs);
        let every = Seen::of_live(&live);
        assert!(every.counted().are_all(), "no term's documents are counted");
        assert_eq!(known(every), Some(130));
        live.delete(&segment, 70);
        let some = Seen::of_live(&live);
        assert!(!some.counted().are_all());
        assert_eq!(known(some), Some(129));
        let none = DeletedDocs::new();
        assert_eq!(known(some.within(0, 99)), None);
        assert_eq!(known(some.without(&none)), None);
        assert_eq!(live.live_word(64), !(1 << 6));
        assert_eq!(some.within(64, 128).counted().docids(130).count(), 63);
    }

    const DOCS: u32 = 5000;

    /// Counts the postings of `docids` that count without `hidden`, over several ranges.
    fn check_list(docids: &[u32], hidden: &DeletedDocs) {
        let none = DeletedDocs::new();
        for (start, end) in [(0, u32::MAX), (0, DOCS), (100, 1900), (2500, 2510), (7, 7)] {
            let seen = Seen::new(&none).without(hidden).within(start, end);
            let counts =
                |docid: &&u32| (start..end).contains(*docid) && !hidden.is_deleted(**docid);
            let held = seen.counted().of_list(PlainReader::new(docids), DOCS);
            let expected = docids.iter().filter(counts).count();
            assert_eq!(
                usize::try_from(held.unwrap()),
                Ok(expected),
                "{start}..{end}"
            );
        }
    }

    #[test]
    fn a_list_counts_the_documents_that_count_in_it() {
        let many: Vec<u32> = (0..DOCS).filter(|docid| docid % 3 != 1).collect();
        let few: Vec<u32> = (0..DOCS).step_by(97).collect();
        let scattered: DeletedDocs = (0..DOCS).filter(|docid| docid % 7 < 4).collect();
        let blocks: DeletedDocs = (0..DOCS).filter(|docid| docid / 700 % 2 == 0).collect();
        let all_but_one: DeletedDocs = (0..DOCS).filter(|&docid| docid != 4998).collect();
        for hidden in [DeletedDocs::new(), scattered, blocks, all_but_one] {
            check_list(&many, &hidden);
            check_list(&few, &hidden);
        }
    }
}
