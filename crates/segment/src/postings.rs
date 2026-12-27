//! One term's postings: the codec its field uses, with deleted documents hidden, and the
//! positions of a field that keeps them ([`positions`]).

use crate::field::Frequencies;
use alloc::vec::Vec;
use concorde_index::{CorruptPostings, FreqVarintReader, Posting, PostingReader, VarintReader};
use core::ops::RangeInclusive;

mod live;
mod positions;

pub(crate) use live::LiveReader;
pub use positions::PositionLists;
pub(crate) use positions::PositionsWriter;

/// Documents of one segment that are deleted: their postings stay in the image until a merge
/// drops them, and readers skip them.
pub trait Deletions {
    /// The first run of live docids from `docid` on, `None` when every one is deleted: every
    /// docid from `docid` to the run's start is deleted, and every one in the run live.
    ///
    /// Readers ask only when a posting passes the run they know, and jump to the next run's
    /// start with the list's skip index. A set with few deletions answers long runs, so most
    /// postings cost a comparison; a set that deletes all but a few documents (a candidate
    /// filter) answers short runs far apart, so the postings between them are never decoded.
    fn live_run(&self, docid: u32) -> Option<RangeInclusive<u32>>;

    /// Whether `docid` is deleted.
    fn is_deleted(&self, docid: u32) -> bool {
        self.live_run(docid).is_none_or(|run| *run.start() != docid)
    }

    /// Which of the 64 docids from `first` on, a multiple of 64, are live: the lowest bit says
    /// it of `first`.
    ///
    /// Readers that visit every live docid ask this, as scattered ones make for short runs.
    fn live_word(&self, first: u32) -> u64 {
        let live = |bit| u64::from(!self.is_deleted(first.saturating_add(bit)));
        (0..64).map(|bit| live(bit) << bit).sum()
    }
}

/// A set of deleted docids as a bitset.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct DeletedDocs {
    words: Vec<u64>,
    count: u32,
}

impl DeletedDocs {
    /// No deleted documents.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: Vec::new(),
            count: 0,
        }
    }

    /// Marks `docid` deleted; marking it again changes nothing.
    pub fn insert(&mut self, docid: u32) {
        let (word, bit) = locate(docid);
        if self.words.len() <= word {
            self.words.resize(word.saturating_add(1), 0);
        }
        if let Some(bits) = self.words.get_mut(word)
            && *bits & bit == 0
        {
            *bits |= bit;
            self.count = self.count.saturating_add(1);
        }
    }

    /// Deleted documents.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    /// The first docid from `docid` on that is `wanted`; `None` when none is up to `u32::MAX`.
    /// Every docid past the last word is live.
    fn next(&self, docid: u32, wanted: Docs) -> Option<u32> {
        let mut at = docid;
        loop {
            let (word, bit) = locate(at);
            let Some(&bits) = self.words.get(word) else {
                return (wanted == Docs::Live).then_some(at);
            };
            let matching = match wanted {
                Docs::Deleted => bits,
                Docs::Live => !bits,
            } & !bit.wrapping_sub(1);
            if matching != 0 {
                return Some((at & !63) | matching.trailing_zeros());
            }
            at = (at | 63).checked_add(1)?;
        }
    }

    /// Whether no document is deleted.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }
}

impl FromIterator<u32> for DeletedDocs {
    fn from_iter<I: IntoIterator<Item = u32>>(docids: I) -> Self {
        let mut deleted = Self::new();
        for docid in docids {
            deleted.insert(docid);
        }
        deleted
    }
}

impl Deletions for DeletedDocs {
    fn live_run(&self, docid: u32) -> Option<RangeInclusive<u32>> {
        let start = self.next(docid, Docs::Live)?;
        let end = self
            .next(start, Docs::Deleted)
            .and_then(|deleted| deleted.checked_sub(1))
            .unwrap_or(u32::MAX);
        Some(start..=end)
    }

    fn is_deleted(&self, docid: u32) -> bool {
        let (word, bit) = locate(docid);
        self.words.get(word).is_some_and(|bits| bits & bit != 0)
    }

    fn live_word(&self, first: u32) -> u64 {
        let (word, _) = locate(first);
        self.words.get(word).map_or(u64::MAX, |bits| !bits)
    }
}

/// Which documents a scan of a [`DeletedDocs`] looks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Docs {
    Deleted,
    Live,
}

/// The word and bit of `docid` in a bitset.
fn locate(docid: u32) -> (usize, u64) {
    let word = usize::try_from(docid >> 6).unwrap_or(usize::MAX);
    (word, 1u64 << (docid & 63))
}

/// A posting list read with the codec its field was written with.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ListReader<'a> {
    /// Postings with term frequencies.
    Frequencies(FreqVarintReader<'a>),
    /// Postings without; each reads as frequency 1.
    Docids(VarintReader<'a>),
}

impl<'a> ListReader<'a> {
    /// A reader over `list`, encoded as `frequencies` says.
    ///
    /// # Errors
    ///
    /// [`CorruptPostings`] when the list's header is damaged.
    pub fn new(list: &'a [u8], frequencies: Frequencies) -> Result<Self, CorruptPostings> {
        Ok(match frequencies {
            Frequencies::Kept => Self::Frequencies(FreqVarintReader::new(list)?),
            Frequencies::Omitted => Self::Docids(VarintReader::new(list)?),
        })
    }

    /// Every posting, in order.
    ///
    /// # Errors
    ///
    /// [`CorruptPostings`] when a posting cannot be decoded.
    pub fn collect(mut self) -> Result<Vec<Posting>, CorruptPostings> {
        let mut postings = Vec::with_capacity(usize::try_from(self.len()).unwrap_or(0));
        while let Some(posting) = self.next_step()? {
            postings.push(posting);
        }
        Ok(postings)
    }
}

impl PostingReader for ListReader<'_> {
    fn len(&self) -> u32 {
        match self {
            Self::Frequencies(reader) => reader.len(),
            Self::Docids(reader) => reader.len(),
        }
    }

    fn pos(&self) -> u32 {
        match self {
            Self::Frequencies(reader) => reader.pos(),
            Self::Docids(reader) => reader.pos(),
        }
    }

    fn block_end(&self, block: u32) -> Option<u32> {
        match self {
            Self::Frequencies(reader) => reader.block_end(block),
            Self::Docids(reader) => reader.block_end(block),
        }
    }

    fn peek(&mut self) -> Result<Option<u32>, CorruptPostings> {
        match self {
            Self::Frequencies(reader) => reader.peek(),
            Self::Docids(reader) => reader.peek(),
        }
    }

    fn tf(&mut self) -> Result<Option<u8>, CorruptPostings> {
        match self {
            Self::Frequencies(reader) => reader.tf(),
            Self::Docids(reader) => reader.tf(),
        }
    }

    fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        match self {
            Self::Frequencies(reader) => reader.next_step(),
            Self::Docids(reader) => reader.next_step(),
        }
    }

    fn next_block(&mut self, out: &mut [Posting]) -> Result<usize, CorruptPostings> {
        match self {
            Self::Frequencies(reader) => reader.next_block(out),
            Self::Docids(reader) => reader.next_block(out),
        }
    }

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        match self {
            Self::Frequencies(reader) => reader.advance(target),
            Self::Docids(reader) => reader.advance(target),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_index::encode_freq_varint;

    #[test]
    fn deleted_docs_count_each_docid_once() {
        let mut deleted: DeletedDocs = [3, 64, 3, 200].into_iter().collect();
        assert_eq!(deleted.len(), 3);
        assert!(deleted.is_deleted(64) && deleted.is_deleted(200) && !deleted.is_deleted(4));
        assert!(!deleted.is_deleted(u32::MAX));
        deleted.insert(u32::MAX);
        assert!(deleted.is_deleted(u32::MAX));
        assert!(DeletedDocs::new().is_empty() && !deleted.is_empty());
    }

    #[test]
    fn deleted_docs_name_the_next_live_run() {
        let deleted: DeletedDocs = (0..200).filter(|&docid| docid != 130).collect();
        assert_eq!(deleted.live_run(0), Some(130..=130));
        assert_eq!(deleted.live_run(130), Some(130..=130));
        assert_eq!(deleted.live_run(131), Some(200..=u32::MAX));
        assert_eq!(deleted.live_run(5000), Some(5000..=u32::MAX));
        let gaps: DeletedDocs = [10, 70].into_iter().collect();
        assert_eq!(gaps.live_run(0), Some(0..=9));
        assert_eq!(gaps.live_run(10), Some(11..=69));
        let tail: DeletedDocs = (u32::MAX - 70..=u32::MAX).collect();
        assert_eq!(tail.live_run(u32::MAX - 70), None);
        assert_eq!(tail.live_run(0), Some(0..=u32::MAX - 71));
        // The trait's own test of one docid.
        let allowed = Allowed(alloc::vec![7]);
        assert!(!allowed.is_deleted(7) && allowed.is_deleted(6) && allowed.is_deleted(8));
    }

    #[test]
    fn a_word_tells_which_of_its_docids_are_live() {
        let docids = [64, 70, 127, 200];
        let deleted: DeletedDocs = (0..256).filter(|n| !docids.contains(n)).collect();
        let allowed = Allowed(docids.to_vec());
        let second = 1 | 1 << 6 | 1 << 63;
        for (first, word) in [(0, 0), (64, second), (128, 0), (192, 1 << 8)] {
            assert_eq!(deleted.live_word(first), word, "{first}");
            assert_eq!(allowed.live_word(first), word, "{first}");
        }
        assert_eq!(deleted.live_word(256), u64::MAX);
        assert_eq!(allowed.live_word(256), 0);
    }

    #[test]
    fn block_ends_are_the_stored_lists() {
        let docids: Vec<u32> = (1..=300).collect();
        for frequencies in [Frequencies::Kept, Frequencies::Omitted] {
            let list = match frequencies {
                Frequencies::Kept => encode_freq_varint(&docids, &[1; 300]).unwrap(),
                Frequencies::Omitted => concorde_index::encode_varint(&docids).unwrap(),
            };
            let reader = ListReader::new(&list, frequencies).unwrap();
            assert_eq!(reader.block_end(0), Some(128));
            let deleted: DeletedDocs = core::iter::once(5).collect();
            let mut live = LiveReader::new(reader, &deleted);
            assert_eq!(live.block_end(1), Some(256));
            assert_eq!(live.advance(5).unwrap(), Some(6));
            assert!(alloc::format!("{live:?}").starts_with("LiveReader"));
            assert_eq!(live.len(), 300);
        }
    }

    /// Every docid outside a few, as a candidate filter states it.
    struct Allowed(Vec<u32>);

    impl Deletions for Allowed {
        fn live_run(&self, docid: u32) -> Option<RangeInclusive<u32>> {
            let next = *self.0.get(self.0.partition_point(|&a| a < docid))?;
            Some(next..=next)
        }
    }

    #[test]
    fn live_readers_jump_to_where_deletions_say() {
        let docids: Vec<u32> = (0..1000).map(|n| n * 2).collect();
        let list = concorde_index::encode_varint(&docids).unwrap();
        let allowed = Allowed(alloc::vec![3, 4, 900, 1500, 5000]);
        let reader = ListReader::new(&list, Frequencies::Omitted).unwrap();
        let mut live = LiveReader::new(reader, &allowed);
        let mut found = Vec::new();
        while let Some(docid) = live.next().unwrap() {
            found.push(docid);
        }
        assert_eq!(found, [4, 900, 1500]);
        let mut live = LiveReader::new(
            ListReader::new(&list, Frequencies::Omitted).unwrap(),
            &allowed,
        );
        assert_eq!(live.advance(1000).unwrap(), Some(1500));
        assert_eq!(live.advance(1600).unwrap(), None);
        assert_eq!(live.tf().unwrap(), None);
        assert_eq!(live.next_step().unwrap(), None);
        assert_eq!(live.advance(0).unwrap(), None);
        let none = Allowed(Vec::new());
        let mut live =
            LiveReader::new(ListReader::new(&list, Frequencies::Omitted).unwrap(), &none);
        assert_eq!(live.peek().unwrap(), None);
        assert_eq!(live.tf().unwrap(), None);
    }

    #[test]
    fn live_readers_hide_deleted_postings() {
        let list = encode_freq_varint(&[1, 2, 3, 5, 8, 13], &[1, 2, 3, 4, 5, 6]).unwrap();
        let deleted: DeletedDocs = [1, 3, 5, 13].into_iter().collect();
        let reader = ListReader::new(&list, Frequencies::Kept).unwrap();
        let mut live = LiveReader::new(reader, &deleted);
        assert_eq!(live.len(), 6);
        assert_eq!(live.peek().unwrap(), Some(2));
        assert_eq!(live.tf().unwrap(), Some(2));
        assert_eq!(live.next_step().unwrap(), Some(Posting::new(2, 2)));
        assert_eq!(live.advance(4).unwrap(), Some(8));
        assert_eq!(live.pos(), 4);
        assert_eq!(live.next_step().unwrap(), Some(Posting::new(8, 5)));
        assert_eq!(live.peek().unwrap(), None);
        assert_eq!(live.block_end(0), None);
    }

    /// Every live posting, read a block at a time through buffers of `room`. Each read consumes
    /// at least one stored posting, so reads past the list's length are a fault.
    fn by_blocks(live: &mut impl PostingReader, room: usize) -> Vec<Posting> {
        let mut buffer = alloc::vec![Posting::new(0, 0); room];
        let mut found = Vec::new();
        for _ in 0..=live.len() {
            if live.peek().unwrap().is_none() {
                return found;
            }
            let read = live.next_block(&mut buffer).unwrap();
            found.extend(buffer.iter().take(read));
        }
        panic!("block reads never reached the end");
    }

    #[test]
    fn live_readers_read_blocks_as_they_step() {
        let docids: Vec<u32> = (0..400).map(|n| n * 3).collect();
        let tfs: Vec<u32> = (0..400).map(|n| n % 5 + 1).collect();
        let list = encode_freq_varint(&docids, &tfs).unwrap();
        let deletion_sets: [DeletedDocs; 4] = [
            DeletedDocs::new(),
            [0, 3, 300, 381, 384, 600].into_iter().collect(),
            (0..1200).filter(|docid| docid % 7 != 0).collect(),
            (390..1200).collect(),
        ];
        for deleted in &deletion_sets {
            let reader = || ListReader::new(&list, Frequencies::Kept).unwrap();
            let mut stepped = Vec::new();
            let mut live = LiveReader::new(reader(), deleted);
            while let Some(posting) = live.next_step().unwrap() {
                stepped.push(posting);
            }
            for room in [128, 7, 1] {
                assert_eq!(
                    by_blocks(&mut LiveReader::new(reader(), deleted), room),
                    stepped
                );
            }
            // A checked frontier goes first, and an empty buffer takes nothing.
            let mut live = LiveReader::new(reader(), deleted);
            let first = live.peek().unwrap();
            assert_eq!(live.next_block(&mut []).unwrap(), 0);
            assert_eq!(live.peek().unwrap(), first);
            assert_eq!(by_blocks(&mut live, 128), stepped);
            assert_eq!(live.next_block(&mut [Posting::new(0, 0)]).unwrap(), 0);
        }
        let allowed = Allowed(alloc::vec![3, 6, 900, 1197, 5000]);
        let mut live =
            LiveReader::new(ListReader::new(&list, Frequencies::Kept).unwrap(), &allowed);
        let found: Vec<u32> = by_blocks(&mut live, 128)
            .iter()
            .map(|p| p.docid())
            .collect();
        assert_eq!(found, [3, 6, 900, 1197]);
    }
}
