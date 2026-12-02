//! Reading one term's postings: the codec its field uses, with deleted documents hidden.

use crate::field::Frequencies;
use alloc::vec::Vec;
use concorde_index::{CorruptPostings, FreqVarintReader, Posting, PostingReader, VarintReader};

/// Documents of one segment that are deleted: their postings stay in the image until a merge
/// drops them, and readers skip them.
pub trait Deletions {
    /// Whether `docid` is deleted.
    fn is_deleted(&self, docid: u32) -> bool;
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
    fn is_deleted(&self, docid: u32) -> bool {
        let (word, bit) = locate(docid);
        self.words.get(word).is_some_and(|bits| bits & bit != 0)
    }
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

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        match self {
            Self::Frequencies(reader) => reader.advance(target),
            Self::Docids(reader) => reader.advance(target),
        }
    }
}

/// Whether a [`LiveReader`]'s frontier is known to be a live document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frontier {
    /// The inner reader moved since the frontier was last checked.
    Unchecked,
    /// The frontier is live, or the list is consumed.
    Live,
}

/// A reader that hides deleted documents.
///
/// [`PostingReader::pos`] and [`PostingReader::block_end`] are the stored list's, so the
/// driver's block bounds stay aligned with the stored impacts; hiding postings only loosens them.
pub(crate) struct LiveReader<'d, R> {
    inner: R,
    deleted: &'d dyn Deletions,
    frontier: Frontier,
}

impl<R: core::fmt::Debug> core::fmt::Debug for LiveReader<'_, R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LiveReader")
            .field("inner", &self.inner)
            .field("frontier", &self.frontier)
            .finish_non_exhaustive()
    }
}

impl<'d, R: PostingReader> LiveReader<'d, R> {
    pub(crate) fn new(inner: R, deleted: &'d dyn Deletions) -> Self {
        Self {
            inner,
            deleted,
            frontier: Frontier::Unchecked,
        }
    }

    /// Moves the inner reader past deleted postings.
    fn skip_deleted(&mut self) -> Result<(), CorruptPostings> {
        if self.frontier == Frontier::Live {
            return Ok(());
        }
        while let Some(docid) = self.inner.peek()? {
            if !self.deleted.is_deleted(docid) {
                break;
            }
            let _deleted = self.inner.next_step()?;
        }
        self.frontier = Frontier::Live;
        Ok(())
    }
}

impl<R: PostingReader> PostingReader for LiveReader<'_, R> {
    fn len(&self) -> u32 {
        self.inner.len()
    }

    fn pos(&self) -> u32 {
        self.inner.pos()
    }

    fn block_end(&self, block: u32) -> Option<u32> {
        self.inner.block_end(block)
    }

    fn peek(&mut self) -> Result<Option<u32>, CorruptPostings> {
        self.skip_deleted()?;
        self.inner.peek()
    }

    fn tf(&mut self) -> Result<Option<u8>, CorruptPostings> {
        self.skip_deleted()?;
        self.inner.tf()
    }

    fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        self.skip_deleted()?;
        let step = self.inner.next_step()?;
        self.frontier = Frontier::Unchecked;
        Ok(step)
    }

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        let _landed = self.inner.advance(target)?;
        self.frontier = Frontier::Unchecked;
        self.peek()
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
}
