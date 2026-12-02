//! A reader that hides a segment's deleted documents.

use super::Deletions;
use concorde_index::{CorruptPostings, Posting, PostingReader};
use core::ops::RangeInclusive;

/// Whether a [`LiveReader`]'s frontier is known to be a live document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Frontier {
    /// The inner reader moved since the frontier was last checked.
    Unchecked,
    /// The frontier is live, or the list is consumed.
    Live,
    /// Every remaining posting is deleted.
    Done,
}

/// What checking one docid against the deletions found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Check {
    /// It is live.
    Live,
    /// It is deleted, and the inner reader moved to the start of the next live run.
    Moved,
    /// It and every later docid are deleted.
    Done,
}

/// Whether a docid a [`LiveReader`] meets is live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Docid {
    Live,
    /// Deleted, and some later docid is live.
    Deleted,
    /// Deleted, as is every later docid.
    Last,
}

/// A reader that hides deleted documents.
///
/// [`PostingReader::pos`] and [`PostingReader::block_end`] are the stored list's, so the
/// driver's block bounds stay aligned with the stored impacts; hiding postings only loosens them.
pub(crate) struct LiveReader<'d, R> {
    inner: R,
    deleted: &'d dyn Deletions,
    frontier: Frontier,
    /// The live run asked for last: docids before it are deleted, docids in it live. The reader
    /// never moves back, so it answers every docid up to its end.
    run: Option<RangeInclusive<u32>>,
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
            run: None,
        }
    }

    /// Whether `docid` (at or past every docid classified before) is live, asking for the next
    /// live run only when `docid` is past the one known.
    fn classify(&mut self, docid: u32) -> Docid {
        if let Some(run) = &self.run
            && docid <= *run.end()
        {
            return if docid >= *run.start() {
                Docid::Live
            } else {
                Docid::Deleted
            };
        }
        self.run = self.deleted.live_run(docid);
        match &self.run {
            None => Docid::Last,
            Some(run) if *run.start() == docid => Docid::Live,
            Some(_) => Docid::Deleted,
        }
    }

    /// Checks `docid`, which the inner reader has reached, moving the inner reader to the next
    /// live run when it is deleted.
    fn check(&mut self, docid: u32) -> Result<Check, CorruptPostings> {
        match self.classify(docid) {
            Docid::Live => Ok(Check::Live),
            Docid::Last => Ok(Check::Done),
            Docid::Deleted => {
                if let Some(run) = &self.run {
                    let _landed = self.inner.advance(*run.start())?;
                }
                Ok(Check::Moved)
            }
        }
    }

    /// Moves the live postings of `block`, read from the inner reader, to its front, in order;
    /// returns how many.
    fn keep_live(&mut self, block: &mut [Posting]) -> usize {
        let last = block.last().map(|posting| posting.docid());
        let mut kept = 0usize;
        for at in 0..block.len() {
            let Some(posting) = block.get(at).copied() else {
                break;
            };
            match self.classify(posting.docid()) {
                Docid::Live => {}
                Docid::Deleted => continue,
                Docid::Last => {
                    self.frontier = Frontier::Done;
                    break;
                }
            }
            if let Some(slot) = block.get_mut(kept) {
                *slot = posting;
            }
            kept = kept.saturating_add(1);
            // Mostly one live run covers the rest of the block: keep it whole.
            if self.run_covers(last) {
                let rest = at.saturating_add(1)..block.len();
                let moved = rest.len();
                block.copy_within(rest, kept);
                return kept.saturating_add(moved);
            }
        }
        kept
    }

    /// Whether the cached live run reaches `docid`.
    fn run_covers(&self, docid: Option<u32>) -> bool {
        self.run
            .as_ref()
            .zip(docid)
            .is_some_and(|(run, docid)| docid <= *run.end())
    }

    /// Moves the inner reader's frontier to the next live posting.
    fn skip_deleted(&mut self) -> Result<(), CorruptPostings> {
        if self.frontier != Frontier::Unchecked {
            return Ok(());
        }
        while let Some(docid) = self.inner.peek()? {
            match self.check(docid)? {
                Check::Live => break,
                Check::Moved => {}
                Check::Done => {
                    self.frontier = Frontier::Done;
                    return Ok(());
                }
            }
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
        match self.frontier {
            Frontier::Done => Ok(None),
            Frontier::Unchecked | Frontier::Live => self.inner.peek(),
        }
    }

    fn tf(&mut self) -> Result<Option<u8>, CorruptPostings> {
        self.skip_deleted()?;
        match self.frontier {
            Frontier::Done => Ok(None),
            Frontier::Unchecked | Frontier::Live => self.inner.tf(),
        }
    }

    /// Consumes postings until a live one, which it returns: one decode each, without peeking
    /// first.
    fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        match self.frontier {
            Frontier::Done => return Ok(None),
            Frontier::Live => {
                self.frontier = Frontier::Unchecked;
                return self.inner.next_step();
            }
            Frontier::Unchecked => {}
        }
        while let Some(posting) = self.inner.next_step()? {
            match self.check(posting.docid())? {
                Check::Live => return Ok(Some(posting)),
                Check::Moved => {}
                Check::Done => {
                    self.frontier = Frontier::Done;
                    return Ok(None);
                }
            }
        }
        Ok(None)
    }

    /// Decodes the block in one go, then keeps its live postings: within a block the deletions
    /// are asked at most once per live run.
    fn next_block(&mut self, out: &mut [Posting]) -> Result<usize, CorruptPostings> {
        if self.frontier == Frontier::Done {
            return Ok(0);
        }
        let read = self.inner.next_block(out)?;
        self.frontier = Frontier::Unchecked;
        Ok(out.get_mut(..read).map_or(0, |block| self.keep_live(block)))
    }

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        if self.frontier == Frontier::Done {
            return Ok(None);
        }
        let _landed = self.inner.advance(target)?;
        self.frontier = Frontier::Unchecked;
        self.peek()
    }
}
