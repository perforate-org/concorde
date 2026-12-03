//! Delta-varint posting lists, with or without term frequencies.
//!
//! ```text
//! count:         u32 LE                  // postings in the list
//! per posting:   gap as LEB128            // the first posting's docid, then the difference
//!   frequency:   (gap << 1 | tf == 1) as LEB128, then tf as one u8 unless it is 1 (capped at 255)
//! skip trailer:  see `skip`               // only when the list has more than one block
//! ```
//!
//! Most postings have tf 1, so the frequency layout folds that case into the gap's low bit (the
//! layout Lucene uses) and pays a frequency byte only for the others. A folded gap needs 33
//! bits, still five LEB128 bytes at most.
//!
//! Gaps are strictly positive, so a decoded list is strictly increasing. Sequential reads never
//! touch the trailer; [`PostingReader::advance`] uses it to jump to the block that can hold its
//! target. Every read is bounded by the payload's end, so trailer bytes are never decoded as
//! postings.

// The cursor's per-posting path is a chain of small functions under a generic reader; left to the
// inliner, it stops partway and every posting pays for calls and `Result`s passed through memory.
#![expect(
    clippy::inline_always,
    reason = "measured: the decode path must inline whole"
)]
mod layout;
mod skip;

use crate::block::{LOGICAL_BLOCK_SIZE, block_start, posting_block};
use crate::error::{AppendError, CorruptPostings, EncodeError};
use crate::posting::{Posting, PostingReader};
use alloc::vec::Vec;
use core::marker::PhantomData;
use layout::{DocidsOnly, Fixed, Layout, WithTf, byte_at, leb128_in, read_leb128};
use skip::{SkipBuilder, SkipIndex};

/// Encodes strictly increasing docids as a [`VarintReader`] list.
///
/// # Errors
///
/// [`EncodeError`] when `docids` is empty, does not strictly increase, or would exceed the
/// layout's 32-bit offsets.
pub fn encode_varint(docids: &[u32]) -> Result<Vec<u8>, EncodeError> {
    encode(docids, Layout::DocidsOnly, |_| Ok(1))
}

/// Encodes strictly increasing docids with their term frequencies as a [`FreqVarintReader`] list.
/// Frequencies above 255 are stored as 255.
///
/// # Errors
///
/// [`EncodeError`] when `docids` is empty, does not strictly increase, does not pair one-to-one
/// with `tfs`, or would exceed the layout's 32-bit offsets.
pub fn encode_freq_varint(docids: &[u32], tfs: &[u32]) -> Result<Vec<u8>, EncodeError> {
    if docids.len() != tfs.len() {
        return Err(EncodeError::Misaligned {
            docids: docids.len(),
            frequencies: tfs.len(),
        });
    }
    encode(docids, Layout::WithTf, |index| {
        let tf = tfs.get(index).copied().ok_or(EncodeError::Misaligned {
            docids: docids.len(),
            frequencies: tfs.len(),
        })?;
        Ok(u8::try_from(tf).unwrap_or(u8::MAX))
    })
}

/// Appends `docid` to a [`VarintReader`] list, without decoding it.
///
/// The result is the list [`encode_varint`] gives for its docids followed by `docid`.
///
/// # Errors
///
/// [`AppendError`] when `list` is damaged, `docid` does not exceed its last docid, or the
/// extended list would exceed the layout's 32-bit counts and offsets.
pub fn append_varint(list: &[u8], docid: u32) -> Result<Vec<u8>, AppendError> {
    append(list, Layout::DocidsOnly, docid, 1)
}

/// Appends `docid` with term frequency `tf` to a [`FreqVarintReader`] list, without decoding it.
///
/// The result is the list [`encode_freq_varint`] gives for its postings followed by this one. A
/// frequency above 255 is stored as 255.
///
/// # Errors
///
/// [`AppendError`] when `list` is damaged, `docid` does not exceed its last docid, or the
/// extended list would exceed the layout's 32-bit counts and offsets.
pub fn append_freq_varint(list: &[u8], docid: u32, tf: u32) -> Result<Vec<u8>, AppendError> {
    append(
        list,
        Layout::WithTf,
        docid,
        u8::try_from(tf).unwrap_or(u8::MAX),
    )
}

/// The payload stays as it is: one posting goes after it, and the header and trailer are
/// written again from the trailer's own block entries.
fn append(list: &[u8], layout: Layout, docid: u32, tf: u8) -> Result<Vec<u8>, AppendError> {
    let count = list
        .first_chunk::<4>()
        .map(|&header| u32::from_le_bytes(header))
        .ok_or(CorruptPostings::Truncated { len: list.len() })?;
    let (skip, payload_end) = SkipIndex::parse(list, count)?;
    // A one-block list has no trailer to resume from: its last docid is at most 128 postings
    // into the payload.
    let (mut skips, last_docid) = if let Some(resumed) = skip.resume(list)? {
        resumed
    } else {
        let final_docid = final_docid(list, layout)?;
        (SkipBuilder::one_block(final_docid), final_docid)
    };
    let position = usize::try_from(count).map_err(|_| EncodeError::TooLarge)?;
    let gap = docid
        .checked_sub(last_docid)
        .filter(|&gap| gap > 0)
        .ok_or(EncodeError::NotIncreasing { index: position })?;
    let extended = count.checked_add(1).ok_or(EncodeError::TooLarge)?;
    let payload = list
        .get(4..payload_end)
        .ok_or(CorruptPostings::TrailerOverlap)?;
    let mut out = Vec::with_capacity(list.len().saturating_add(18));
    out.extend_from_slice(&extended.to_le_bytes());
    out.extend_from_slice(payload);
    skips.posting(position, out.len(), docid)?;
    layout.write_posting(&mut out, gap, tf);
    skips.finish(&mut out)?;
    Ok(out)
}

/// The last docid of `list`, decoded from its payload.
fn final_docid(list: &[u8], layout: Layout) -> Result<u32, CorruptPostings> {
    fn decode_all<L: Fixed>(list: &[u8]) -> Result<u32, CorruptPostings> {
        let mut cursor = Cursor::<L>::open(list)?;
        let mut seen = None;
        while let Some(posting) = cursor.next_step()? {
            seen = Some(posting.docid());
        }
        seen.ok_or(CorruptPostings::Truncated { len: list.len() })
    }
    match layout {
        Layout::DocidsOnly => decode_all::<DocidsOnly>(list),
        Layout::WithTf => decode_all::<WithTf>(list),
    }
}

fn encode(
    docids: &[u32],
    layout: Layout,
    tf_at: impl Fn(usize) -> Result<u8, EncodeError>,
) -> Result<Vec<u8>, EncodeError> {
    let count = u32::try_from(docids.len()).map_err(|_| EncodeError::TooLarge)?;
    if count == 0 {
        return Err(EncodeError::Empty);
    }
    let mut out = Vec::with_capacity(docids.len().saturating_mul(6).saturating_add(4));
    out.extend_from_slice(&count.to_le_bytes());
    let mut skips = SkipBuilder::default();
    let mut prev = None;
    for (index, &docid) in docids.iter().enumerate() {
        let gap = match prev {
            None => docid,
            Some(prev) => docid
                .checked_sub(prev)
                .filter(|&gap| gap > 0)
                .ok_or(EncodeError::NotIncreasing { index })?,
        };
        skips.posting(index, out.len(), docid)?;
        layout.write_posting(&mut out, gap, tf_at(index)?);
        prev = Some(docid);
    }
    skips.finish(&mut out)?;
    Ok(out)
}

/// The decoding state both layouts share.
#[derive(Clone, Debug)]
struct Cursor<'a, L> {
    data: &'a [u8],
    layout: PhantomData<L>,
    count: u32,
    /// The next byte to decode.
    offset: usize,
    payload_end: usize,
    /// Postings consumed.
    pos: u32,
    /// The docid decoded last: the base of the next gap.
    prev: u32,
    /// The frontier, once decoded.
    frontier: Option<Posting>,
    skip: SkipIndex,
}

impl<'a, L: Fixed> Cursor<'a, L> {
    fn open(data: &'a [u8]) -> Result<Self, CorruptPostings> {
        let count = data
            .first_chunk::<4>()
            .map(|&header| u32::from_le_bytes(header))
            .ok_or(CorruptPostings::Truncated { len: data.len() })?;
        let (skip, payload_end) = SkipIndex::parse(data, count)?;
        Ok(Self {
            data,
            layout: PhantomData,
            count,
            offset: 4,
            payload_end,
            pos: 0,
            prev: 0,
            frontier: None,
            skip,
        })
    }

    fn byte(&mut self) -> Result<u8, CorruptPostings> {
        let byte = byte_at(self.data, self.offset, self.payload_end)?;
        self.offset = self.offset.saturating_add(1);
        Ok(byte)
    }

    fn leb128(&mut self) -> Result<u64, CorruptPostings> {
        let (value, next) = read_leb128(
            self.data,
            self.offset,
            self.payload_end,
            L::LAYOUT.varint_top(),
        )?;
        self.offset = next;
        Ok(value)
    }

    /// The frontier, decoding it if needed; `None` once the list is consumed.
    #[inline(always)]
    fn frontier(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        if self.frontier.is_none() && self.pos < self.count {
            self.frontier = Some(self.decode()?);
        }
        Ok(self.frontier)
    }

    #[inline(always)]
    fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        let posting = match self.frontier.take() {
            Some(posting) => posting,
            None if self.pos < self.count => self.decode()?,
            None => return Ok(None),
        };
        self.pos = self.pos.saturating_add(1);
        Ok(Some(posting))
    }

    /// Consumes the frontier and the rest of its block into `out`, as far as it holds them.
    #[inline(always)]
    fn next_block(&mut self, out: &mut [Posting]) -> Result<usize, CorruptPostings> {
        let end = (self.pos | (LOGICAL_BLOCK_SIZE - 1))
            .saturating_add(1)
            .min(self.count);
        let mut slots = out.iter_mut();
        // The frontier, decoded already, goes first.
        let written = if let Some(posting) = self.frontier
            && let Some(slot) = slots.next()
        {
            *slot = posting;
            self.frontier = None;
            self.pos = self.pos.saturating_add(1);
            1usize
        } else {
            0
        };
        // The rest decode with the cursor's state in locals, written back once.
        let want = usize::try_from(end.saturating_sub(self.pos)).unwrap_or(0);
        let (mut prev, mut pos, start) = (self.prev, self.pos, self.pos);
        let payload = self.data.get(..self.payload_end).unwrap_or_default();
        // The undecoded rest of the payload: the fast path checks only that six bytes remain.
        let mut rest = payload.get(self.offset..).unwrap_or_default();
        for slot in slots.take(want) {
            let fast = rest
                .first_chunk::<6>()
                .and_then(|window| decode_in::<L>(window, prev, pos));
            let posting = if let Some((posting, used)) = fast {
                rest = rest.get(used..).unwrap_or_default();
                posting
            } else {
                let offset = payload.len().saturating_sub(rest.len());
                (self.offset, self.prev, self.pos) = (offset, prev, pos);
                let posting = self.decode_checked()?;
                rest = payload.get(self.offset..).unwrap_or_default();
                posting
            };
            prev = posting.docid();
            pos = pos.saturating_add(1);
            *slot = posting;
        }
        let decoded = usize::try_from(pos.saturating_sub(start)).unwrap_or(0);
        self.offset = payload.len().saturating_sub(rest.len());
        (self.prev, self.pos) = (prev, pos);
        Ok(written.saturating_add(decoded))
    }

    /// Decodes the posting at the cursor, which the caller has checked exists.
    #[inline(always)]
    fn decode(&mut self) -> Result<Posting, CorruptPostings> {
        self.decode_fast().map_or_else(|| self.decode_checked(), Ok)
    }

    /// Decodes a posting held whole, and well formed, in the payload's next six bytes: a gap of
    /// at most five bytes and a term frequency. `None` leaves every other case, errors included,
    /// to [`Self::decode_checked`], which then decodes the same posting or reports the fault; the
    /// cursor is unchanged until the posting is known good.
    #[inline(always)]
    fn decode_fast(&mut self) -> Option<Posting> {
        let window = self
            .data
            .get(self.offset..self.payload_end)?
            .first_chunk::<6>()?;
        let (posting, used) = decode_in::<L>(window, self.prev, self.pos)?;
        self.offset = self.offset.checked_add(used)?;
        self.prev = posting.docid();
        Some(posting)
    }

    /// Decodes the posting at the cursor with every read checked, reporting the first fault.
    #[cold]
    #[inline(never)]
    fn decode_checked(&mut self) -> Result<Posting, CorruptPostings> {
        let offset = self.offset;
        let value = self.leb128()?;
        let (gap, tf) = match L::LAYOUT
            .split(value)
            .ok_or(CorruptPostings::VarintOverflow { offset })?
        {
            Ok(folded) => folded,
            Err(gap) => (gap, self.byte()?),
        };
        let docid = if self.pos == 0 {
            Some(gap)
        } else {
            self.prev.checked_add(gap).filter(|_| gap > 0)
        };
        let docid = docid.ok_or(CorruptPostings::BadGap { position: self.pos })?;
        self.prev = docid;
        Ok(Posting::new(docid, tf))
    }

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        match self.frontier()? {
            None => return Ok(None),
            Some(posting) if posting.docid() >= target => return Ok(Some(posting.docid())),
            Some(_) => self.jump(target)?,
        }
        while let Some(posting) = self.frontier()? {
            if posting.docid() >= target {
                return Ok(Some(posting.docid()));
            }
            let _skipped = self.next_step()?;
        }
        Ok(None)
    }

    /// Jumps to the block that can hold `target` when it lies ahead of the cursor's block.
    fn jump(&mut self, target: u32) -> Result<(), CorruptPostings> {
        // A target inside the frontier's block is reached by decoding on: searching the trailer
        // would land on that block again. Probing a long list for nearby candidates, as a long
        // query does for every candidate, is mostly this case.
        if u32::try_from(posting_block(self.pos))
            .ok()
            .and_then(|block| self.skip.block_end(self.data, block))
            .is_some_and(|end| target <= end)
        {
            return Ok(());
        }
        if let Some(landing) = self.skip.landing(self.data, target)?
            && landing.offset() > self.offset
        {
            self.offset = landing.offset();
            self.pos = landing.position();
            self.prev = landing.prev();
            self.frontier = None;
        }
        Ok(())
    }
}

/// The posting held whole, and well formed, in `window`, the six bytes at a cursor whose last
/// docid is `prev` and which has consumed `pos` postings, with the bytes it takes; `None` for
/// every other case, errors included.
#[inline(always)]
fn decode_in<L: Fixed>(window: &[u8; 6], prev: u32, pos: u32) -> Option<(Posting, usize)> {
    let [first, second, ..] = *window;
    // Most gaps of a dense list fit one byte: decoded in 32 bits, without the general varint.
    let (gap, tf, used) = if first & 0x80 == 0 {
        L::LAYOUT.split_byte(first, second)
    } else {
        let (value, used) = leb128_in(window, L::LAYOUT.varint_top())?;
        match L::LAYOUT.split(value)? {
            Ok((gap, tf)) => (gap, tf, used),
            Err(gap) => (gap, *window.get(used)?, used.checked_add(1)?),
        }
    };
    // The first posting's gap is its docid, and `prev` is 0 there; a later gap is never 0.
    if gap == 0 && pos != 0 {
        return None;
    }
    Some((Posting::new(prev.checked_add(gap)?, tf), used))
}

/// Defines a reader newtype over [`Cursor`] opened with a list layout, and implements
/// [`PostingReader`] for it.
macro_rules! posting_reader {
    ($(#[$doc:meta])* $reader:ident, $layout:ty) => {
        $(#[$doc])*
        #[derive(Clone, Debug)]
        pub struct $reader<'a>(Cursor<'a, $layout>);

        impl<'a> $reader<'a> {
            /// Opens `data`, reading its header and skip trailer; postings decode lazily.
            ///
            /// # Errors
            ///
            /// [`CorruptPostings`] when the header or trailer is malformed.
            pub fn new(data: &'a [u8]) -> Result<Self, CorruptPostings> {
                Cursor::open(data).map(Self)
            }
        }

        impl PostingReader for $reader<'_> {
            #[inline(always)]
            fn len(&self) -> u32 {
                self.0.count
            }

            #[inline(always)]
            fn pos(&self) -> u32 {
                self.0.pos
            }

            fn block_end(&self, block: u32) -> Option<u32> {
                let next = block.checked_add(1)?;
                if block_start(next)? >= self.0.count {
                    return None;
                }
                self.0.skip.block_end(self.0.data, block)
            }

            #[inline(always)]
            fn peek(&mut self) -> Result<Option<u32>, CorruptPostings> {
                Ok(self.0.frontier()?.map(Posting::docid))
            }

            #[inline(always)]
            fn tf(&mut self) -> Result<Option<u8>, CorruptPostings> {
                Ok(self.0.frontier()?.map(Posting::tf))
            }

            #[inline(always)]
            fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
                self.0.next_step()
            }

            #[inline(always)]
            fn next_block(&mut self, out: &mut [Posting]) -> Result<usize, CorruptPostings> {
                self.0.next_block(out)
            }

            #[inline(always)]
            fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
                self.0.advance(target)
            }
        }
    };
}

posting_reader!(
    /// A cursor over a list from [`encode_varint`]; every posting reports term frequency 1.
    VarintReader,
    DocidsOnly
);

posting_reader!(
    /// A cursor over a list from [`encode_freq_varint`].
    FreqVarintReader,
    WithTf
);

#[cfg(test)]
mod tests {
    use super::*;

    use proptest::prelude::*;

    /// Decodes `bytes` posting by posting through both paths, from identical cursors, and checks
    /// they agree on every result and on where they leave the cursor, up to the first fault.
    fn paths_agree<L: Fixed + Clone>(bytes: &[u8]) {
        let Ok(mut fast) = Cursor::<L>::open(bytes) else {
            return;
        };
        let mut checked = fast.clone();
        while fast.pos < fast.count {
            let result = fast.decode();
            assert_eq!(result, checked.decode_checked());
            assert_eq!((fast.offset, fast.prev), (checked.offset, checked.prev));
            if result.is_err() {
                return;
            }
            fast.pos = fast.pos.saturating_add(1);
            checked.pos = checked.pos.saturating_add(1);
        }
    }

    /// Decodes `bytes` with the fast path wherever six payload bytes remain, and checks it takes
    /// each such posting itself, as the checked read would decode it, rather than leaving it to
    /// the checked read.
    fn fast_path_takes_every_whole_posting<L: Fixed + Clone>(bytes: &[u8]) {
        let mut cursor = Cursor::<L>::open(bytes).unwrap();
        while cursor.pos < cursor.count && cursor.offset.saturating_add(6) <= cursor.payload_end {
            let mut checked = cursor.clone();
            let expected = checked.decode_checked().ok();
            assert_eq!(cursor.decode_fast(), expected, "posting {}", cursor.pos);
            assert_eq!((cursor.offset, cursor.prev), (checked.offset, checked.prev));
            cursor.pos = cursor.pos.saturating_add(1);
        }
    }

    /// A well-formed list never needs the checked read while six bytes remain: not for the first
    /// posting at docid 0, nor for gaps of any width, up to a fifth byte of `0x0F`.
    #[test]
    fn the_fast_path_decodes_every_posting_held_whole() {
        let docids = [
            0,
            0xF000_0000, // a five-byte gap whose last byte is 0x0F
            0xF000_0001,
            0xF000_0081, // two bytes
            0xF000_4081, // three
            0xF020_4081, // four
            0xF020_4082,
            0xF020_4083,
            0xF020_4084,
            0xF020_4085,
            0xF020_4086,
            0xF020_4087,
        ];
        let tfs: Vec<u32> = (1..=12).collect();
        fast_path_takes_every_whole_posting::<WithTf>(&encode_freq_varint(&docids, &tfs).unwrap());
        fast_path_takes_every_whole_posting::<DocidsOnly>(&encode_varint(&docids).unwrap());
    }

    /// The skip index answers for its own blocks only: past the last there is no level-0 entry,
    /// even where a level-1 entry follows.
    #[test]
    fn the_skip_index_has_no_block_past_its_last() {
        let docids: Vec<u32> = (0..300).collect();
        let list = encode_varint(&docids).unwrap();
        let (skip, _) = SkipIndex::parse(&list, 300).unwrap();
        assert_eq!(skip.block_end(&list, 1), Some(255));
        assert_eq!(skip.block_end(&list, 2), Some(299));
        assert_eq!(skip.block_end(&list, 3), None);
    }

    proptest! {
        #[test]
        fn fast_and_checked_decoding_agree_on_damaged_lists(
            gaps in proptest::collection::vec(1u32..1 << 20, 1..400),
            tfs in proptest::collection::vec(any::<u8>(), 400),
            damage in proptest::collection::vec((any::<usize>(), any::<u8>()), 0..4),
        ) {
            let docids: Vec<u32> = gaps
                .iter()
                .scan(0u32, |prev, &gap| {
                    *prev = prev.checked_add(gap)?;
                    Some(*prev)
                })
                .collect();
            let tfs: Vec<u32> = tfs.iter().take(docids.len()).map(|&tf| u32::from(tf)).collect();
            for mut bytes in [
                encode_freq_varint(&docids, &tfs).unwrap(),
                encode_varint(&docids).unwrap(),
            ] {
                for &(at, byte) in &damage {
                    let payload = bytes.len().saturating_sub(4);
                    let at = at.checked_rem(payload).unwrap().saturating_add(4);
                    bytes[at] = byte;
                }
                paths_agree::<WithTf>(&bytes);
                paths_agree::<DocidsOnly>(&bytes);
            }
        }
    }
}
