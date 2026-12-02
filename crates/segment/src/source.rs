//! Where an image's bytes come from, the spans of it a reader asks for, and where a writer puts
//! them ([`Spool`]).

use crate::error::{CorruptSegment, SpoolError};
use alloc::borrow::Cow;
use alloc::vec::Vec;

/// Storage holding one segment image, read by range.
///
/// A [`Segment`](crate::Segment) keeps only the image's small indexes and its norms in memory and
/// reads everything else (dictionary blocks, posting lists, key blocks, lengths) when a query or
/// merge needs it, so an image can stay where it was written: a slice in memory, a file, a run
/// of stable-memory pages. Storage that is itself memory hands out borrowed bytes; other storage
/// copies the range out.
pub trait Source {
    /// The image's length in bytes.
    fn size(&self) -> usize;

    /// The `len` bytes starting at `offset`.
    ///
    /// The segment asks only for ranges that end within [`Self::size`].
    fn read(&self, offset: usize, len: usize) -> Cow<'_, [u8]>;
}

impl Source for [u8] {
    fn size(&self) -> usize {
        self.len()
    }

    fn read(&self, offset: usize, len: usize) -> Cow<'_, [u8]> {
        let end = offset.saturating_add(len);
        Cow::Borrowed(self.get(offset..end).unwrap_or_default())
    }
}

impl Source for Vec<u8> {
    fn size(&self) -> usize {
        self.len()
    }

    fn read(&self, offset: usize, len: usize) -> Cow<'_, [u8]> {
        self.as_slice().read(offset, len)
    }
}

impl<S: Source + ?Sized> Source for &S {
    fn size(&self) -> usize {
        (**self).size()
    }

    fn read(&self, offset: usize, len: usize) -> Cow<'_, [u8]> {
        (**self).read(offset, len)
    }
}

/// One byte stream of a [`Spool`].
///
/// [`Stream::IMAGE`] is the segment image being written; the others are scratch the writer
/// copies into the image before it finishes. A stream number is never reused for another
/// purpose within one merge, so storage may key streams by number alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Stream(u32);

impl Stream {
    /// The segment image.
    pub const IMAGE: Self = Self(0);

    /// The stream's number.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    pub(crate) const fn new(number: u32) -> Self {
        Self(number)
    }
}

/// Byte streams that a [`Merge`](crate::Merge) writes, each growing at its end.
///
/// The merge writes every stream in order, a step's bytes after the previous step's, and reads
/// back only bytes it wrote. A step that was cut short (a crash between two writes) is replayed
/// from the last saved state, so a write may land on bytes an earlier attempt already wrote; the
/// bytes are the same, and storage simply overwrites them.
pub trait Spool {
    /// Writes `bytes` at `offset` of `stream`. `offset` never exceeds what the stream holds.
    ///
    /// # Errors
    ///
    /// [`SpoolError`] when storage cannot hold them; the merge stops with
    /// [`BuildError::Spool`](crate::BuildError::Spool).
    fn write(&mut self, stream: Stream, offset: u64, bytes: &[u8]) -> Result<(), SpoolError>;

    /// The `len` bytes at `offset` of `stream`, all of them written before.
    fn read(&self, stream: Stream, offset: u64, len: usize) -> Cow<'_, [u8]>;
}

/// A range of an image: where it starts and how long it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Span {
    start: usize,
    len: usize,
}

impl Span {
    pub(crate) const fn new(start: usize, len: usize) -> Self {
        Self { start, len }
    }

    pub(crate) const fn len(self) -> usize {
        self.len
    }

    /// Where the span ends, or `None` past `usize::MAX`.
    pub(crate) const fn end(self) -> Option<usize> {
        self.start.checked_add(self.len)
    }

    /// The `len` bytes at `offset` from the span's start.
    ///
    /// # Errors
    ///
    /// [`CorruptSegment::Truncated`] when they run past the span's end.
    pub(crate) const fn sub(self, offset: usize, len: usize) -> Result<Self, CorruptSegment> {
        let truncated = CorruptSegment::Truncated { offset };
        let Some(end) = offset.checked_add(len) else {
            return Err(truncated);
        };
        if end > self.len {
            return Err(truncated);
        }
        Ok(Self {
            start: self.start.saturating_add(offset),
            len,
        })
    }
}

/// Reads `span` of `source`.
///
/// # Errors
///
/// [`CorruptSegment::Truncated`] when the span runs past the end of the image.
pub(crate) fn read_span<S: Source + ?Sized>(
    source: &S,
    span: Span,
) -> Result<Cow<'_, [u8]>, CorruptSegment> {
    match span.end() {
        Some(end) if end <= source.size() => Ok(source.read(span.start, span.len)),
        _ => Err(CorruptSegment::Truncated { offset: span.start }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_stay_within_their_bounds() {
        let span = Span::new(10, 5);
        assert_eq!(span.sub(1, 3), Ok(Span::new(11, 3)));
        assert_eq!(span.sub(0, 5), Ok(span));
        assert_eq!(span.sub(3, 3), Err(CorruptSegment::Truncated { offset: 3 }));
        assert!(span.sub(usize::MAX, 2).is_err());
        assert_eq!(Span::new(usize::MAX, 1).end(), None);
    }

    #[test]
    fn slices_read_by_range() {
        let bytes = [1u8, 2, 3, 4];
        let slice: &[u8] = &bytes;
        assert_eq!(read_span(slice, Span::new(1, 2)).unwrap(), &[2, 3][..]);
        assert_eq!(read_span(slice, Span::new(4, 0)).unwrap(), &[0u8; 0][..]);
        assert_eq!(
            read_span(slice, Span::new(3, 2)),
            Err(CorruptSegment::Truncated { offset: 3 })
        );
        assert_eq!(slice.read(3, 2), Cow::Borrowed(&[0u8; 0][..]));
        let owned = bytes.to_vec();
        assert_eq!(read_span(&owned, Span::new(0, 4)).unwrap(), &bytes[..]);
        assert_eq!(Source::size(&&owned), 4);
    }
}
