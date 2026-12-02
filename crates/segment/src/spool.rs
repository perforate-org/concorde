//! Where a segment is written: the image and the scratch streams a resumable merge spills to.

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::fmt;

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

/// Storage refused a write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SpoolError;

impl SpoolError {
    /// A refused write.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl fmt::Display for SpoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("spool storage refused a write")
    }
}

impl core::error::Error for SpoolError {}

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

/// Streams in memory: the writer's spool, and the one-call [`merge()`](crate::merge())'s.
#[derive(Clone, Debug, Default)]
pub(crate) struct MemorySpool {
    streams: BTreeMap<Stream, Vec<u8>>,
}

impl MemorySpool {
    /// The image stream's bytes.
    pub(crate) fn into_image(mut self) -> Vec<u8> {
        self.streams.remove(&Stream::IMAGE).unwrap_or_default()
    }
}

impl Spool for MemorySpool {
    fn write(&mut self, stream: Stream, offset: u64, bytes: &[u8]) -> Result<(), SpoolError> {
        let held = self.streams.entry(stream).or_default();
        let at = usize::try_from(offset).map_err(|_| SpoolError)?;
        held.truncate(at);
        if held.len() != at {
            return Err(SpoolError);
        }
        held.extend_from_slice(bytes);
        Ok(())
    }

    fn read(&self, stream: Stream, offset: u64, len: usize) -> Cow<'_, [u8]> {
        let bytes = self.streams.get(&stream).map_or(&[][..], Vec::as_slice);
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        Cow::Borrowed(
            bytes
                .get(start..start.saturating_add(len))
                .unwrap_or_default(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn memory_streams_grow_at_their_end_and_overwrite_a_replay() {
        let mut spool = MemorySpool::default();
        let scratch = Stream::new(3);
        spool.write(Stream::IMAGE, 0, b"abc").unwrap();
        spool.write(scratch, 0, b"xy").unwrap();
        spool.write(Stream::IMAGE, 1, b"BCD").unwrap();
        assert_eq!(spool.read(Stream::IMAGE, 0, 4).as_ref(), b"aBCD");
        assert_eq!(spool.read(scratch, 1, 1).as_ref(), b"y");
        assert_eq!(spool.write(scratch, 5, b"z"), Err(SpoolError::new()));
        assert_eq!(spool.read(scratch, 1, 9).as_ref(), b"");
        assert_eq!(scratch.get(), 3);
        assert_eq!(
            SpoolError::new().to_string(),
            "spool storage refused a write"
        );
        assert_eq!(spool.into_image(), b"aBCD");
    }
}
