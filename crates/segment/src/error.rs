//! Errors: what can be wrong with the input to the writer and the merger, and with an image.
//!
//! Images come only from this crate's writer and merger, so a decoding error means the bytes were
//! damaged or written by a layout this version does not know. Readers report it at the first read
//! that meets it instead of returning wrong postings.

use crate::field::FieldId;
use concorde_index::{CorruptPostings, EncodeError};
use concorde_rank::CorruptImpacts;
use core::fmt;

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

/// Why bytes are not a segment image this version can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CorruptSegment {
    /// A read at `offset` runs past the end of its section or of the image.
    Truncated {
        /// Where the read started, from the start of the image or of its section.
        offset: usize,
    },
    /// The image does not start and end with the magic bytes.
    BadMagic,
    /// The image is of a format version this reader does not know.
    UnsupportedFormat {
        /// The image's version.
        format: u16,
    },
    /// A field sets an option bit this reader does not know.
    UnsupportedOptions {
        /// The field.
        field: FieldId,
        /// Its option byte.
        options: u8,
    },
    /// The sections the header describes do not add up to the image's length.
    Length,
    /// The checksum in the footer does not match the bytes before it.
    Checksum,
    /// A varint at `offset` runs past ten bytes or past `u64`.
    Varint {
        /// Where the varint started, from the start of its section.
        offset: usize,
    },
    /// Keys or terms that must strictly increase do not, or a count disagrees with the entries.
    Order,
    /// A posting list is damaged.
    Postings(CorruptPostings),
    /// An impact table is damaged.
    Impacts(CorruptImpacts),
}

impl fmt::Display for CorruptSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { offset } => write!(f, "segment truncated at offset {offset}"),
            Self::BadMagic => f.write_str("not a segment image"),
            Self::UnsupportedFormat { format } => write!(f, "unsupported segment format {format}"),
            Self::UnsupportedOptions { field, options } => write!(
                f,
                "field {} sets unsupported options {options:#04x}",
                field.get()
            ),
            Self::Length => f.write_str("segment sections do not match its length"),
            Self::Checksum => f.write_str("segment checksum mismatch"),
            Self::Varint { offset } => write!(f, "bad varint at offset {offset}"),
            Self::Order => f.write_str("segment entries out of order"),
            Self::Postings(error) => write!(f, "damaged posting list: {error}"),
            Self::Impacts(error) => write!(f, "damaged impact table: {error}"),
        }
    }
}

impl core::error::Error for CorruptSegment {}

impl From<CorruptPostings> for CorruptSegment {
    fn from(error: CorruptPostings) -> Self {
        Self::Postings(error)
    }
}

impl From<CorruptImpacts> for CorruptSegment {
    fn from(error: CorruptImpacts) -> Self {
        Self::Impacts(error)
    }
}

/// Why documents cannot be written as a segment.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildError {
    /// A document has text for a field the schema does not list.
    UnknownField(FieldId),
    /// Two documents have the same key.
    DuplicateKey(alloc::vec::Vec<u8>),
    /// The segment would hold more documents than a `u32` docid counts.
    TooManyDocuments,
    /// A key or dictionary block's groups, or a term's blocks of positions, would start past
    /// a 32-bit offset.
    BlockTooLarge,
    /// A posting list cannot be encoded (it would outgrow its layout's 32-bit offsets).
    Postings(EncodeError),
    /// The storage the segment is written to refused a write or lost one.
    Spool(SpoolError),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownField(field) => write!(f, "field {} is not in the schema", field.get()),
            Self::DuplicateKey(key) => write!(f, "two documents have key {key:02x?}"),
            Self::TooManyDocuments => f.write_str("too many documents for one segment"),
            Self::BlockTooLarge => f.write_str("keys or terms too long for one block"),
            Self::Postings(error) => write!(f, "posting list cannot be encoded: {error}"),
            Self::Spool(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for BuildError {}

impl From<EncodeError> for BuildError {
    fn from(error: EncodeError) -> Self {
        Self::Postings(error)
    }
}

impl From<SpoolError> for BuildError {
    fn from(error: SpoolError) -> Self {
        Self::Spool(error)
    }
}

/// Why segments cannot be merged.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MergeError {
    /// There is nothing to merge.
    NoInputs,
    /// An input image is damaged.
    Corrupt(CorruptSegment),
    /// The inputs do not have the same fields with the same options and analyzers.
    SchemaMismatch,
    /// The merged segment cannot be written.
    Build(BuildError),
    /// A resumed merge was given other inputs than it started with: other images, or a
    /// different number of them.
    InputsChanged,
    /// A saved merge state is damaged.
    BadState(CorruptSegment),
}

impl fmt::Display for MergeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoInputs => f.write_str("no segments to merge"),
            Self::Corrupt(error) => write!(f, "merge input: {error}"),
            Self::SchemaMismatch => f.write_str("merge inputs have different schemas"),
            Self::Build(error) => write!(f, "merge output: {error}"),
            Self::InputsChanged => f.write_str("merge inputs changed since the merge started"),
            Self::BadState(error) => write!(f, "damaged merge state: {error}"),
        }
    }
}

impl core::error::Error for MergeError {}

impl From<CorruptSegment> for MergeError {
    fn from(error: CorruptSegment) -> Self {
        Self::Corrupt(error)
    }
}

impl From<BuildError> for MergeError {
    fn from(error: BuildError) -> Self {
        Self::Build(error)
    }
}
