//! Fields: what a segment indexes and how. Each field has its own terms, statistics and options.
//!
//! The options are stored in one byte per field: bit 0 drops frequencies, bit 1 drops norms and
//! bit 2 keeps positions. Bits this version does not know make an image unreadable rather than
//! misread.

use alloc::vec::Vec;
use core::fmt;

/// A field's number within an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FieldId(u16);

impl FieldId {
    /// The field numbered `id`.
    #[must_use]
    pub const fn new(id: u16) -> Self {
        Self(id)
    }

    /// The field's number.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

/// Whether a field's postings carry term frequencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Frequencies {
    /// Each posting stores its term frequency (capped at 255).
    Kept,
    /// Postings store docids only and score as frequency 1.
    Omitted,
}

/// Whether a field's documents carry a length norm for ranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LengthNorms {
    /// One norm byte per document: BM25 normalizes by length.
    Kept,
    /// No norms: BM25 scores as if every document had the average length (`b = 0`).
    Omitted,
}

/// Whether a field's postings carry where in the field each occurrence stands, for phrase
/// queries. Positions cost about as much as the postings themselves, so a field keeps them only
/// when asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Positions {
    /// Each posting stores the positions of the term's occurrences.
    Kept,
    /// Postings store no positions.
    Omitted,
}

/// The analyzer whose terms a field holds. Segments analyzed differently do not mix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Analyzer {
    id: u32,
    version: u32,
}

impl Analyzer {
    /// Analyzer `id` at `version`; both are the caller's numbering.
    #[must_use]
    pub const fn new(id: u32, version: u32) -> Self {
        Self { id, version }
    }

    /// The analyzer as a field table stores it: number, then version, each little-endian.
    pub(crate) const fn to_bytes(self) -> [u8; 8] {
        let [id0, id1, id2, id3] = self.id.to_le_bytes();
        let [v0, v1, v2, v3] = self.version.to_le_bytes();
        [id0, id1, id2, id3, v0, v1, v2, v3]
    }
}

/// One field of a schema: its number, analyzer and options.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldSpec {
    id: FieldId,
    analyzer: Analyzer,
    frequencies: Frequencies,
    norms: LengthNorms,
    positions: Positions,
}

/// Option bit: postings without frequencies.
const NO_FREQUENCIES: u8 = 1;
/// Option bit: no length norms.
const NO_NORMS: u8 = 1 << 1;
/// Option bit: postings with positions.
const POSITIONS: u8 = 1 << 2;
/// Every option bit this version reads.
const KNOWN: u8 = NO_FREQUENCIES | NO_NORMS | POSITIONS;

impl FieldSpec {
    /// Field `id` analyzed by `analyzer`, with frequencies and norms kept and no positions.
    #[must_use]
    pub const fn new(id: FieldId, analyzer: Analyzer) -> Self {
        Self {
            id,
            analyzer,
            frequencies: Frequencies::Kept,
            norms: LengthNorms::Kept,
            positions: Positions::Omitted,
        }
    }

    /// The same field with `frequencies`.
    #[must_use]
    pub const fn with_frequencies(self, frequencies: Frequencies) -> Self {
        Self {
            frequencies,
            ..self
        }
    }

    /// The same field with `norms`.
    #[must_use]
    pub const fn with_norms(self, norms: LengthNorms) -> Self {
        Self { norms, ..self }
    }

    /// The same field with `positions`.
    #[must_use]
    pub const fn with_positions(self, positions: Positions) -> Self {
        Self { positions, ..self }
    }

    /// The field's number.
    #[must_use]
    pub const fn id(self) -> FieldId {
        self.id
    }

    /// The field's analyzer.
    #[must_use]
    pub const fn analyzer(self) -> Analyzer {
        self.analyzer
    }

    /// Whether postings carry frequencies.
    #[must_use]
    pub const fn frequencies(self) -> Frequencies {
        self.frequencies
    }

    /// Whether documents carry norms.
    #[must_use]
    pub const fn norms(self) -> LengthNorms {
        self.norms
    }

    /// Whether postings carry positions.
    #[must_use]
    pub const fn positions(self) -> Positions {
        self.positions
    }

    /// The option byte stored for the field.
    pub(crate) const fn options(self) -> u8 {
        let frequencies = match self.frequencies {
            Frequencies::Kept => 0,
            Frequencies::Omitted => NO_FREQUENCIES,
        };
        let norms = match self.norms {
            LengthNorms::Kept => 0,
            LengthNorms::Omitted => NO_NORMS,
        };
        let positions = match self.positions {
            Positions::Kept => POSITIONS,
            Positions::Omitted => 0,
        };
        frequencies | norms | positions
    }

    /// The field stored with option byte `options`, or `None` when it sets an unknown bit.
    pub(crate) const fn from_options(id: FieldId, analyzer: Analyzer, options: u8) -> Option<Self> {
        if options & !KNOWN != 0 {
            return None;
        }
        let frequencies = if options & NO_FREQUENCIES == 0 {
            Frequencies::Kept
        } else {
            Frequencies::Omitted
        };
        let norms = if options & NO_NORMS == 0 {
            LengthNorms::Kept
        } else {
            LengthNorms::Omitted
        };
        let positions = if options & POSITIONS == 0 {
            Positions::Omitted
        } else {
            Positions::Kept
        };
        Some(Self {
            id,
            analyzer,
            frequencies,
            norms,
            positions,
        })
    }
}

/// A schema that lists the field twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicateField(FieldId);

impl DuplicateField {
    /// The field listed twice.
    #[must_use]
    pub const fn field(self) -> FieldId {
        self.0
    }
}

impl fmt::Display for DuplicateField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "field {} listed twice", self.0.get())
    }
}

impl core::error::Error for DuplicateField {}

/// The fields of an index, in field order, each once.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Schema {
    fields: Vec<FieldSpec>,
}

impl Schema {
    /// A schema of `fields`, in any order.
    ///
    /// # Errors
    ///
    /// [`DuplicateField`] when two fields have the same number.
    pub fn new(fields: impl IntoIterator<Item = FieldSpec>) -> Result<Self, DuplicateField> {
        let mut fields: Vec<FieldSpec> = fields.into_iter().collect();
        fields.sort_by_key(|field| field.id);
        if let Some(pair) = fields
            .windows(2)
            .find(|pair| pair.first().map(|f| f.id) == pair.last().map(|f| f.id))
        {
            return Err(DuplicateField(
                pair.first().map_or(FieldId::new(0), |field| field.id),
            ));
        }
        Ok(Self { fields })
    }

    /// A schema of `fields`, already strictly increasing by number.
    pub(crate) const fn from_sorted(fields: Vec<FieldSpec>) -> Self {
        Self { fields }
    }

    /// The fields, in field order.
    #[must_use]
    pub fn fields(&self) -> &[FieldSpec] {
        &self.fields
    }

    /// The position of `field` in [`Self::fields`].
    pub(crate) fn position(&self, field: FieldId) -> Option<usize> {
        self.fields
            .binary_search_by_key(&field, |spec| spec.id)
            .ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn options_round_trip_and_unknown_bits_are_refused() {
        let base = FieldSpec::new(FieldId::new(3), Analyzer::new(2, 7));
        for options in 0..8u8 {
            let spec = FieldSpec::from_options(base.id(), base.analyzer(), options).unwrap();
            assert_eq!(spec.options(), options);
            let rebuilt = base
                .with_frequencies(spec.frequencies())
                .with_norms(spec.norms())
                .with_positions(spec.positions());
            assert_eq!(rebuilt, spec);
        }
        assert_eq!(base.options(), 0);
        let both = base
            .with_frequencies(Frequencies::Omitted)
            .with_norms(LengthNorms::Omitted);
        assert_eq!(both.options(), 0b11);
        assert_eq!(base.with_norms(LengthNorms::Omitted).options(), 0b10);
        assert_eq!(base.with_positions(Positions::Kept).options(), 0b100);
        assert_eq!(
            DuplicateField(FieldId::new(4)).to_string(),
            "field 4 listed twice"
        );
        assert_eq!(DuplicateField(FieldId::new(4)).field(), FieldId::new(4));
        assert_eq!(
            FieldSpec::from_options(base.id(), base.analyzer(), 1 << 3),
            None
        );
        assert_eq!(
            FieldSpec::from_options(base.id(), base.analyzer(), 0x80),
            None
        );
    }

    #[test]
    fn schemas_sort_and_refuse_duplicates() {
        let analyzer = Analyzer::new(1, 1);
        let a = FieldSpec::new(FieldId::new(5), analyzer);
        let b = FieldSpec::new(FieldId::new(2), analyzer);
        let schema = Schema::new([a, b]).unwrap();
        assert_eq!(schema.fields(), [b, a]);
        assert_eq!(schema.position(FieldId::new(5)), Some(1));
        assert_eq!(schema.position(FieldId::new(4)), None);
        assert_eq!(Schema::new([a, b, a]), Err(DuplicateField(FieldId::new(5))));
    }
}
