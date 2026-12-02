//! Scorings for [`ConcordeIndex`](crate::ConcordeIndex): how term statistics become the integer
//! contributions the `concorde-index` top-k driver sums.
//!
//! The driver's model fixes the shape. Each posting stores one byte; at query time a term brings
//! a constant `weight` and a 256-entry table mapping the stored byte to a part, and a posting
//! contributes `weight + table[byte]`. A scoring therefore splits into what is known per posting
//! at index time ([`Scoring::posting_value`]) and what is known per term at query time
//! ([`Scoring::term_plan`]). Block-max bounds follow from the table as long as it does not
//! decrease, which both scorings here guarantee.

use concorde_index::TfParts;

/// Corpus-wide statistics a scoring may use. The default is the empty corpus.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CollectionStats {
    documents: u32,
    total_length: u64,
}

impl CollectionStats {
    /// The statistics of a corpus whose documents are `lengths` analyzer units long. Counts
    /// saturate.
    #[must_use]
    pub fn of_lengths(lengths: &[u32]) -> Self {
        Self {
            documents: u32::try_from(lengths.len()).unwrap_or(u32::MAX),
            total_length: lengths.iter().fold(0_u64, |total, &length| {
                total.saturating_add(u64::from(length))
            }),
        }
    }

    /// Documents in the corpus.
    #[must_use]
    pub const fn documents(&self) -> u32 {
        self.documents
    }

    /// Mean document length in analyzer units; zero for the empty corpus.
    #[must_use]
    pub fn mean_length(&self) -> f64 {
        // Lengths past 2^53 units lose precision, far beyond any corpus held in memory.
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "u64 has no lossless conversion to f64; see above"
        )]
        let total = self.total_length as f64;
        if self.documents == 0 {
            0.0
        } else {
            total / f64::from(self.documents)
        }
    }
}

/// What one query term contributes: a constant `weight` per matching posting plus `parts`'
/// entry for the posting's stored byte.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TermPlan {
    weight: u32,
    parts: TfParts,
}

impl TermPlan {
    /// A plan adding `weight` plus `parts`' entry per posting. `parts` must not decrease, or
    /// block-max pruning loses results.
    #[must_use]
    pub const fn new(weight: u32, parts: TfParts) -> Self {
        Self { weight, parts }
    }

    /// The constant per matching posting.
    #[must_use]
    pub const fn weight(&self) -> u32 {
        self.weight
    }

    /// The stored byte → part table.
    #[must_use]
    pub const fn parts(&self) -> &TfParts {
        &self.parts
    }

    /// The largest contribution a posting storing `value` can make.
    #[must_use]
    pub fn bound(&self, value: u8) -> u32 {
        self.weight.saturating_add(self.parts.part(value))
    }
}

/// A ranking function in the driver's additive integer model.
pub trait Scoring {
    /// A short name for reports, with any parameters.
    fn name(&self) -> String;

    /// The byte stored for a posting of a term occurring `tf` times in a document of `length`
    /// units.
    fn posting_value(&self, tf: u32, length: u32, stats: &CollectionStats) -> u8;

    /// The plan for a query term found in `document_frequency` documents.
    fn term_plan(&self, document_frequency: u32, stats: &CollectionStats) -> TermPlan;
}

/// The scoring Gleaph's text index ships today: a matching posting scores `1 + tf` (tf capped at
/// 255), summed over the query's terms. No IDF, no length normalization.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct TfSum;

impl TfSum {
    /// The scoring.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Scoring for TfSum {
    fn name(&self) -> String {
        "tf-sum".to_owned()
    }

    fn posting_value(&self, tf: u32, _length: u32, _stats: &CollectionStats) -> u8 {
        u8::try_from(tf).unwrap_or(u8::MAX)
    }

    fn term_plan(&self, _document_frequency: u32, _stats: &CollectionStats) -> TermPlan {
        TermPlan::new(1, TfParts::new(core::array::from_fn(saturating_u32)))
    }
}

/// Okapi BM25 (Lucene's non-negative IDF) as quantized impacts.
///
/// The tf component `tf·(k1+1) / (tf + k1·(1 − b + b·len/avglen))` lies in `(0, k1+1)` and
/// depends only on the posting, so it is quantized to a byte at index time, rounded up so every
/// match stores at least 1. At query time the term's IDF scales the byte back:
/// `part(q) = round(SCALE · idf · q/255 · (k1+1))`. The quantization error is at most one 255th
/// of the largest tf component per term; the harness measures what it costs in ranking quality.
///
/// The index-time component needs the corpus mean length, which a batch build knows exactly and
/// a live index only approximates until it rebuilds a segment.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Bm25 {
    k1: f64,
    b: f64,
}

impl Bm25 {
    /// Integer units per unit of BM25 score: three decimal digits survive the integer sum.
    const SCALE: f64 = 1000.0;

    /// BM25 with saturation `k1` (≥ 0) and length normalization `b` (0..=1); out-of-range values
    /// are clamped.
    #[must_use]
    pub const fn new(k1: f64, b: f64) -> Self {
        Self {
            k1: k1.max(0.0),
            b: b.clamp(0.0, 1.0),
        }
    }

    /// The saturation parameter.
    #[must_use]
    pub const fn k1(&self) -> f64 {
        self.k1
    }

    /// The length-normalization parameter.
    #[must_use]
    pub const fn b(&self) -> f64 {
        self.b
    }
}

impl Default for Bm25 {
    /// The common defaults, `k1 = 1.2`, `b = 0.75`.
    fn default() -> Self {
        Self::new(1.2, 0.75)
    }
}

impl Scoring for Bm25 {
    fn name(&self) -> String {
        format!("bm25(k1={},b={})", self.k1, self.b)
    }

    fn posting_value(&self, tf: u32, length: u32, stats: &CollectionStats) -> u8 {
        let tf = f64::from(tf);
        let mean = stats.mean_length();
        let relative = if mean > 0.0 {
            f64::from(length) / mean
        } else {
            1.0
        };
        let norm = self.k1 * self.b.mul_add(relative, 1.0 - self.b);
        let ceiling = self.k1 + 1.0;
        let component = tf * ceiling / (tf + norm);
        let byte = (component / ceiling * 255.0).ceil().clamp(1.0, 255.0);
        u8::try_from(saturating_from_real(byte)).unwrap_or(u8::MAX)
    }

    fn term_plan(&self, document_frequency: u32, stats: &CollectionStats) -> TermPlan {
        let n = f64::from(stats.documents);
        let df = f64::from(document_frequency.min(stats.documents));
        let idf = ((n - df + 0.5) / (df + 0.5)).ln_1p();
        let unit = Self::SCALE * idf * (self.k1 + 1.0) / 255.0;
        let parts = core::array::from_fn(|byte| {
            saturating_from_real((unit * f64::from(saturating_u32(byte))).round())
        });
        TermPlan::new(0, TfParts::new(parts))
    }
}

fn saturating_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// `x` rounded toward zero into `u32`, saturating at both ends (NaN is zero).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a float-to-int `as` saturates and maps NaN to zero, which is the intent"
)]
pub(crate) const fn saturating_from_real(x: f64) -> u32 {
    x as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> CollectionStats {
        CollectionStats::of_lengths(&[100; 1000])
    }

    #[test]
    fn tf_sum_is_one_plus_tf() {
        let plan = TfSum.term_plan(5, &stats());
        assert_eq!(plan.bound(TfSum.posting_value(3, 10, &stats())), 4);
        assert_eq!(TfSum.posting_value(1000, 10, &stats()), 255);
    }

    #[test]
    fn bm25_bytes_grow_with_tf_and_shrink_with_length() {
        let bm25 = Bm25::default();
        let short = bm25.posting_value(2, 50, &stats());
        assert!(bm25.posting_value(1, 50, &stats()) < short);
        assert!(bm25.posting_value(2, 400, &stats()) < short);
        assert!(bm25.posting_value(1, 1_000_000, &stats()) >= 1);
    }

    #[test]
    fn bm25_rare_terms_weigh_more_and_parts_never_decrease() {
        let bm25 = Bm25::default();
        let rare = bm25.term_plan(3, &stats());
        let common = bm25.term_plan(900, &stats());
        assert!(rare.bound(255) > common.bound(255));
        assert_eq!(rare.bound(0), 0);
        assert!((1..=255_u8).all(|b| rare.parts().part(b - 1) <= rare.parts().part(b)));
    }

    #[test]
    fn bm25_matches_the_float_formula_within_quantization() {
        let bm25 = Bm25::default();
        let (tf, len, df) = (3_u32, 80_u32, 20_u32);
        let byte = bm25.posting_value(tf, len, &stats());
        let got = f64::from(bm25.term_plan(df, &stats()).bound(byte)) / 1000.0;
        let idf = ((1000.0 - 20.0 + 0.5) / 20.5_f64).ln_1p();
        let norm = 1.2 * 0.75_f64.mul_add(0.8, 0.25);
        let want = idf * 3.0 * 2.2 / (3.0 + norm);
        assert!(
            (got - want).abs() <= idf * 2.2 / 255.0 + 1e-3,
            "{got} vs {want}"
        );
    }
}
