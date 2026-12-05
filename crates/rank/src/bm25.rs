//! BM25 in fixed point.
//!
//! A posting of term `t` with frequency `tf` in a document of length `dl` contributes
//!
//! ```text
//! idf(t) · (k1 + 1) · tf / (tf + k1 · (1 − b + b · dl / avgdl))
//! idf(t) = ln(1 + (N − df + 0.5) / (df + 0.5)) = ln((2N + 2) / (2df + 1))
//! ```
//!
//! with `N` documents of average length `avgdl`, `df` of them containing `t` (Lucene's BM25,
//! whose idf never goes negative). Scores are integers in units of `1 / SCORE_SCALE`, so the
//! top-k driver sums them exactly and the crate stays free of floating point.
//!
//! Per query, [`Bm25`] computes the length factor `k1 · (1 − b + b · dl / avgdl)` once for each
//! of the 256 [`FieldNorm`]s, and each term's weight `idf · (k1 + 1)` once; a posting then costs
//! one table lookup and one division. Every step rounds down and is monotone in `tf` (up) and in
//! the norm (down), so the contribution computed for a block's [`Impact`](crate::Impact) bounds
//! every posting in the block: pruning with it loses no hit.

use crate::impact::Impacts;
use crate::norm::{FieldNorm, Norms};
use crate::stats::CollectionStats;
use concorde_index::{Posting, Scorer};

/// Fraction bits of every fixed-point quantity, scores included.
const FRACTION_BITS: u32 = 16;

/// A score of 1.0: scores are BM25 values multiplied by this and rounded down.
pub const SCORE_SCALE: u32 = 1 << FRACTION_BITS;

/// The denominator of [`K1`] and [`B`].
const THOUSAND: u32 = 1000;

/// `ln 2` with [`FRACTION_BITS`] fraction bits.
const LN_2: u64 = 45_426;

/// BM25's term-frequency saturation `k1`, in thousandths: how quickly repeated occurrences stop
/// adding to a score. 0 ignores tf; larger values let it count longer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct K1(u32);

impl K1 {
    /// `k1 = thousandths / 1000`.
    #[must_use]
    pub const fn from_thousandths(thousandths: u32) -> Self {
        Self(thousandths)
    }

    /// `k1 · 1000`.
    #[must_use]
    pub const fn thousandths(self) -> u32 {
        self.0
    }
}

/// BM25's length normalization `b`, in thousandths of the range `0 ..= 1`: 0 ignores document
/// length, 1 divides fully by length relative to the average.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct B(u32);

impl B {
    /// `b = thousandths / 1000`, or `None` above 1.
    #[must_use]
    pub const fn from_thousandths(thousandths: u32) -> Option<Self> {
        if thousandths > THOUSAND {
            None
        } else {
            Some(Self(thousandths))
        }
    }

    /// `b · 1000`.
    #[must_use]
    pub const fn thousandths(self) -> u32 {
        self.0
    }
}

/// BM25's two free parameters. The default is `k1 = 1.2`, `b = 0.75`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bm25Params {
    k1: K1,
    b: B,
}

impl Bm25Params {
    /// Parameters `k1` and `b`.
    #[must_use]
    pub const fn new(k1: K1, b: B) -> Self {
        Self { k1, b }
    }

    /// The term-frequency saturation.
    #[must_use]
    pub const fn k1(self) -> K1 {
        self.k1
    }

    /// The length normalization.
    #[must_use]
    pub const fn b(self) -> B {
        self.b
    }
}

impl Default for Bm25Params {
    fn default() -> Self {
        Self {
            k1: K1(1200),
            b: B(750),
        }
    }
}

/// BM25 for one query over one field: the parameters and collection statistics, with the
/// per-norm length factors computed once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bm25 {
    k1: K1,
    docs: u64,
    /// `k1 · (1 − b + b · dl / avgdl)` for each norm byte, fixed point.
    length_factors: [u32; 256],
}

/// A query term's BM25 weight, `idf · (k1 + 1)`, from [`Bm25::weight`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TermWeight(u32);

impl TermWeight {
    /// The weight times `numerator / denominator`, rounded down; a zero `denominator` gives a
    /// zero weight. A query term standing for a term near the one asked for (a misspelling of
    /// it, say) counts for less than the term itself.
    #[must_use]
    pub fn scaled(self, numerator: u32, denominator: u32) -> Self {
        let scaled = u64::from(self.0)
            .saturating_mul(u64::from(numerator))
            .checked_div(u64::from(denominator))
            .unwrap_or(0);
        Self(u32::try_from(scaled).unwrap_or(u32::MAX))
    }
}

impl Bm25 {
    /// BM25 with `params` over a field with statistics `stats`.
    #[must_use]
    pub fn new(params: Bm25Params, stats: CollectionStats) -> Self {
        let avg_len = average_len(stats);
        let line = Line::new(params, avg_len);
        Self {
            k1: params.k1,
            docs: stats.docs(),
            length_factors: core::array::from_fn(|byte| {
                let norm = u8::try_from(byte).map_or(FieldNorm::LONGEST, FieldNorm::from_byte);
                line.as_ref()
                    .and_then(|line| line.at(norm.len()))
                    .unwrap_or_else(|| length_factor(params, avg_len, norm))
            }),
        }
    }

    /// The scorer of a term that `df` documents contain, reading document norms from `norms`
    /// and block bounds from the term's `impacts`.
    #[must_use]
    pub fn term<'a>(&'a self, df: u64, norms: Norms<'a>, impacts: Impacts<'a>) -> Bm25Term<'a> {
        self.scorer(self.weight(df), norms, impacts)
    }

    /// The weight of a term that `df` documents contain: what [`Self::scorer`] needs of `df`.
    /// A query over several segments computes it once per term.
    #[must_use]
    pub fn weight(&self, df: u64) -> TermWeight {
        let weight = u64::from(self.k1.0)
            .saturating_add(u64::from(THOUSAND))
            .saturating_mul(self.idf(df))
            .checked_div(u64::from(THOUSAND))
            .unwrap_or(0);
        TermWeight(u32::try_from(weight).unwrap_or(u32::MAX))
    }

    /// The scorer of a term of `weight`, reading document norms from `norms` and block bounds
    /// from the term's `impacts`.
    #[must_use]
    pub const fn scorer<'a>(
        &'a self,
        weight: TermWeight,
        norms: Norms<'a>,
        impacts: Impacts<'a>,
    ) -> Bm25Term<'a> {
        Bm25Term {
            weight: weight.0,
            length_factors: &self.length_factors,
            norms,
            impacts,
        }
    }

    /// `ln((2N + 2) / (2df + 1))`, fixed point. A `df` above `N` (statistics lagging the
    /// postings) counts as `N`.
    fn idf(&self, df: u64) -> u64 {
        let df = df.min(self.docs);
        let total = self.docs.saturating_mul(2).saturating_add(2);
        let containing = df.saturating_mul(2).saturating_add(1);
        log2(total)
            .saturating_sub(log2(containing))
            .saturating_mul(LN_2)
            >> FRACTION_BITS
    }
}

/// The average document length, fixed point and at least one unit: an empty field normalizes
/// as if its (empty) documents were all average.
fn average_len(stats: CollectionStats) -> u128 {
    if stats.docs() == 0 {
        return u128::from(SCORE_SCALE);
    }
    (u128::from(stats.total_len()) << FRACTION_BITS)
        .checked_div(u128::from(stats.docs()))
        .unwrap_or(0)
        .max(1)
}

/// `k1 · (1 − b + b · dl / avgdl)` for documents of `norm`, fixed point, saturating.
///
/// With `k1` and `b` in thousandths and `avgdl` fixed point, this is
/// `k1 · ((1000 − b) · avgdl + b · dl · SCALE) · SCALE / (1000² · avgdl)`, in 128 bits:
/// [`Line`] computes the table in 64 and falls back here only where that overflows.
fn length_factor(params: Bm25Params, avg_len: u128, norm: FieldNorm) -> u32 {
    let b = u128::from(params.b.0);
    let kept = u128::from(THOUSAND)
        .saturating_sub(b)
        .saturating_mul(avg_len);
    let scaled = b
        .saturating_mul(u128::from(norm.len()))
        .saturating_mul(u128::from(SCORE_SCALE));
    let numerator = u128::from(params.k1.0)
        .saturating_mul(kept.saturating_add(scaled))
        .saturating_mul(u128::from(SCORE_SCALE));
    let denominator = u128::from(THOUSAND)
        .saturating_mul(u128::from(THOUSAND))
        .saturating_mul(avg_len);
    u32::try_from(numerator.checked_div(denominator).unwrap_or(0)).unwrap_or(u32::MAX)
}

/// [`length_factor`] as `(A + B · dl) / D` with both terms divided by `D` once, so that each
/// norm costs 64-bit arithmetic: `⌊(A + B·dl) / D⌋ = A/D + (B/D)·dl + ⌊(A%D + (B%D)·dl) / D⌋`.
/// A 128-bit division is a long software routine in wasm, and the table has 256 entries.
struct Line {
    whole: u64,
    whole_rest: u64,
    slope: u64,
    slope_rest: u64,
    divisor: u64,
}

impl Line {
    /// `A = k1 · (1000 − b) · avgdl · SCALE`, `B = k1 · b · SCALE²` and `D = 1000² · avgdl`, or
    /// `None` when a quotient or the divisor does not fit 64 bits.
    fn new(params: Bm25Params, avg_len: u128) -> Option<Self> {
        let k1 = u128::from(params.k1.0).saturating_mul(u128::from(SCORE_SCALE));
        let b = u128::from(params.b.0);
        let constant = u128::from(THOUSAND)
            .saturating_sub(b)
            .saturating_mul(avg_len)
            .saturating_mul(k1);
        let per_len = b.saturating_mul(u128::from(SCORE_SCALE)).saturating_mul(k1);
        let divisor = u128::from(THOUSAND)
            .saturating_mul(u128::from(THOUSAND))
            .saturating_mul(avg_len);
        let split = |value: u128| {
            let quotient = u64::try_from(value.checked_div(divisor)?).ok()?;
            let rest = u64::try_from(value.checked_rem(divisor)?).ok()?;
            Some((quotient, rest))
        };
        let (whole, whole_rest) = split(constant)?;
        let (slope, slope_rest) = split(per_len)?;
        Some(Self {
            whole,
            whole_rest,
            slope,
            slope_rest,
            divisor: u64::try_from(divisor).ok()?,
        })
    }

    /// The factor for documents of `len`, or `None` when an intermediate overflows 64 bits
    /// (the caller then computes it in 128).
    fn at(&self, len: u32) -> Option<u32> {
        let len = u64::from(len);
        let whole = self.slope.checked_mul(len)?.checked_add(self.whole)?;
        if whole > u64::from(u32::MAX) {
            return Some(u32::MAX);
        }
        let rest = self
            .slope_rest
            .checked_mul(len)?
            .checked_add(self.whole_rest)?;
        let factor = whole.checked_add(rest.checked_div(self.divisor)?)?;
        Some(u32::try_from(factor).unwrap_or(u32::MAX))
    }
}

/// `log2(x)`, fixed point and rounded down; 0 for `x = 0`.
///
/// The integer part is the position of the top bit. The fraction comes one bit at a time from
/// the mantissa `m` in `[1, 2)`: squaring doubles its logarithm, so the next bit is set exactly
/// when `m²` reaches 2, which is then halved back into range.
fn log2(x: u64) -> u64 {
    /// The mantissa's fraction bits.
    const ONE_SHIFT: u32 = 63;
    let Some(int) = (u64::BITS - 1).checked_sub(x.leading_zeros()) else {
        return 0;
    };
    let two = 2u128 << ONE_SHIFT;
    let mut mantissa = u128::from(x) << ONE_SHIFT.saturating_sub(int);
    let mut fraction = 0u64;
    for bit in (0..FRACTION_BITS).rev() {
        mantissa = mantissa.saturating_mul(mantissa) >> ONE_SHIFT;
        if mantissa >= two {
            mantissa >>= 1;
            fraction = fraction.saturating_add(1 << bit);
        }
    }
    (u64::from(int) << FRACTION_BITS).saturating_add(fraction)
}

/// The BM25 scorer of one query term, for the top-k driver.
#[derive(Clone, Debug)]
pub struct Bm25Term<'a> {
    weight: u32,
    length_factors: &'a [u32; 256],
    norms: Norms<'a>,
    impacts: Impacts<'a>,
}

impl Bm25Term<'_> {
    /// The contribution of frequency `tf` in a document of norm `norm`.
    fn part(&self, tf: u8, norm: FieldNorm) -> u32 {
        let tf = u64::from(tf) << FRACTION_BITS;
        let factor = u64::from(
            self.length_factors
                .get(usize::from(norm.to_byte()))
                .copied()
                .unwrap_or(u32::MAX),
        );
        let part = u64::from(self.weight)
            .saturating_mul(tf)
            .checked_div(tf.saturating_add(factor))
            .unwrap_or(0);
        u32::try_from(part).unwrap_or(u32::MAX)
    }
}

impl Scorer for Bm25Term<'_> {
    #[inline]
    fn score(&self, posting: Posting) -> u32 {
        self.part(posting.tf(), self.norms.get(posting.docid()))
    }

    #[inline]
    fn block_bound(&mut self, block: usize) -> u32 {
        self.impacts.get(block).map_or(u32::MAX, |impact| {
            self.part(impact.max_tf(), impact.min_norm())
        })
    }

    /// The weight, `idf · (k1 + 1)`: the contribution a posting approaches as its tf grows, as
    /// a part is `weight · tf / (tf + factor)`, never more.
    #[inline]
    fn list_bound(&self) -> u32 {
        self.weight
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scaled_weight_rounds_down_and_saturates() {
        assert_eq!(TermWeight(1000).scaled(2, 3), TermWeight(666));
        assert_eq!(TermWeight(1000).scaled(1, 1), TermWeight(1000));
        assert_eq!(TermWeight(1000).scaled(1, 0), TermWeight(0));
        assert_eq!(TermWeight(u32::MAX).scaled(2, 1), TermWeight(u32::MAX));
    }

    /// The first norm whose fast factor differs from [`length_factor`].
    fn line_mismatch(params: Bm25Params, avg_len: u128) -> Option<FieldNorm> {
        let line = Line::new(params, avg_len)?;
        (0..=u8::MAX).map(FieldNorm::from_byte).find(|&norm| {
            line.at(norm.len())
                .is_some_and(|fast| fast != length_factor(params, avg_len, norm))
        })
    }

    proptest::proptest! {
        #[test]
        fn the_line_matches_on_any_statistics(
            k1 in 0..5000u32,
            b in 0..=1000u32,
            avg_len in 1..(1u128 << 40),
        ) {
            let params = Bm25Params::new(K1(k1), B(b));
            proptest::prop_assert_eq!(line_mismatch(params, avg_len), None);
        }
    }

    #[test]
    fn the_line_matches_the_direct_length_factor() {
        let avg_lens = [
            1,
            2,
            3,
            1 << 16,
            100 << 16,
            (3 << 16) + 12_345,
            1 << 40,
            u128::from(u64::MAX),
        ];
        for (k1, b) in [(0, 0), (1200, 750), (2000, 1000), (u32::MAX, 1000), (1, 1)] {
            let params = Bm25Params::new(K1(k1), B(b));
            for avg_len in avg_lens {
                assert_eq!(
                    line_mismatch(params, avg_len),
                    None,
                    "k1 {k1} b {b} avg {avg_len}"
                );
            }
        }
        // Typical statistics fall back to 128 bits only for a few lengths near saturation.
        let line = Line::new(Bm25Params::default(), 100 << FRACTION_BITS);
        let fast = (0..=u8::MAX)
            .filter_map(|byte| line.as_ref()?.at(FieldNorm::from_byte(byte).len()))
            .count();
        assert!(fast >= 248, "{fast}");
    }

    #[test]
    fn log2_is_exact_on_powers_and_rounds_down_between() {
        assert_eq!(log2(0), 0);
        assert_eq!(log2(1), 0);
        assert_eq!(log2(2), 1 << FRACTION_BITS);
        assert_eq!(log2(1 << 40), 40 << FRACTION_BITS);
        assert_eq!(log2(u64::MAX), (64 << FRACTION_BITS) - 1);
        // log2(3) = 1.584962500721156: 1.58496093... is its 16-bit floor.
        assert_eq!(log2(3), (1 << FRACTION_BITS) + 38_336);
    }

    #[test]
    fn parameters_are_checked() {
        assert_eq!(B::from_thousandths(1001), None);
        assert_eq!(B::from_thousandths(1000).map(B::thousandths), Some(1000));
        let params = Bm25Params::default();
        assert_eq!(params.k1().thousandths(), 1200);
        assert_eq!(params.b().thousandths(), 750);
        assert_eq!(Bm25Params::new(K1::from_thousandths(0), B(0)).k1(), K1(0));
    }

    #[test]
    fn idf_falls_with_document_frequency() {
        let bm25 = Bm25::new(Bm25Params::default(), CollectionStats::new(1000, 10_000));
        // ln(2002 / 3) = 6.503..., ln(2002 / 2001) = 0.0005, and a df past N counts as N.
        assert_eq!(bm25.idf(1) >> FRACTION_BITS, 6);
        assert!(bm25.idf(1000) < 64);
        assert_eq!(bm25.idf(5000), bm25.idf(1000));
        assert!(bm25.idf(10) > bm25.idf(11));
    }

    #[test]
    fn empty_fields_still_score() {
        let bm25 = Bm25::new(Bm25Params::default(), CollectionStats::default());
        let impacts = Impacts::new(&[]).unwrap();
        let mut term = bm25.term(0, Norms::new(&[0]), impacts);
        assert!(term.score(Posting::new(0, 1)) > 0);
        assert_eq!(term.block_bound(0), u32::MAX);
        assert_eq!(term.score(Posting::new(0, 0)), 0);
    }
}
