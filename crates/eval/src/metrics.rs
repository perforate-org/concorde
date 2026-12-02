//! Ranking-quality metrics, as BEIR and MIRACL report them (`pytrec_eval` definitions).
//!
//! - nDCG@10: graded gain `grade / log2(rank + 1)` summed over the first ten results, over the
//!   same sum for the ideal ranking of the judged documents.
//! - Recall@100: the share of relevant documents among the first hundred results.
//! - MRR@10: the reciprocal rank of the first relevant result within ten, else zero.
//!
//! Each is computed per query and averaged with equal weight per query (macro average).

use serde::Serialize;

/// Results the nDCG and MRR cutoffs look at.
pub(crate) const TOP: usize = 10;
/// Results recall looks at; also how many results a run asks each engine for.
pub(crate) const DEPTH: usize = 100;

/// Mean ranking quality over a dataset's judged queries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Quality {
    ndcg_at_10: f64,
    recall_at_100: f64,
    mrr_at_10: f64,
}

impl Quality {
    /// Mean nDCG@10.
    #[must_use]
    pub const fn ndcg_at_10(&self) -> f64 {
        self.ndcg_at_10
    }

    /// Mean Recall@100.
    #[must_use]
    pub const fn recall_at_100(&self) -> f64 {
        self.recall_at_100
    }

    /// Mean MRR@10.
    #[must_use]
    pub const fn mrr_at_10(&self) -> f64 {
        self.mrr_at_10
    }

    /// The metrics of one query: `ranked` holds result ordinals best first, `relevant` the
    /// `(ordinal, grade)` judgments with grade above zero.
    pub(crate) fn of_query(ranked: &[u32], relevant: &[(u32, u32)]) -> Self {
        let grade_of = |ordinal: u32| {
            relevant
                .iter()
                .find(|&&(judged, _)| judged == ordinal)
                .map_or(0, |&(_, grade)| grade)
        };
        let dcg: f64 = ranked
            .iter()
            .take(TOP)
            .zip(1_u32..)
            .map(|(&ordinal, rank)| gain(grade_of(ordinal), rank))
            .sum();
        let mut ideal: Vec<u32> = relevant.iter().map(|&(_, grade)| grade).collect();
        ideal.sort_unstable_by(|a, b| b.cmp(a));
        let idcg: f64 = ideal
            .iter()
            .take(TOP)
            .zip(1_u32..)
            .map(|(&grade, rank)| gain(grade, rank))
            .sum();
        let found = ranked
            .iter()
            .take(DEPTH)
            .filter(|&&ordinal| grade_of(ordinal) > 0)
            .count();
        let first = ranked
            .iter()
            .take(TOP)
            .zip(1_u32..)
            .find(|&(&ordinal, _)| grade_of(ordinal) > 0)
            .map_or(0.0, |(_, rank)| 1.0 / f64::from(rank));
        Self {
            ndcg_at_10: ratio(dcg, idcg),
            recall_at_100: ratio(real(found), real(relevant.len())),
            mrr_at_10: first,
        }
    }

    /// The per-query mean of `queries`; zero for none.
    pub(crate) fn mean(queries: &[Self]) -> Self {
        let n = real(queries.len());
        let mean = |metric: fn(&Self) -> f64| ratio(queries.iter().map(metric).sum(), n);
        Self {
            ndcg_at_10: mean(Self::ndcg_at_10),
            recall_at_100: mean(Self::recall_at_100),
            mrr_at_10: mean(Self::mrr_at_10),
        }
    }
}

/// The discounted gain of a document of `grade` at one-based `rank`.
fn gain(grade: u32, rank: u32) -> f64 {
    f64::from(grade) / (f64::from(rank) + 1.0).log2()
}

/// `numerator / denominator`, zero when the denominator is.
fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator > 0.0 {
        numerator / denominator
    } else {
        0.0
    }
}

/// A count as a real; counts past `u32::MAX` saturate, far beyond any dataset.
pub(crate) fn real(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn perfect_ranking_scores_one() {
        let q = Quality::of_query(&[3, 1, 7], &[(1, 1), (3, 2)]);
        assert!(close(q.ndcg_at_10(), 1.0));
        assert!(close(q.recall_at_100(), 1.0));
        assert!(close(q.mrr_at_10(), 1.0));
    }

    #[test]
    fn graded_ndcg_matches_hand_computation() {
        // Results: grade 1 at rank 1, grade 2 at rank 3. Ideal: 2 then 1.
        let q = Quality::of_query(&[1, 9, 3], &[(1, 1), (3, 2)]);
        let dcg = 1.0 + 2.0 / 4.0_f64.log2();
        let idcg = 2.0 + 1.0 / 3.0_f64.log2();
        assert!(close(q.ndcg_at_10(), dcg / idcg));
        assert!(close(q.mrr_at_10(), 1.0));
    }

    #[test]
    fn misses_score_zero_and_late_hits_count_for_recall_only() {
        let mut ranked: Vec<u32> = (100..111).collect();
        ranked.push(5);
        let q = Quality::of_query(&ranked, &[(5, 1), (6, 1)]);
        assert!(close(q.ndcg_at_10(), 0.0));
        assert!(close(q.mrr_at_10(), 0.0));
        assert!(close(q.recall_at_100(), 0.5));
    }

    #[test]
    fn mrr_is_the_first_relevant_rank() {
        let q = Quality::of_query(&[8, 9, 4], &[(4, 1)]);
        assert!(close(q.mrr_at_10(), 1.0 / 3.0));
    }

    #[test]
    fn mean_is_per_query_and_empty_is_zero() {
        let a = Quality::of_query(&[1], &[(1, 1)]);
        let b = Quality::of_query(&[2], &[(1, 1)]);
        let m = Quality::mean(&[a, b]);
        assert!(close(m.ndcg_at_10(), 0.5));
        assert!(close(Quality::mean(&[]).recall_at_100(), 0.0));
    }
}
