//! One retriever over one dataset: build, query, judge, time.

use crate::dataset::Dataset;
use crate::error::EvalError;
use crate::metrics::{DEPTH, Quality, real};
use crate::retriever::{Footprint, Retriever};
use serde::Serialize;
use std::io::Write;
use std::time::{Duration, Instant};

/// How a run times queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunConfig {
    passes: u32,
}

impl RunConfig {
    /// A run that times `passes` passes over the queries (at least one). Quality comes from the
    /// first; latency percentiles pool every pass, so later passes see warm caches.
    #[must_use]
    pub fn with_passes(passes: u32) -> Self {
        Self {
            passes: passes.max(1),
        }
    }

    /// Timed passes over the queries.
    #[must_use]
    pub const fn passes(&self) -> u32 {
        self.passes
    }
}

impl Default for RunConfig {
    /// One pass.
    fn default() -> Self {
        Self::with_passes(1)
    }
}

/// Query latency over a run, in microseconds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[non_exhaustive]
pub struct Latency {
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
}

impl Latency {
    /// Mean latency.
    #[must_use]
    pub const fn mean_us(&self) -> f64 {
        self.mean
    }

    /// Median latency.
    #[must_use]
    pub const fn p50_us(&self) -> f64 {
        self.p50
    }

    /// 95th-percentile latency.
    #[must_use]
    pub const fn p95_us(&self) -> f64 {
        self.p95
    }

    /// 99th-percentile latency.
    #[must_use]
    pub const fn p99_us(&self) -> f64 {
        self.p99
    }

    /// Nearest-rank percentiles of `samples`.
    fn of(mut samples: Vec<Duration>) -> Self {
        samples.sort_unstable();
        let total: Duration = samples.iter().sum();
        let mean = micros(total) / real(samples.len()).max(1.0);
        let at = |percentile: usize| {
            // Nearest rank: the smallest sample with at least `percentile`% at or below it.
            let rank = samples
                .len()
                .saturating_mul(percentile)
                .div_ceil(100)
                .saturating_sub(1);
            samples.get(rank).copied().map_or(0.0, micros)
        };
        Self {
            mean,
            p50: at(50),
            p95: at(95),
            p99: at(99),
        }
    }
}

fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}

/// Everything one run measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct RunReport {
    dataset: String,
    retriever: String,
    documents: usize,
    queries: usize,
    mean_document_chars: f64,
    mean_query_chars: f64,
    quality: Quality,
    build_ms: f64,
    latency: Latency,
    footprint: Footprint,
    /// Each judged query's ranked document ordinals, best first, in query order (first pass).
    #[serde(skip)]
    rankings: Vec<Vec<u32>>,
}

impl RunReport {
    /// The dataset's name.
    #[must_use]
    pub fn dataset(&self) -> &str {
        &self.dataset
    }

    /// The retriever's name.
    #[must_use]
    pub fn retriever(&self) -> &str {
        &self.retriever
    }

    /// Documents indexed.
    #[must_use]
    pub const fn documents(&self) -> usize {
        self.documents
    }

    /// Judged queries asked.
    #[must_use]
    pub const fn queries(&self) -> usize {
        self.queries
    }

    /// Mean characters per document: how long this dataset's documents are.
    #[must_use]
    pub const fn mean_document_chars(&self) -> f64 {
        self.mean_document_chars
    }

    /// Mean characters per query.
    #[must_use]
    pub const fn mean_query_chars(&self) -> f64 {
        self.mean_query_chars
    }

    /// Mean ranking quality.
    #[must_use]
    pub const fn quality(&self) -> Quality {
        self.quality
    }

    /// Wall-clock time to index the corpus, in milliseconds.
    #[must_use]
    pub const fn build_ms(&self) -> f64 {
        self.build_ms
    }

    /// Query latency.
    #[must_use]
    pub const fn latency(&self) -> Latency {
        self.latency
    }

    /// The index's footprint after the build.
    #[must_use]
    pub const fn footprint(&self) -> Footprint {
        self.footprint
    }

    /// Writes the run in TREC format (`qid Q0 docid rank score tag`, one line per ranked
    /// document), for fusing with other runs outside this tool. Only ranks are known, so the
    /// score falls with the rank.
    ///
    /// # Errors
    ///
    /// Whatever `out` returns.
    pub fn write_trec(&self, dataset: &Dataset, out: &mut dyn Write) -> std::io::Result<()> {
        let tag = self.retriever.replace(char::is_whitespace, "_");
        let documents = dataset.documents();
        let lines = dataset
            .queries()
            .iter()
            .zip(&self.rankings)
            .flat_map(|(query, ranked)| {
                ranked
                    .iter()
                    .enumerate()
                    .filter_map(move |(index, ordinal)| {
                        let document = documents.get(usize::try_from(*ordinal).ok()?)?;
                        Some((query.id(), document.id(), index))
                    })
            });
        for (query, document, index) in lines {
            let rank = index.saturating_add(1);
            let score = DEPTH.saturating_sub(index);
            writeln!(out, "{query} Q0 {document} {rank} {score} {tag}")?;
        }
        Ok(())
    }
}

/// Indexes `dataset` with `retriever`, asks every judged query for the top 100, and reports
/// quality, latency and footprint.
///
/// # Errors
///
/// Whatever the retriever returns.
pub fn evaluate(
    dataset: &Dataset,
    retriever: &mut dyn Retriever,
    config: &RunConfig,
) -> Result<RunReport, EvalError> {
    let start = Instant::now();
    retriever.index(dataset.documents())?;
    let build = start.elapsed();

    let mut per_query = Vec::with_capacity(dataset.queries().len());
    let mut rankings = Vec::with_capacity(dataset.queries().len());
    let mut samples = Vec::new();
    for pass in 0..config.passes() {
        for query in dataset.queries() {
            let start = Instant::now();
            let ranked = retriever.search(query.text(), DEPTH)?;
            samples.push(start.elapsed());
            if pass == 0 {
                per_query.push(Quality::of_query(&ranked, query.relevant()));
                rankings.push(ranked);
            }
        }
    }

    Ok(RunReport {
        dataset: dataset.name().to_owned(),
        retriever: retriever.name(),
        documents: dataset.documents().len(),
        queries: dataset.queries().len(),
        mean_document_chars: mean_chars(
            dataset
                .documents()
                .iter()
                .map(crate::dataset::Document::text),
        ),
        mean_query_chars: mean_chars(
            dataset
                .queries()
                .iter()
                .map(crate::dataset::JudgedQuery::text),
        ),
        quality: Quality::mean(&per_query),
        build_ms: build.as_secs_f64() * 1e3,
        latency: Latency::of(samples),
        footprint: retriever.footprint(),
        rankings,
    })
}

fn mean_chars<'a>(texts: impl ExactSizeIterator<Item = &'a str>) -> f64 {
    let n = real(texts.len()).max(1.0);
    texts.map(|text| real(text.chars().count())).sum::<f64>() / n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles() {
        let samples: Vec<Duration> = (1..=100).map(Duration::from_micros).collect();
        let latency = Latency::of(samples);
        assert!((latency.p50_us() - 50.0).abs() < 1e-6);
        assert!((latency.p95_us() - 95.0).abs() < 1e-6);
        assert!((latency.p99_us() - 99.0).abs() < 1e-6);
        assert!((latency.mean_us() - 50.5).abs() < 1e-6);
    }

    #[test]
    fn no_samples_is_zero() {
        let latency = Latency::of(Vec::new());
        assert!(latency.p99_us().abs() < f64::EPSILON);
    }
}
