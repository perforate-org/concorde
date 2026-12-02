//! A set of runs, rendered for people (Markdown) and for tools (JSON).

use crate::error::EvalError;
use crate::metrics::real;
use crate::run::RunReport;
use serde::Serialize;
use std::fmt::Write as _;

/// Runs of one or more retrievers over one or more datasets.
#[derive(Debug, Clone, Default, Serialize)]
#[non_exhaustive]
pub struct Report {
    runs: Vec<RunReport>,
}

impl Report {
    /// An empty report.
    #[must_use]
    pub const fn new() -> Self {
        Self { runs: Vec::new() }
    }

    /// Adds a run.
    pub fn push(&mut self, run: RunReport) {
        self.runs.push(run);
    }

    /// Every run, in the order added.
    #[must_use]
    pub fn runs(&self) -> &[RunReport] {
        &self.runs
    }

    /// The report as pretty JSON.
    ///
    /// # Errors
    ///
    /// [`EvalError::Engine`] if serialization fails, which plain numbers and strings never do.
    pub fn to_json(&self) -> Result<String, EvalError> {
        serde_json::to_string_pretty(self).map_err(|error| EvalError::Engine(error.to_string()))
    }

    /// The report as Markdown: one table per dataset, then each retriever's mean and worst
    /// nDCG@10 across datasets, the number that matters when no workload is assumed.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        for dataset in self.datasets() {
            let runs: Vec<&RunReport> = self
                .runs
                .iter()
                .filter(|run| run.dataset() == dataset)
                .collect();
            let Some(first) = runs.first() else { continue };
            let _ = writeln!(
                out,
                "### {dataset}\n\n{} documents (mean {:.0} chars), {} queries (mean {:.0} chars)\n",
                first.documents(),
                first.mean_document_chars(),
                first.queries(),
                first.mean_query_chars(),
            );
            out.push_str(
                "| retriever | nDCG@10 | R@100 | MRR@10 | p50 µs | p95 µs | p99 µs | build ms | index bytes | bytes/posting |\n\
                 |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
            );
            for run in runs {
                let (quality, latency, footprint) = (run.quality(), run.latency(), run.footprint());
                let per_posting = ratio(footprint.total_bytes(), footprint.postings());
                let _ = writeln!(
                    out,
                    "| {} | {:.4} | {:.4} | {:.4} | {:.1} | {:.1} | {:.1} | {:.0} | {} | {per_posting:.2} |",
                    run.retriever(),
                    quality.ndcg_at_10(),
                    quality.recall_at_100(),
                    quality.mrr_at_10(),
                    latency.p50_us(),
                    latency.p95_us(),
                    latency.p99_us(),
                    run.build_ms(),
                    footprint.total_bytes(),
                );
            }
            out.push('\n');
        }
        self.push_summary(&mut out);
        out
    }

    fn push_summary(&self, out: &mut String) {
        out.push_str(
            "### Across datasets\n\n| retriever | datasets | mean nDCG@10 | worst nDCG@10 |\n|---|---:|---:|---:|\n",
        );
        for retriever in self.retrievers() {
            let scores: Vec<f64> = self
                .runs
                .iter()
                .filter(|run| run.retriever() == retriever)
                .map(|run| run.quality().ndcg_at_10())
                .collect();
            let mean = scores.iter().sum::<f64>() / real(scores.len()).max(1.0);
            let worst = scores.iter().copied().fold(f64::INFINITY, f64::min);
            let _ = writeln!(
                out,
                "| {retriever} | {} | {mean:.4} | {worst:.4} |",
                scores.len()
            );
        }
    }

    /// Dataset names in first-seen order.
    fn datasets(&self) -> Vec<&str> {
        first_seen(self.runs.iter().map(RunReport::dataset))
    }

    /// Retriever names in first-seen order.
    fn retrievers(&self) -> Vec<&str> {
        first_seen(self.runs.iter().map(RunReport::retriever))
    }
}

fn first_seen<'a>(names: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut out: Vec<&str> = Vec::new();
    for name in names {
        if !out.contains(&name) {
            out.push(name);
        }
    }
    out
}

/// `bytes / postings` as a real, zero for no postings.
fn ratio(bytes: u64, postings: u64) -> f64 {
    let real64 = |n: u64| real(usize::try_from(n).unwrap_or(usize::MAX));
    if postings == 0 {
        0.0
    } else {
        real64(bytes) / real64(postings)
    }
}
