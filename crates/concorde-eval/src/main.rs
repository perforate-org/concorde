//! `concorde-eval`: evaluate the reference engine on BEIR-layout datasets.
//!
//! ```text
//! concorde-eval [--split test] [--scoring tf-sum,bm25,rank-bm25] [--k1 1.2] [--b 0.75]
//!               [--passes 1] [--json report.json] DATASET_DIR...
//! ```
//!
//! Prints a Markdown report; `--json` also writes the full report as JSON. Each dataset is
//! evaluated once per scoring, with the dependency-free `simple` analyzer:
//!
//! - `tf-sum`: Gleaph's current `1 + tf` per matched term;
//! - `bm25`: BM25 with length normalization baked into a byte per posting at index time;
//! - `rank-bm25`: `concorde-rank`'s BM25, normalizing at query time from a norm byte per
//!   document.

use concorde_eval::{
    Bm25, ConcordeIndex, Dataset, EvalError, RankIndex, Report, Retriever, RunConfig,
    SimpleAnalyzer, TfSum, evaluate,
};
use concorde_rank::{B, Bm25Params, K1};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: concorde-eval [--split NAME] [--scoring tf-sum,bm25,rank-bm25] [--k1 X] [--b X] [--passes N] [--json PATH] DATASET_DIR...";

/// A scoring named on the command line.
#[derive(Debug, Clone, Copy)]
enum ScoringChoice {
    TfSum,
    Bm25,
    RankBm25,
}

#[derive(Debug)]
struct Args {
    split: String,
    scorings: Vec<ScoringChoice>,
    k1: f64,
    b: f64,
    passes: u32,
    json: Option<PathBuf>,
    datasets: Vec<PathBuf>,
}

fn parse(mut raw: impl Iterator<Item = String>) -> Result<Args, String> {
    let defaults = Bm25::default();
    let mut args = Args {
        split: "test".to_owned(),
        scorings: vec![
            ScoringChoice::TfSum,
            ScoringChoice::Bm25,
            ScoringChoice::RankBm25,
        ],
        k1: defaults.k1(),
        b: defaults.b(),
        passes: 1,
        json: None,
        datasets: Vec::new(),
    };
    while let Some(arg) = raw.next() {
        let mut value = || raw.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--split" => args.split = value()?,
            "--scoring" => args.scorings = scorings(&value()?)?,
            "--k1" => args.k1 = number(&value()?)?,
            "--b" => args.b = number(&value()?)?,
            "--passes" => args.passes = number(&value()?)?,
            "--json" => args.json = Some(PathBuf::from(value()?)),
            "-h" | "--help" => return Err(USAGE.to_owned()),
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}\n{USAGE}")),
            _ => args.datasets.push(PathBuf::from(arg)),
        }
    }
    if args.datasets.is_empty() {
        return Err(USAGE.to_owned());
    }
    Ok(args)
}

fn scorings(list: &str) -> Result<Vec<ScoringChoice>, String> {
    list.split(',')
        .map(|name| match name.trim() {
            "tf-sum" => Ok(ScoringChoice::TfSum),
            "bm25" => Ok(ScoringChoice::Bm25),
            "rank-bm25" => Ok(ScoringChoice::RankBm25),
            other => Err(format!(
                "unknown scoring {other:?} (tf-sum, bm25, rank-bm25)"
            )),
        })
        .collect()
}

fn number<T: core::str::FromStr>(text: &str) -> Result<T, String> {
    text.parse()
        .map_err(|_| format!("{text:?} is not a number"))
}

fn run(args: &Args) -> Result<Report, EvalError> {
    let config = RunConfig::with_passes(args.passes);
    let mut report = Report::new();
    for dir in &args.datasets {
        let dataset = Dataset::load_beir(dir, &args.split)?;
        for scoring in &args.scorings {
            let mut engine: Box<dyn Retriever> = match scoring {
                ScoringChoice::TfSum => {
                    Box::new(ConcordeIndex::new(SimpleAnalyzer::new(), TfSum::new()))
                }
                ScoringChoice::Bm25 => Box::new(ConcordeIndex::new(
                    SimpleAnalyzer::new(),
                    Bm25::new(args.k1, args.b),
                )),
                ScoringChoice::RankBm25 => Box::new(RankIndex::new(
                    SimpleAnalyzer::new(),
                    rank_params(args.k1, args.b)?,
                )),
            };
            report.push(evaluate(&dataset, engine.as_mut(), &config)?);
        }
    }
    Ok(report)
}

/// `concorde-rank` parameters in thousandths from the command line's reals.
fn rank_params(k1: f64, b: f64) -> Result<Bm25Params, EvalError> {
    let b = B::from_thousandths(thousandths(b))
        .ok_or_else(|| EvalError::Engine(format!("b = {b} is outside 0..=1")))?;
    Ok(Bm25Params::new(K1::from_thousandths(thousandths(k1)), b))
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_arithmetic,
    reason = "a float-to-int `as` saturates and maps NaN to zero, which is the intent"
)]
fn thousandths(x: f64) -> u32 {
    (x * 1000.0).round() as u32
}

fn main() -> ExitCode {
    let args = match parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let outcome = run(&args).and_then(|report| {
        if let Some(path) = &args.json {
            std::fs::write(path, report.to_json()?).map_err(|source| EvalError::Io {
                path: path.clone(),
                source,
            })?;
        }
        Ok(report)
    });
    match outcome {
        Ok(report) => {
            print!("{}", report.to_markdown());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("concorde-eval: {error}");
            ExitCode::FAILURE
        }
    }
}
