//! The harness end to end: dataset loading, and the reference engine against an exhaustive
//! model of the same scoring.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::as_conversions,
    reason = "test helpers over small known inputs; a broken helper should fail the test"
)]

use concorde_eval::{
    Analyzer, Bm25, CollectionStats, ConcordeIndex, Dataset, Document, EvalError, RankIndex,
    Report, Retriever, RunConfig, Scoring, SimpleAnalyzer, TfSum, evaluate,
};
use concorde_index::{Posting, Scorer};
use concorde_rank::{
    B, Bm25 as RankBm25, Bm25Params, CollectionStats as RankStats, FieldNorm, ImpactsBuf, K1, Norms,
};
use proptest::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;

fn mini() -> PathBuf {
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/mini"))
}

#[test]
fn loads_only_judged_queries_and_known_documents() {
    let dataset = Dataset::load_beir(mini(), "test").unwrap();
    assert_eq!(dataset.name(), "mini");
    assert_eq!(dataset.documents().len(), 10);
    assert_eq!(
        dataset.documents()[0].text().lines().next(),
        Some("Rust ownership")
    );
    // q6 has no judgments; q5's second judgment names a document outside the corpus; q2's
    // grade-0 judgment is not relevant.
    let ids: Vec<&str> = dataset
        .queries()
        .iter()
        .map(concorde_eval::JudgedQuery::id)
        .collect();
    assert_eq!(ids, ["q1", "q2", "q3", "q4", "q5"]);
    assert_eq!(dataset.queries()[1].relevant(), [(3, 2), (6, 1)]);
    assert_eq!(dataset.queries()[4].relevant(), [(7, 1)]);
}

#[test]
fn a_missing_split_is_an_io_error_and_a_bad_line_names_its_place() {
    assert!(matches!(
        Dataset::load_beir(mini(), "dev"),
        Err(EvalError::Io { .. })
    ));

    let dir = std::env::temp_dir().join(format!("concorde-eval-bad-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("qrels")).unwrap();
    std::fs::write(
        dir.join("corpus.jsonl"),
        "{\"_id\": \"d\", \"text\": \"x\"}\nnot json\n",
    )
    .unwrap();
    std::fs::write(dir.join("queries.jsonl"), "").unwrap();
    std::fs::write(dir.join("qrels/test.tsv"), "").unwrap();
    let error = Dataset::load_beir(&dir, "test").unwrap_err();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(
        matches!(error, EvalError::Format { line: 2, .. }),
        "{error}"
    );
}

#[test]
fn evaluates_both_scorings_and_reports_them() {
    let dataset = Dataset::load_beir(mini(), "test").unwrap();
    let mut report = Report::new();
    let mut engines: [Box<dyn Retriever>; 3] = [
        Box::new(ConcordeIndex::new(SimpleAnalyzer::new(), TfSum::new())),
        Box::new(ConcordeIndex::new(SimpleAnalyzer::new(), Bm25::default())),
        Box::new(RankIndex::new(SimpleAnalyzer::new(), 1.2, 0.75).unwrap()),
    ];
    for engine in &mut engines {
        let run = evaluate(&dataset, engine.as_mut(), &RunConfig::with_passes(2)).unwrap();
        assert_eq!(run.queries(), 5);
        assert!(run.quality().ndcg_at_10() > 0.5, "{run:?}");
        assert!(run.footprint().postings_bytes() > 0);
        report.push(run);
    }
    let markdown = report.to_markdown();
    assert!(
        markdown.contains("| concorde/simple/tf-sum |"),
        "{markdown}"
    );
    assert!(markdown.contains("### Across datasets"));
    let json: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
    assert_eq!(json["runs"].as_array().map(Vec::len), Some(3));
}

/// Every document's units, by ordinal.
fn analyzed(documents: &[Document]) -> Vec<Vec<String>> {
    documents
        .iter()
        .map(|d| SimpleAnalyzer::new().analyze(d.text()).unwrap())
        .collect()
}

fn lengths(analyzed: &[Vec<String>]) -> Vec<u32> {
    analyzed
        .iter()
        .map(|units| u32::try_from(units.len()).unwrap())
        .collect()
}

/// The ranking a per-posting contribution defines, computed by brute force: every document's
/// summed contribution (saturating, as the driver sums), best first by (score desc, ordinal
/// asc), zero scores dropped. `contribution(term, df, ordinal, tf)` scores one posting.
fn brute_force(
    analyzed: &[Vec<String>],
    query: &str,
    k: usize,
    contribution: impl Fn(&str, u32, u32, u32) -> u32,
) -> Vec<u32> {
    let mut terms: Vec<String> = SimpleAnalyzer::new().analyze(query).unwrap();
    terms.sort();
    terms.dedup();
    let mut scores: HashMap<u32, u32> = HashMap::new();
    for term in &terms {
        let df =
            u32::try_from(analyzed.iter().filter(|units| units.contains(term)).count()).unwrap();
        for (units, ordinal) in analyzed.iter().zip(0_u32..) {
            let tf = u32::try_from(units.iter().filter(|unit| *unit == term).count()).unwrap();
            if tf > 0 {
                let score = scores.entry(ordinal).or_insert(0);
                *score = score.saturating_add(contribution(term, df, ordinal, tf));
            }
        }
    }
    let mut ranked: Vec<(u32, u32)> = scores.into_iter().filter(|&(_, s)| s > 0).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    ranked
        .into_iter()
        .take(k)
        .map(|(ordinal, _)| ordinal)
        .collect()
}

/// The ranking `scoring` defines over `documents`.
fn exhaustive(scoring: &impl Scoring, documents: &[Document], query: &str, k: usize) -> Vec<u32> {
    let analyzed = analyzed(documents);
    let lengths = lengths(&analyzed);
    let stats = CollectionStats::of_lengths(&lengths);
    brute_force(&analyzed, query, k, |_, df, ordinal, tf| {
        let value = scoring.posting_value(tf, lengths[ordinal as usize], &stats);
        scoring.term_plan(df, &stats).bound(value)
    })
}

/// The ranking `concorde-rank`'s BM25 defines over `documents`.
fn exhaustive_rank(documents: &[Document], query: &str, k: usize) -> Vec<u32> {
    let analyzed = analyzed(documents);
    let mut stats = RankStats::default();
    let norms: Vec<u8> = lengths(&analyzed)
        .into_iter()
        .map(|length| {
            stats.add_doc(length);
            FieldNorm::from_len(length).to_byte()
        })
        .collect();
    let params = Bm25Params::new(
        K1::from_thousandths(1200),
        B::from_thousandths(750).unwrap(),
    );
    let bm25 = RankBm25::new(params, stats);
    // Scoring a posting reads no impacts; they only bound blocks.
    let impacts = ImpactsBuf::new();
    brute_force(&analyzed, query, k, |_, df, ordinal, tf| {
        bm25.term(u64::from(df), Norms::new(&norms), impacts.impacts())
            .score(Posting::new(ordinal, u8::try_from(tf).unwrap_or(u8::MAX)))
    })
}

fn corpus() -> impl Strategy<Value = Vec<Document>> {
    let word = prop::sample::select(vec!["alpha", "beta", "gamma", "delta", "検索", "索引", "x"]);
    prop::collection::vec(prop::collection::vec(word, 1..12), 1..400).prop_map(|docs| {
        docs.into_iter()
            .enumerate()
            .map(|(i, words)| Document::new(i.to_string(), words.join(" ")))
            .collect()
    })
}

fn query() -> impl Strategy<Value = String> {
    prop::collection::vec(
        prop::sample::select(vec![
            "alpha", "beta", "gamma", "delta", "検索", "索引", "zeta",
        ]),
        1..4,
    )
    .prop_map(|words| words.join(" "))
}

proptest! {
    // Block-max pruning must never change the ranking a scoring defines.
    #[test]
    fn engine_matches_exhaustive_scoring(documents in corpus(), query in query(), k in 1_usize..20) {
        let mut tf_sum = ConcordeIndex::new(SimpleAnalyzer::new(), TfSum::new());
        tf_sum.index(&documents).unwrap();
        prop_assert_eq!(tf_sum.search(&query, k).unwrap(), exhaustive(&TfSum::new(), &documents, &query, k));

        let mut bm25 = ConcordeIndex::new(SimpleAnalyzer::new(), Bm25::default());
        bm25.index(&documents).unwrap();
        prop_assert_eq!(bm25.search(&query, k).unwrap(), exhaustive(&Bm25::default(), &documents, &query, k));

        let mut rank = RankIndex::new(SimpleAnalyzer::new(), 1.2, 0.75).unwrap();
        rank.index(&documents).unwrap();
        prop_assert_eq!(rank.search(&query, k).unwrap(), exhaustive_rank(&documents, &query, k));
    }
}

#[test]
fn a_run_writes_its_ranking_as_trec_lines() {
    let dataset = Dataset::load_beir(mini(), "test").unwrap();
    let mut engine = ConcordeIndex::new(SimpleAnalyzer::new(), Bm25::default());
    let run = evaluate(&dataset, &mut engine, &RunConfig::default()).unwrap();
    let mut out = Vec::new();
    run.write_trec(&dataset, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let first: Vec<&str> = text.lines().next().unwrap().split(' ').collect();
    assert_eq!(first[0], "q1");
    assert_eq!(first[1], "Q0");
    assert_eq!(first[2], "en-rust", "the best q1 document comes first");
    assert_eq!(&first[3..5], ["1", "100"]);
    assert_eq!(first[5], run.retriever().replace(' ', "_"));
    // Ranks restart at 1 for every query, and every query that ranked anything is present.
    let firsts: Vec<&str> = text
        .lines()
        .filter(|line| line.split(' ').nth(3) == Some("1"))
        .map(|line| line.split(' ').next().unwrap())
        .collect();
    assert_eq!(firsts, ["q1", "q2", "q3", "q4", "q5"]);
}
