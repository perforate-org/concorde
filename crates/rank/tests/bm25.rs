//! BM25 against a floating-point reference, and the top-k driver with BM25 scorers against
//! exhaustive scoring: impacts must bound every posting, or pruning would lose hits.

#![expect(
    clippy::arithmetic_side_effects,
    clippy::float_arithmetic,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::suboptimal_flops,
    clippy::unwrap_in_result,
    clippy::unwrap_used,
    reason = "test helpers over small known inputs; the reference model is floating point"
)]

extern crate alloc;

use alloc::collections::BTreeMap;
use concorde_index::{
    CorruptPostings, FreqVarintReader, Posting, PostingReader, QueryList, Scorer,
    encode_freq_varint, posting_block, topk_disjunctive,
};
use concorde_rank::{
    B, Bm25, Bm25Params, CollectionStats, FieldNorm, Impacts, ImpactsBuf, K1, Norms, SCORE_SCALE,
};
use proptest::prelude::*;

/// A field: every document's length, and one posting list per term.
#[derive(Clone, Debug)]
struct Corpus {
    lens: Vec<u32>,
    terms: Vec<Vec<(u32, u8)>>,
}

impl Corpus {
    fn stats(&self) -> CollectionStats {
        let mut stats = CollectionStats::default();
        for &len in &self.lens {
            stats.add_doc(len);
        }
        stats
    }

    fn norms(&self) -> Vec<u8> {
        self.lens
            .iter()
            .map(|&len| FieldNorm::from_len(len).to_byte())
            .collect()
    }

    fn impacts(&self, postings: &[(u32, u8)]) -> ImpactsBuf {
        let mut impacts = ImpactsBuf::new();
        for (position, &(docid, tf)) in (0..).zip(postings) {
            impacts.record(position, tf, FieldNorm::from_len(self.lens[docid as usize]));
        }
        impacts
    }
}

/// BM25 in `f64` over the norm-quantized length, as the fixed-point model specifies it.
fn reference(params: Bm25Params, stats: CollectionStats, df: u64, tf: u8, len: u32) -> f64 {
    let k1 = f64::from(params.k1().thousandths()) / 1000.0;
    let b = f64::from(params.b().thousandths()) / 1000.0;
    let n = stats.docs() as f64;
    let avg = stats.total_len() as f64 / n;
    let idf = ((2.0 * n + 2.0) / (2.0 * df.min(stats.docs()) as f64 + 1.0)).ln();
    let dl = f64::from(FieldNorm::from_len(len).len());
    let tf = f64::from(tf);
    idf * (k1 + 1.0) * tf / (tf + k1 * (1.0 - b + b * dl / avg))
}

/// Every matching document scored exhaustively with the same scorers, best first, cut to `k`.
fn oracle<S: Scorer>(terms: &[Vec<(u32, u8)>], scorers: &[S], k: usize) -> Vec<(u32, u32)> {
    let mut totals: BTreeMap<u32, u32> = BTreeMap::new();
    for (postings, scorer) in terms.iter().zip(scorers) {
        for &(docid, tf) in postings {
            let total = totals.entry(docid).or_default();
            *total = total.saturating_add(scorer.score(Posting::new(docid, tf)));
        }
    }
    let mut ranked: Vec<(u32, u32)> = totals.into_iter().map(|(d, s)| (s, d)).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(k);
    ranked
}

/// Ranks `corpus` for all its terms with BM25 and checks the driver against the oracle.
fn check(corpus: &Corpus, params: Bm25Params, k: usize) -> Result<(), TestCaseError> {
    let bm25 = Bm25::new(params, corpus.stats());
    let norms = corpus.norms();
    let impacts: Vec<ImpactsBuf> = corpus.terms.iter().map(|t| corpus.impacts(t)).collect();
    let encoded: Vec<Vec<u8>> = corpus
        .terms
        .iter()
        .map(|t| {
            let (docids, tfs): (Vec<u32>, Vec<u32>) =
                t.iter().map(|&(d, tf)| (d, u32::from(tf))).unzip();
            encode_freq_varint(&docids, &tfs).unwrap()
        })
        .collect();
    let scorers: Vec<_> = corpus
        .terms
        .iter()
        .zip(&impacts)
        .map(|(t, i)| bm25.term(t.len() as u64, Norms::new(&norms), i.impacts()))
        .collect();
    for (postings, scorer) in corpus.terms.iter().zip(&scorers) {
        let mut scorer = scorer.clone();
        for (position, &(docid, tf)) in (0..).zip(postings) {
            prop_assert!(
                scorer.score(Posting::new(docid, tf))
                    <= scorer.block_bound(posting_block(position))
            );
        }
    }
    let mut lists: Vec<_> = encoded
        .iter()
        .zip(&scorers)
        .map(|(bytes, scorer)| {
            QueryList::new(FreqVarintReader::new(bytes).unwrap(), scorer.clone())
        })
        .collect();
    let hits: Vec<(u32, u32)> = topk_disjunctive(&mut lists, k)
        .unwrap()
        .iter()
        .map(|h| (h.score(), h.docid()))
        .collect();
    prop_assert_eq!(hits, oracle(&corpus.terms, &scorers, k));
    Ok(())
}

fn corpus() -> impl Strategy<Value = Corpus> {
    (1usize..1500).prop_flat_map(|docs| {
        let lens = proptest::collection::vec(prop_oneof![0u32..30, 0u32..5000], docs);
        let term =
            proptest::collection::btree_map(0..u32::try_from(docs).unwrap(), 1u8..=255, 1..300)
                .prop_map(|postings| postings.into_iter().collect::<Vec<_>>());
        let terms = proptest::collection::vec(term, 1..5);
        (lens, terms).prop_map(|(lens, terms)| Corpus { lens, terms })
    })
}

fn params() -> impl Strategy<Value = Bm25Params> {
    (0u32..4000, 0u32..=1000).prop_map(|(k1, b)| {
        Bm25Params::new(K1::from_thousandths(k1), B::from_thousandths(b).unwrap())
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn driver_matches_exhaustive_bm25(corpus in corpus(), params in params(), k in 1usize..30) {
        check(&corpus, params, k)?;
    }

    #[test]
    fn fixed_point_tracks_the_reference(
        docs in 1u64..1_000_000_000,
        avg in 1u64..10_000,
        df_per_mille in 0u64..=1000,
        tf in 1u8..=255,
        len in 0u32..100_000,
        params in params(),
    ) {
        let stats = CollectionStats::new(docs, docs * avg);
        let df = (docs * df_per_mille / 1000).max(1);
        let bm25 = Bm25::new(params, stats);
        let norms = [FieldNorm::from_len(len).to_byte()];
        let term = bm25.term(df, Norms::new(&norms), Impacts::new(&[]).unwrap());
        let got = f64::from(term.score(Posting::new(0, tf))) / f64::from(SCORE_SCALE);
        let want = reference(params, stats, df, tf, len);
        // Each fixed-point step rounds down by under 2^-16 of its unit.
        prop_assert!((got - want).abs() <= 2e-3 + want * 2e-4, "{} vs {}", got, want);
    }

    #[test]
    fn contributions_rise_with_tf_and_fall_with_length(
        params in params(),
        docs in 1u64..100_000,
        total in 0u64..10_000_000,
        (tf, more_tf) in (1u8..=255, 1u8..=255),
        (len, longer) in (0u32..u32::MAX, 0u32..u32::MAX),
    ) {
        let (tf, more_tf) = (tf.min(more_tf), tf.max(more_tf));
        let (len, longer) = (len.min(longer), len.max(longer));
        let bm25 = Bm25::new(params, CollectionStats::new(docs, total));
        let norms = [FieldNorm::from_len(len).to_byte(), FieldNorm::from_len(longer).to_byte()];
        let term = bm25.term(1, Norms::new(&norms), Impacts::new(&[]).unwrap());
        let score = |docid, tf| term.score(Posting::new(docid, tf));
        prop_assert!(score(0, tf) <= score(0, more_tf));
        prop_assert!(score(1, tf) <= score(0, tf));
        prop_assert!(score(0, more_tf) <= term.list_bound());
    }
}

#[test]
fn short_documents_outrank_long_ones_and_rare_terms_common_ones() {
    let corpus = Corpus {
        lens: vec![10, 1000, 10, 10],
        terms: vec![vec![(0, 1), (1, 1), (2, 1), (3, 1)], vec![(2, 1)]],
    };
    let bm25 = Bm25::new(Bm25Params::default(), corpus.stats());
    let norms = corpus.norms();
    let impacts: Vec<ImpactsBuf> = corpus.terms.iter().map(|t| corpus.impacts(t)).collect();
    let mut common = bm25.term(4, Norms::new(&norms), impacts[0].impacts());
    let rare = bm25.term(1, Norms::new(&norms), impacts[1].impacts());
    assert!(common.score(Posting::new(0, 1)) > common.score(Posting::new(1, 1)));
    assert!(rare.score(Posting::new(2, 1)) > common.score(Posting::new(2, 1)));
    // A docid without a norm scores as the longest document: never above its block's bound.
    assert!(common.score(Posting::new(99, 1)) <= common.block_bound(0));
    check(&corpus, Bm25Params::default(), 2).unwrap();
}

#[test]
fn pruning_skips_blocks_of_long_documents() {
    // One frequent term over 64 blocks: every document is long except a handful of short ones,
    // so once those fill the heap, every other block's bound falls short.
    let docs = 64 * 128;
    let lens: Vec<u32> = (0..docs)
        .map(|d| if d % 2000 == 0 { 5 } else { 3000 })
        .collect();
    let postings: Vec<(u32, u8)> = (0..docs).map(|d| (d, 1)).collect();
    let corpus = Corpus {
        lens,
        terms: vec![postings],
    };
    let bm25 = Bm25::new(Bm25Params::default(), corpus.stats());
    let norms = corpus.norms();
    let impacts = corpus.impacts(&corpus.terms[0]);
    let (docids, tfs): (Vec<u32>, Vec<u32>) = (0..docs).map(|d| (d, 1)).unzip();
    let bytes = encode_freq_varint(&docids, &tfs).unwrap();
    let mut lists = [QueryList::new(
        Counting {
            inner: FreqVarintReader::new(&bytes).unwrap(),
            scored: 0,
        },
        bm25.term(u64::from(docs), Norms::new(&norms), impacts.impacts()),
    )];
    let hits = topk_disjunctive(&mut lists, 5).unwrap();
    let ranked: Vec<u32> = hits.iter().map(|h| h.docid()).collect();
    assert_eq!(ranked, [0, 2000, 4000, 6000, 8000]);
    let scored = lists[0].reader().scored;
    assert!(scored * 4 < docs as usize, "{scored} of {docs} scored");
}

/// Counts the postings the driver scores.
struct Counting<R> {
    inner: R,
    scored: usize,
}

impl<R: PostingReader> PostingReader for Counting<R> {
    fn len(&self) -> u32 {
        self.inner.len()
    }

    fn pos(&self) -> u32 {
        self.inner.pos()
    }

    fn block_end(&self, block: u32) -> Option<u32> {
        self.inner.block_end(block)
    }

    fn peek(&mut self) -> Result<Option<u32>, CorruptPostings> {
        self.inner.peek()
    }

    fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        let step = self.inner.next_step()?;
        self.scored += usize::from(step.is_some());
        Ok(step)
    }

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        self.inner.advance(target)
    }
}
