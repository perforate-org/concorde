//! The top-k driver against exhaustive scoring: the same hits in the same order, whatever the
//! bounds, and fewer postings decoded when the bounds are tight.

#![expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test helpers over small known inputs; a broken helper should fail the test"
)]

use concorde_index::{
    CorruptPostings, FreqVarintReader, Hit, Posting, PostingReader, QueryList, TfParts, TfScorer,
    encode_freq_varint, posting_block, topk_disjunctive, topk_disjunctive_at_least,
};
use proptest::prelude::*;
extern crate alloc;

use alloc::collections::BTreeMap;

/// One query term: postings with frequencies, and its constant weight.
#[derive(Clone, Debug)]
struct Term {
    docids: Vec<u32>,
    tfs: Vec<u32>,
    weight: u32,
}

impl Term {
    fn contribution(&self, tf: u32, parts: &TfParts) -> u32 {
        self.weight
            .saturating_add(parts.part(u8::try_from(tf).unwrap_or(u8::MAX)))
    }

    /// Tight per-block bounds: the largest contribution in each block of 128 postings.
    fn tight_bounds(&self, parts: &TfParts) -> Vec<u32> {
        let mut bounds = Vec::new();
        for (position, &tf) in (0u32..).zip(&self.tfs) {
            let block = posting_block(position);
            if bounds.len() <= block {
                bounds.resize(block + 1, 0);
            }
            bounds[block] = bounds[block].max(self.contribution(tf, parts));
        }
        bounds
    }
}

/// Every matching document scored exhaustively, best first, cut to `k`.
fn oracle(terms: &[Term], parts: &TfParts, k: usize) -> Vec<(u32, u32)> {
    oracle_at_least(terms, parts, k, 0)
}

/// As [`oracle`], keeping only documents that score at least `floor`.
fn oracle_at_least(terms: &[Term], parts: &TfParts, k: usize, floor: u32) -> Vec<(u32, u32)> {
    let mut scores: BTreeMap<u32, u32> = BTreeMap::new();
    for term in terms {
        for (&docid, &tf) in term.docids.iter().zip(&term.tfs) {
            let score = scores.entry(docid).or_default();
            *score = score.saturating_add(term.contribution(tf, parts));
        }
    }
    let mut ranked: Vec<(u32, u32)> = scores
        .into_iter()
        .map(|(d, s)| (s, d))
        .filter(|&(s, _)| s >= floor)
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(k);
    ranked
}

/// Counts the postings a reader decodes on the driver's behalf.
struct Counting<R> {
    inner: R,
    consumed: usize,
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

    fn tf(&mut self) -> Result<Option<u8>, CorruptPostings> {
        self.inner.tf()
    }

    fn next_step(&mut self) -> Result<Option<Posting>, CorruptPostings> {
        let step = self.inner.next_step()?;
        self.consumed += usize::from(step.is_some());
        Ok(step)
    }

    fn advance(&mut self, target: u32) -> Result<Option<u32>, CorruptPostings> {
        self.inner.advance(target)
    }
}

/// How the lists' block bounds are supplied.
#[derive(Clone, Copy, Debug)]
enum Bounds {
    Tight,
    Loose,
    Missing,
}

/// Runs the driver and returns its hits and the postings it scored.
fn drive(terms: &[Term], parts: &TfParts, k: usize, bounds: Bounds) -> (Vec<(u32, u32)>, usize) {
    drive_at_least(terms, parts, k, bounds, 0)
}

/// As [`drive`], with a score floor; a floor of 0 runs [`topk_disjunctive`] itself.
fn drive_at_least(
    terms: &[Term],
    parts: &TfParts,
    k: usize,
    bounds: Bounds,
    floor: u32,
) -> (Vec<(u32, u32)>, usize) {
    let encoded: Vec<Vec<u8>> = terms
        .iter()
        .map(|t| encode_freq_varint(&t.docids, &t.tfs).unwrap())
        .collect();
    let tables: Vec<Vec<u32>> = terms
        .iter()
        .map(|t| match bounds {
            Bounds::Tight => t.tight_bounds(parts),
            Bounds::Loose => {
                vec![u32::MAX; posting_block(u32::try_from(t.docids.len()).unwrap() - 1) + 1]
            }
            Bounds::Missing => Vec::new(),
        })
        .collect();
    let mut lists: Vec<_> = terms
        .iter()
        .zip(&encoded)
        .zip(&tables)
        .map(|((term, bytes), table)| {
            let reader = Counting {
                inner: FreqVarintReader::new(bytes).unwrap(),
                consumed: 0,
            };
            QueryList::new(reader, TfScorer::new(term.weight, parts, table))
        })
        .collect();
    let hits = if floor == 0 {
        topk_disjunctive(&mut lists, k).unwrap()
    } else {
        topk_disjunctive_at_least(&mut lists, k, floor).unwrap()
    };
    let consumed = lists.iter().map(|l| l.reader().consumed).sum();
    (
        hits.iter().map(|h| (h.score(), h.docid())).collect(),
        consumed,
    )
}

fn identity() -> TfParts {
    TfParts::new(core::array::from_fn(|tf| u32::try_from(tf).unwrap()))
}

fn term(docids: Vec<u32>, tf: u32, weight: u32) -> Term {
    let tfs = vec![tf; docids.len()];
    Term {
        docids,
        tfs,
        weight,
    }
}

#[test]
fn scores_sum_across_lists_and_ties_prefer_low_docids() {
    let parts = identity();
    let terms = [
        term(vec![1, 2, 3, 500], 1, 10),
        term(vec![2, 3, 900], 2, 10),
        term(vec![3, 901], 3, 10),
    ];
    let (hits, _) = drive(&terms, &parts, 3, Bounds::Tight);
    assert_eq!(hits, [(36, 3), (23, 2), (13, 901)]);
    assert_eq!(
        drive(&terms, &parts, 10, Bounds::Tight).0,
        oracle(&terms, &parts, 10)
    );
}

#[test]
fn tight_bounds_skip_blocks_that_cannot_qualify() {
    let parts = identity();
    // A dense list whose heavy documents sit in five blocks, and a second list inside the first block. Once the
    // heap holds the heavy documents, every light block's bound falls short and is skipped.
    let dense: Vec<u32> = (0..50_000).collect();
    let tfs: Vec<u32> = dense
        .iter()
        .map(|&d| if d % 10_000 == 0 { 200 } else { 1 })
        .collect();
    let terms = [
        Term {
            docids: dense,
            tfs,
            weight: 0,
        },
        term(vec![1, 2, 3], 3, 0),
    ];
    let (tight, consumed) = drive(&terms, &parts, 5, Bounds::Tight);
    assert_eq!(tight, oracle(&terms, &parts, 5));
    let (loose, exhaustive) = drive(&terms, &parts, 5, Bounds::Loose);
    assert_eq!(loose, tight);
    assert_eq!(exhaustive, 50_003);
    assert!(
        consumed * 20 < exhaustive,
        "{consumed} of {exhaustive} decoded"
    );
}

#[test]
fn a_weak_frequent_term_is_only_probed() {
    // A stop word in every document and a rare term worth far more. With block bounds that prune
    // nothing, the weak list still drops out of the candidates once the heap is full: its whole
    // bound cannot beat the heap, so only the rare term's documents are scored.
    let parts = TfParts::new([0; 256]);
    let terms = [
        term((0..50_000).collect(), 1, 1),
        term((1..=20).map(|d| d * 2_000).collect(), 1, 100),
    ];
    let (hits, consumed) = drive(&terms, &parts, 5, Bounds::Loose);
    assert_eq!(hits, oracle(&terms, &parts, 5));
    assert!(consumed < 100, "{consumed} postings scored");
}

#[test]
fn weak_terms_that_together_reach_the_heap_still_propose() {
    // After document 10 the heap needs 6. The two weak terms bound 3 each: together they reach
    // exactly 6, so document 20, which both hold, must still be found and beat document 10.
    let parts = TfParts::new([0; 256]);
    let terms = [
        term(vec![10], 1, 5),
        term(vec![20], 1, 3),
        term(vec![20], 1, 3),
    ];
    let (hits, _) = drive(&terms, &parts, 1, Bounds::Tight);
    assert_eq!(hits, [(6, 20)]);
    assert_eq!(hits, oracle(&terms, &parts, 1));
}

#[test]
fn edge_cases() {
    let parts = identity();
    let terms = [term(vec![1, 2], 1, 1)];
    assert_eq!(drive(&terms, &parts, 0, Bounds::Tight).0, []);
    let mut none: Vec<QueryList<FreqVarintReader<'_>, TfScorer<'_>>> = Vec::new();
    assert_eq!(topk_disjunctive(&mut none, 3).unwrap(), Vec::<Hit>::new());
    // Saturated scores: nothing beats a full heap of u32::MAX, and the scan stops early.
    let terms = [
        term(vec![1, 2, 3, 1000, 2000], 1, u32::MAX),
        term(vec![1, 3], 1, u32::MAX),
    ];
    assert_eq!(
        drive(&terms, &parts, 2, Bounds::Tight).0,
        [(u32::MAX, 1), (u32::MAX, 2)]
    );
    // Lists in the last block of the docid space.
    let terms = [
        term(vec![u32::MAX - 3, u32::MAX], 1, 1),
        term(vec![u32::MAX - 2], 1, 5),
    ];
    assert_eq!(
        drive(&terms, &parts, 1, Bounds::Tight).0,
        oracle(&terms, &parts, 1)
    );
}

#[test]
fn hits_order_by_score_then_lower_docid() {
    let parts = identity();
    let hits = topk_disjunctive(
        &mut [QueryList::new(
            FreqVarintReader::new(&encode_freq_varint(&[4, 9], &[3, 7]).unwrap()).unwrap(),
            TfScorer::new(0, &parts, &[]),
        )],
        2,
    )
    .unwrap();
    assert!(hits[0] > hits[1]);
    assert_eq!((hits[0].docid(), hits[0].score()), (9, 7));
    assert_eq!(parts.part(255), 255);
    assert!(format!("{parts:?}").starts_with("TfParts"));
}

#[test]
fn damaged_lists_are_errors() {
    let parts = identity();
    let mut bytes = encode_freq_varint(&[3, 9], &[1, 1]).unwrap();
    bytes[5] = 1; // the second gap: 0, with tf 1
    let mut lists = [QueryList::new(
        FreqVarintReader::new(&bytes).unwrap(),
        TfScorer::new(1, &parts, &[]),
    )];
    assert_eq!(
        topk_disjunctive(&mut lists, 5),
        Err(CorruptPostings::BadGap { position: 1 })
    );
}

#[test]
fn a_floor_keeps_ties_and_skips_blocks_below_it() {
    let parts = identity();
    // Two blocks of postings that each score 1.
    let weak = [term((1..=256).collect(), 1, 0)];
    let (all, open) = drive(&weak, &parts, 300, Bounds::Tight);
    assert_eq!((all.len(), open), (256, 256));
    let (tied, _) = drive_at_least(&weak, &parts, 300, Bounds::Tight, 1);
    assert_eq!(tied, all, "hits scoring the floor are kept");
    let (none, consumed) = drive_at_least(&weak, &parts, 300, Bounds::Tight, 2);
    assert_eq!(none, Vec::new());
    assert_eq!(
        consumed, 0,
        "blocks that cannot reach the floor are skipped"
    );
}

#[test]
fn a_long_query_scores_windows_like_single_candidates() {
    // Twelve overlapping lists over several docid windows, with gaps wider than a window.
    let terms: Vec<Term> = (0u32..12)
        .map(|t| {
            let docids = (0u32..9)
                .flat_map(|chunk| (0u32..100).map(move |i| chunk * 9000 + i * (7 + t) + t))
                .collect();
            Term {
                tfs: (0u32..900).map(|i| 1 + (i * (t + 3)) % 9).collect(),
                docids,
                weight: t % 4,
            }
        })
        .collect();
    let parts = identity();
    for k in [1, 10, 100, 2000] {
        let expected = oracle(&terms, &parts, k);
        for bounds in [Bounds::Tight, Bounds::Loose, Bounds::Missing] {
            assert_eq!(
                drive(&terms, &parts, k, bounds).0,
                expected,
                "k {k}, {bounds:?}"
            );
        }
        for floor in [5, 40] {
            let expected = oracle_at_least(&terms, &parts, k, floor);
            let (hits, _) = drive_at_least(&terms, &parts, k, Bounds::Tight, floor);
            assert_eq!(hits, expected, "k {k}, floor {floor}");
        }
    }
}

#[test]
fn a_block_whose_bound_just_reaches_the_heap_is_scored() {
    // Contributions cap at 3, so each list bounds 3. Document 0 fills the one-hit heap with 3;
    // document 5000 then needs 4: its posting in `strong` adds 3, and `weak`'s posting adds 1,
    // exactly its block's bound and exactly what is missing.
    let parts = TfParts::new(core::array::from_fn(|tf| u32::try_from(tf.min(3)).unwrap()));
    let strong = term(vec![5_000], 3, 0);
    let mut weak = term((0..128).chain([5_000]).collect(), 1, 0);
    weak.tfs[0] = 3;
    // Listed strong first: with equal bounds the driver keeps that order, so `strong` is only
    // probed and `weak` proposes document 5000.
    let terms = [strong, weak];
    let (hits, _) = drive(&terms, &parts, 1, Bounds::Tight);
    assert_eq!(hits, vec![(4, 5_000)]);
    assert_eq!(hits, oracle(&terms, &parts, 1));
}

fn terms() -> impl Strategy<Value = Vec<Term>> {
    let term = (
        proptest::collection::vec((1u32..300, 0u32..300), 1..800),
        0u32..50,
    )
        .prop_map(|(steps, weight)| {
            let mut docid = 0u32;
            let (docids, tfs) = steps
                .iter()
                .map(|&(gap, tf)| {
                    docid += gap;
                    (docid, tf)
                })
                .unzip();
            Term {
                docids,
                tfs,
                weight,
            }
        });
    // Up to 15 terms: long queries keep many lists essential, which the driver scores a docid
    // window at a time.
    proptest::collection::vec(term, 1..16)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn driver_matches_exhaustive_scoring(
        terms in terms(),
        k in 1usize..40,
        parts in proptest::collection::vec(0u32..100, 256),
    ) {
        let parts = TfParts::new(parts.try_into().unwrap());
        let expected = oracle(&terms, &parts, k);
        for bounds in [Bounds::Tight, Bounds::Loose, Bounds::Missing] {
            prop_assert_eq!(&drive(&terms, &parts, k, bounds).0, &expected, "{:?}", bounds);
        }
    }

    #[test]
    fn a_floor_keeps_exactly_the_hits_that_reach_it(
        terms in terms(),
        k in 1usize..40,
        floor in 1u32..400,
    ) {
        let parts = identity();
        let expected = oracle_at_least(&terms, &parts, k, floor);
        for bounds in [Bounds::Tight, Bounds::Loose, Bounds::Missing] {
            prop_assert_eq!(
                &drive_at_least(&terms, &parts, k, bounds, floor).0,
                &expected,
                "{:?}",
                bounds
            );
        }
    }
}
