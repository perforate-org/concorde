//! Terms weighed by the caller and ranked over several fields, against a model that scores every
//! document.

#![expect(
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    reason = "test helpers over small known inputs; a broken helper should fail the test"
)]

use concorde_index::{Posting, Scorer as _};
use concorde_rank::{Bm25, Bm25Params, CollectionStats, FieldNorm, Impacts, Norms};
use concorde_segment::{
    Analyzer, DeletedDocs, Document, Edits, Expansions, FieldId, FieldPart, FieldSpec, Fuzzy, Run,
    Schema, Segment, SegmentWriter, Term, View, Word, best_in_runs, search_fields, terms_matching,
};
use core::cmp::Reverse;
use core::num::NonZeroU16;
use core::ops::Range;
use proptest::prelude::*;

const BODY: FieldId = FieldId::new(0);
const TITLE: FieldId = FieldId::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Live,
    Deleted,
}

/// A document's words in each field.
#[derive(Clone, Debug)]
struct Doc {
    body: Vec<String>,
    title: Vec<String>,
    state: State,
}

impl Doc {
    fn words(&self, field: FieldId) -> &[String] {
        if field == TITLE {
            &self.title
        } else {
            &self.body
        }
    }

    fn tf(&self, field: FieldId, term: &str) -> usize {
        self.words(field)
            .iter()
            .filter(|word| *word == term)
            .count()
    }
}

/// The key of document `docid` of segment `at`.
fn key(at: usize, docid: u32) -> Vec<u8> {
    let mut key = vec![u8::try_from(at).unwrap()];
    key.extend(docid.to_be_bytes());
    key
}

fn small(n: usize) -> u32 {
    u32::try_from(n).unwrap()
}

/// Asks `ask` about the segments of `docs`.
fn with_views<T>(docs: &[Vec<Doc>], ask: impl FnOnce(&[View<'_, &Vec<u8>>]) -> T) -> T {
    let analyzer = Analyzer::new(1, 1);
    let schema = Schema::new([BODY, TITLE].map(|field| FieldSpec::new(field, analyzer))).unwrap();
    let images: Vec<Vec<u8>> = docs
        .iter()
        .enumerate()
        .map(|(at, docs)| {
            let mut writer = SegmentWriter::new(schema.clone());
            for (docid, doc) in (0u32..).zip(docs) {
                let mut document = Document::new(key(at, docid));
                document.add(BODY, &doc.body);
                document.add(TITLE, &doc.title);
                writer.add(document).unwrap();
            }
            writer.finish().unwrap()
        })
        .collect();
    let segments: Vec<Segment<&Vec<u8>>> =
        images.iter().map(|i| Segment::open(i).unwrap()).collect();
    let deleted: Vec<DeletedDocs> = docs
        .iter()
        .map(|docs| {
            let gone = (0u32..)
                .zip(docs)
                .filter(|(_, doc)| doc.state == State::Deleted);
            gone.map(|(docid, _)| docid).collect()
        })
        .collect();
    let views: Vec<View<'_, &Vec<u8>>> = segments
        .iter()
        .zip(&deleted)
        .map(|(segment, deleted)| View::new(segment, deleted))
        .collect();
    ask(&views)
}

/// How many of `docs`, deleted ones too, hold `term` in `field`.
fn df(docs: &[Vec<Doc>], field: FieldId, term: &str) -> u64 {
    let holding = docs.iter().flatten().filter(|doc| doc.tf(field, term) > 0);
    u64::try_from(holding.count()).unwrap()
}

/// A term of the model query: itself, its share, and what it is as common as.
type Asked = (String, (u32, u32), u64);

const fn term((term, (part, whole), common): &Asked) -> Term<'_> {
    Term::new(term.as_bytes())
        .counting(*part, *whole)
        .as_common_as(*common)
}

/// What `doc` scores for `terms` over `fields`, each with its share; `None` when it holds none
/// of them.
fn score(
    docs: &[Vec<Doc>],
    doc: &Doc,
    fields: &[(FieldId, (u32, u32))],
    terms: &[Asked],
) -> Option<u32> {
    let bm25 = |field: FieldId| {
        let all = docs.iter().flatten();
        let total = all.clone().map(|doc| doc.words(field).len()).sum::<usize>();
        let count = u64::try_from(all.count()).unwrap();
        let stats = CollectionStats::new(count, u64::try_from(total).unwrap());
        Bm25::new(Bm25Params::default(), stats)
    };
    let first = fields.first()?.0;
    let mut scores = Vec::new();
    for &(field, share) in fields {
        let norms = [FieldNorm::from_len(small(doc.words(field).len())).to_byte()];
        for (term, counts, common) in terms {
            let tf = doc.tf(field, term);
            let weight = bm25(first)
                .weight(df(docs, first, term).max(*common))
                .scaled(counts.0, counts.1)
                .scaled(share.0, share.1);
            let bm25 = bm25(field);
            let by_tf = bm25.scorer(weight, Norms::new(&norms), Impacts::new(&[]).unwrap());
            let posting = Posting::new(0, u8::try_from(tf).unwrap());
            scores.extend((tf > 0).then(|| by_tf.score(posting)));
        }
    }
    (!scores.is_empty()).then(|| scores.into_iter().sum())
}

fn words(most: usize) -> impl Strategy<Value = Vec<String>> {
    proptest::collection::vec("[a-c]{1,3}", 0..most)
}

fn segments() -> impl Strategy<Value = Vec<Vec<Doc>>> {
    let doc =
        (words(12), words(3), proptest::bool::weighted(0.2)).prop_map(|(body, title, deleted)| {
            Doc {
                body,
                title,
                state: if deleted { State::Deleted } else { State::Live },
            }
        });
    proptest::collection::vec(proptest::collection::vec(doc, 0..60), 1..4)
}

fn asked() -> impl Strategy<Value = Vec<Asked>> {
    let share = prop_oneof![Just((1, 1)), Just((1, 3)), Just((0, 1))];
    let term = ("[a-c]{1,3}", share, prop_oneof![Just(0u64), 0u64..60]);
    proptest::collection::vec(term, 1..5)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn fields_rank_together_like_the_model(
        docs in segments(),
        terms in asked(),
        share in prop_oneof![Just((1u32, 1u32)), Just((2, 5))],
        k in prop_oneof![0usize..12, Just(1000)],
    ) {
        let fields = [(BODY, (1, 1)), (TITLE, share)];
        let mut expected: Vec<(u32, Vec<u8>)> = Vec::new();
        for (at, segment) in docs.iter().enumerate() {
            for (docid, doc) in (0u32..).zip(segment).filter(|(_, doc)| doc.state == State::Live) {
                let score = score(&docs, doc, &fields, &terms);
                expected.extend(score.map(|score| (score, key(at, docid))));
            }
        }
        expected.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        expected.truncate(k);
        let terms: Vec<Term<'_>> = terms.iter().map(term).collect();
        let fields = [
            FieldPart::new(BODY),
            // No view has it: it adds nothing.
            FieldPart::new(FieldId::new(9)),
            FieldPart::new(TITLE).counting(share.0, share.1),
        ];
        let found = with_views(&docs, |views| {
            search_fields(views, &fields, &terms, Bm25Params::default(), k).unwrap()
        });
        let found: Vec<(u32, Vec<u8>)> =
            found.iter().map(|hit| (hit.score(), hit.key().to_vec())).collect();
        prop_assert_eq!(found, expected);
    }

    #[test]
    fn the_best_of_each_run_is_found(
        docs in segments(),
        terms in asked(),
        cuts in proptest::collection::vec((0usize..4, 0u32..20, 0u32..8), 0..12),
    ) {
        // Runs that do not overlap, the last ones first; some past the end, some of no view.
        let mut next = [0u32; 4];
        let mut runs: Vec<(usize, Range<u32>)> = Vec::new();
        for (view, skip, len) in cuts {
            let start = next[view] + skip;
            next[view] = start + len;
            runs.push((view, start..start + len));
        }
        runs.reverse();
        let expected: Vec<Option<u32>> = runs
            .iter()
            .map(|(view, run)| {
                let docs_there = docs.get(*view)?;
                run.clone()
                    .filter_map(|docid| {
                        let doc = docs_there.get(usize::try_from(docid).ok()?)?;
                        let score = score(&docs, doc, &[(BODY, (1, 1))], &terms)?;
                        (doc.state == State::Live).then_some((score, Reverse(docid)))
                    })
                    .max()
                    .map(|(_, docid)| docid.0)
            })
            .collect();
        let terms: Vec<Term<'_>> = terms.iter().map(term).collect();
        let runs: Vec<Run> = runs.into_iter().map(|(view, run)| Run::new(view, run)).collect();
        let best = with_views(&docs, |views| {
            best_in_runs(views, BODY, &terms, Bm25Params::default(), &runs).unwrap()
        });
        prop_assert_eq!(best, expected);
    }

    #[test]
    fn matching_terms_come_with_their_edits_and_documents(
        docs in segments(),
        // A `d` is in no document.
        word in "[a-d]{1,3}",
        kind in 0u8..4,
        limit in 1u16..20,
    ) {
        let asked = match kind {
            0 => Word::Exact(word.as_bytes()),
            1 => Word::Prefix(word.as_bytes()),
            2 => Word::Fuzzy(Fuzzy::new(&word, Edits::One)),
            _ => Word::Fuzzy(Fuzzy::new(&word, Edits::Two)),
        };
        let within = |other: &str, edits| {
            Word::Fuzzy(Fuzzy::new(&word, edits)).matches(other.as_bytes())
        };
        let mut expected: Vec<(u8, Reverse<u64>, String)> = docs
            .iter()
            .flatten()
            .flat_map(|doc| &doc.body)
            .filter(|other| asked.matches(other.as_bytes()))
            .map(|other| {
                let edits = match kind {
                    0 | 1 => 0,
                    _ if *other == word => 0,
                    _ if within(other, Edits::One) => 1,
                    _ => 2,
                };
                (edits, Reverse(df(&docs, BODY, other)), other.clone())
            })
            .collect();
        expected.sort();
        expected.dedup();
        expected.truncate(usize::from(limit));
        let expansions = Expansions::new(NonZeroU16::new(limit).unwrap());
        let found = with_views(&docs, |views| {
            terms_matching(views, BODY, asked, expansions).unwrap()
        });
        let found: Vec<(u8, Reverse<u64>, String)> = found
            .iter()
            .map(|found| {
                let term = String::from_utf8(found.term().to_vec()).unwrap();
                (found.edits(), Reverse(found.df()), term)
            })
            .collect();
        prop_assert_eq!(found, expected);
    }
}
