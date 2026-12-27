//! Views asked of some of a segment's documents alone: every answer must be what the segments of
//! those documents alone give, whatever else shares the segment.

#![expect(
    clippy::unwrap_used,
    reason = "test helpers over small known inputs; a broken helper should fail the test"
)]

use concorde_rank::Bm25Params;
use concorde_segment::{
    Analyzer, DeletedDocs, Document, Edits, Expansions, FieldId, FieldPart, FieldSpec, Found,
    Fuzzy, LengthNorms, Matched, Phrase, PhraseQuery, Positions, Run, Schema, Segment,
    SegmentWriter, Share, Term, View, Word, WordQuery, best_in_runs, search_fields, search_phrase,
    search_words, terms_matching,
};
use core::num::NonZeroU16;
use proptest::prelude::*;

const BODY: FieldId = FieldId::new(0);
const TAGS: FieldId = FieldId::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Live,
    Deleted,
}

/// A document of one of the owners that share a segment.
#[derive(Clone, Debug)]
struct Doc {
    owner: u8,
    body: Vec<String>,
    tags: Vec<String>,
    state: State,
}

/// A segment's documents by key: their owner's number, then their place.
type Shelf = Vec<(Vec<u8>, Doc)>;

/// What a query found: scores and keys, best first.
type Answer = Vec<(u32, Vec<u8>)>;

/// All that is asked of some views.
#[derive(Debug, PartialEq, Eq)]
struct Answers {
    words: Answer,
    fields: Answer,
    phrase: Answer,
    completed: Vec<Matched>,
    corrected: Vec<Matched>,
    /// The key of the best document of each view.
    best: Vec<Option<Vec<u8>>>,
}

fn shelf(docs: &[Doc]) -> Shelf {
    let keyed = (0_u16..).zip(docs).map(|(place, doc)| {
        let key = [&[doc.owner][..], &place.to_be_bytes()].concat();
        (key, doc.clone())
    });
    let mut shelf: Shelf = keyed.collect();
    shelf.sort_by(|a, b| a.0.cmp(&b.0));
    shelf
}

fn image(shelf: &Shelf) -> Vec<u8> {
    let analyzer = Analyzer::new(1, 1);
    let schema = Schema::new([
        FieldSpec::new(BODY, analyzer).with_positions(Positions::Kept),
        FieldSpec::new(TAGS, analyzer).with_norms(LengthNorms::Omitted),
    ]);
    let mut writer = SegmentWriter::new(schema.unwrap());
    for (key, doc) in shelf {
        let mut document = Document::new(key.clone());
        document.add(BODY, &doc.body);
        document.add(TAGS, &doc.tags);
        writer.add(document).unwrap();
    }
    writer.finish().unwrap()
}

/// What `views`, which hold the documents asked of at `runs`, answer.
fn answers(views: &[View<'_, Vec<u8>>], runs: &[Run], words: &[String; 3], k: usize) -> Answers {
    let params = Bm25Params::default();
    let told = |found: Vec<Found>| {
        let told = found
            .iter()
            .map(|found| (found.score(), found.key().to_vec()));
        told.collect()
    };
    let [first, second, third] = words;
    let fuzzy = |word| Word::Fuzzy(Fuzzy::new(word, Edits::Two));
    let query = WordQuery::new([
        Word::Weak(first.as_bytes(), Share::percent(30)),
        Word::Prefix(second.as_bytes()),
        fuzzy(third),
    ]);
    let terms = [first, second].map(|word| Term::new(word.as_bytes()));
    let phrase = Phrase::new([(0, first), (1, second)]);
    let few = Expansions::new(NonZeroU16::new(3).unwrap());
    let matching = |word| terms_matching(views, BODY, word, few).unwrap();
    let best = best_in_runs(views, BODY, &terms, params, runs).unwrap();
    Answers {
        words: told(search_words(views, BODY, &query, params, k).unwrap()),
        fields: told(
            search_fields(views, &[BODY, TAGS].map(FieldPart::new), &terms, params, k).unwrap(),
        ),
        phrase: told(
            search_phrase(views, BODY, &PhraseQuery::new([phrase], [third]), params, k).unwrap(),
        ),
        completed: matching(Word::Prefix(second.as_bytes().get(..1).unwrap())),
        corrected: matching(fuzzy(third)),
        best: best
            .into_iter()
            .zip(views)
            .map(|(docid, view)| Some(view.segment().key(docid?).unwrap()?.to_vec()))
            .collect(),
    }
}

/// What segments of `shelves` answer: within the documents that `owner` owns, or of all they hold.
fn asked(shelves: &[Shelf], owner: Option<u8>, words: &[String; 3], k: usize) -> Answers {
    let segments: Vec<Segment<Vec<u8>>> = shelves
        .iter()
        .map(|shelf| Segment::open(image(shelf)).unwrap())
        .collect();
    let gone: Vec<DeletedDocs> = shelves
        .iter()
        .map(|shelf| {
            let gone = (0..)
                .zip(shelf)
                .filter(|(_, (_, doc))| doc.state == State::Deleted);
            gone.map(|(docid, _)| docid).collect()
        })
        .collect();
    let mut views: Vec<View<'_, Vec<u8>>> = segments
        .iter()
        .zip(&gone)
        .map(|(segment, gone)| View::new(segment, gone))
        .collect();
    let mut ranges: Vec<core::ops::Range<u32>> = segments
        .iter()
        .map(|segment| 0..segment.doc_count())
        .collect();
    if let Some(owner) = owner {
        let (start, end) = ([owner], [owner.saturating_add(1)]);
        for (view, range) in views.iter_mut().zip(&mut ranges) {
            *range = view.segment().docids_between(&start, Some(&end)).unwrap();
            *view = view.within(range);
        }
    }
    let runs: Vec<Run> = (0..)
        .zip(ranges)
        .map(|(at, range)| Run::new(at, range))
        .collect();
    answers(&views, &runs, words, k)
}

fn doc() -> impl Strategy<Value = Doc> {
    let words = |most| proptest::collection::vec("[ab]{1,3}", 0..most);
    (0_u8..3, words(12), words(3), proptest::bool::weighted(0.2)).prop_map(
        |(owner, body, tags, gone)| Doc {
            owner,
            body,
            tags,
            state: if gone { State::Deleted } else { State::Live },
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// Enough documents for lists of several blocks.
    #[test]
    fn a_view_within_some_documents_answers_as_if_there_were_no_others(
        first in proptest::collection::vec(doc(), 1..500),
        second in proptest::collection::vec(doc(), 1..40),
        words in proptest::array::uniform3("[ab]{1,3}"),
        k in 1_usize..30,
    ) {
        let shared = [shelf(&first), shelf(&second)];
        for owner in 0..4 {
            let alone = shared.clone().map(|shelf| {
                shelf.into_iter().filter(|(_, doc)| doc.owner == owner).collect::<Shelf>()
            });
            prop_assert_eq!(
                asked(&shared, Some(owner), &words, k),
                asked(&alone, None, &words, k),
                "owner {}", owner
            );
        }
    }
}

#[test]
fn documents_without_a_field_count_as_empty_in_it() {
    let doc = |owner, body: &[&str]| Doc {
        owner,
        body: body.iter().copied().map(str::to_owned).collect(),
        tags: vec!["b".to_owned()],
        state: State::Live,
    };
    let bare = [doc(1, &[]), doc(1, &[]), doc(2, &[])];
    let shared = [shelf(&[doc(1, &["a", "b"]), doc(2, &["a"])]), shelf(&bare)];
    let alone = shared.clone().map(|shelf| {
        let own = shelf.into_iter().filter(|(_, doc)| doc.owner == 1);
        own.collect::<Shelf>()
    });
    let words = ["a", "b", "ab"].map(str::to_owned);
    assert_eq!(
        asked(&shared, Some(1), &words, 9),
        asked(&alone, None, &words, 9)
    );
}

#[test]
fn a_range_of_keys_is_a_range_of_docids() {
    let docs: Vec<Doc> = (0..400)
        .map(|n| Doc {
            owner: if n < 300 { 1 } else { 3 },
            body: vec!["a".to_owned()],
            tags: Vec::new(),
            state: State::Live,
        })
        .collect();
    let segment = Segment::open(image(&shelf(&docs))).unwrap();
    let place = |n: u16| [&[1][..], &n.to_be_bytes()].concat();
    let between = |start: &[u8], end: Option<&[u8]>| segment.docids_between(start, end).unwrap();
    assert_eq!(between(&[], None), 0..400);
    assert_eq!(between(&[1], Some(&[2])), 0..300);
    assert_eq!(between(&[2], Some(&[3])), 300..300, "no such keys");
    assert_eq!(between(&[3], None), 300..400);
    assert_eq!(between(&[4], None), 400..400, "past the last");
    assert_eq!(between(&[3], Some(&[1])), 300..300, "backwards");
    for n in [0, 1, 63, 64, 65, 127, 128, 200, 299] {
        let exactly = place(n);
        let after = [&exactly[..], &[0]].concat();
        let docid = u32::from(n);
        assert_eq!(
            between(&exactly, Some(&after)),
            docid..docid.saturating_add(1),
            "{n}"
        );
        assert_eq!(between(&after, None), docid.saturating_add(1)..400, "{n}");
    }
}
