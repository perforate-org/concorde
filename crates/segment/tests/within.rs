//! Views asked of some of a segment's documents alone: every answer must be what the segments of
//! those documents alone give, whatever else shares the segment.

#![expect(
    clippy::unwrap_used,
    reason = "test helpers over small known inputs; a broken helper should fail the test"
)]

use concorde_rank::Bm25Params;
use concorde_segment::{
    Analyzer, DeletedDocs, Document, Edits, Expansions, FieldId, FieldPart, FieldSpec, Found,
    Fuzzy, LengthNorms, LiveDocs, Matched, Phrase, PhraseQuery, Positions, Run, Schema, Segment,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hue {
    Plain,
    Vivid,
}

/// Which documents a query is asked of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    All,
    Owner(u8),
    Hue(Hue),
    Both(u8, Hue),
}

impl Of {
    const fn owner(self) -> Option<u8> {
        match self {
            Self::Owner(owner) | Self::Both(owner, _) => Some(owner),
            Self::All | Self::Hue(_) => None,
        }
    }

    const fn hue(self) -> Option<Hue> {
        match self {
            Self::Hue(hue) | Self::Both(_, hue) => Some(hue),
            Self::All | Self::Owner(_) => None,
        }
    }

    fn holds(self, doc: &Doc) -> bool {
        self.owner().is_none_or(|owner| doc.owner == owner)
            && self.hue().is_none_or(|hue| doc.hue == hue)
    }
}

/// A document of one of the owners that share a segment.
#[derive(Clone, Debug)]
struct Doc {
    owner: u8,
    /// Told apart from the others of its owner, among which it lies.
    hue: Hue,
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

/// The docids of the documents of `shelf` that `picked` says.
fn docids(shelf: &Shelf, picked: impl Fn(&Doc) -> bool) -> DeletedDocs {
    let numbered = (0..).zip(shelf);
    let picked = numbered.filter(|(_, (_, doc))| picked(doc));
    picked.map(|(docid, _)| docid).collect()
}

/// The documents of `shelves` that are `of` it alone.
fn alone(shelves: &[Shelf; 2], of: Of) -> [Shelf; 2] {
    shelves
        .clone()
        .map(|shelf| shelf.into_iter().filter(|(_, doc)| of.holds(doc)).collect())
}

/// What segments of `shelves` answer when asked `of` some of the documents they hold.
fn asked(shelves: &[Shelf], of: Of, words: &[String; 3], k: usize) -> Answers {
    let segments: Vec<Segment<Vec<u8>>> = shelves
        .iter()
        .map(|shelf| Segment::open(image(shelf)).unwrap())
        .collect();
    let gone: Vec<DeletedDocs> = shelves
        .iter()
        .map(|shelf| docids(shelf, |doc| doc.state == State::Deleted))
        .collect();
    let hidden: Vec<DeletedDocs> = shelves
        .iter()
        .map(|shelf| docids(shelf, |doc| of.hue().is_some_and(|hue| doc.hue != hue)))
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
    if of.hue().is_some() {
        for (view, hidden) in views.iter_mut().zip(&hidden) {
            *view = view.without(hidden);
        }
    }
    if let Some(owner) = of.owner() {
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

/// What segments of `shelves` answer when asked of their live documents alone, the plain ones of
/// which are not to be found: they count alone.
fn live(shelves: &[Shelf], words: &[String; 3], k: usize) -> Answers {
    let open = |shelf| Segment::open(image(shelf)).unwrap();
    let segments: Vec<Segment<Vec<u8>>> = shelves.iter().map(open).collect();
    let held: Vec<(LiveDocs, DeletedDocs)> = segments
        .iter()
        .zip(shelves)
        .map(|(segment, shelf)| {
            let mut live = LiveDocs::all_of(segment);
            for (docid, (_, doc)) in (0..).zip(shelf) {
                if doc.state == State::Deleted {
                    live.delete(segment, docid);
                    live.delete(segment, docid);
                }
            }
            live.delete(segment, segment.doc_count());
            let plain = docids(shelf, |doc| {
                doc.hue == Hue::Plain || doc.state == State::Deleted
            });
            (live, plain)
        })
        .collect();
    let views: Vec<View<'_, Vec<u8>>> = segments
        .iter()
        .zip(&held)
        .map(|(segment, (live, plain))| View::of_live(segment, live).hiding(plain))
        .collect();
    let run = |(at, segment): (usize, &Segment<_>)| Run::new(at, 0..segment.doc_count());
    let runs: Vec<Run> = segments.iter().enumerate().map(run).collect();
    answers(&views, &runs, words, k)
}

fn doc() -> impl Strategy<Value = Doc> {
    let words = |most| proptest::collection::vec("[ab]{1,3}", 0..most);
    let kind = (
        0_u8..3,
        proptest::bool::weighted(0.7),
        proptest::bool::weighted(0.2),
    );
    (kind, words(12), words(3)).prop_map(|((owner, vivid, gone), body, tags)| Doc {
        owner,
        hue: if vivid { Hue::Vivid } else { Hue::Plain },
        body,
        tags,
        state: if gone { State::Deleted } else { State::Live },
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    /// Enough documents for lists of several blocks.
    #[test]
    fn a_view_of_some_documents_answers_as_if_there_were_no_others(
        first in proptest::collection::vec(doc(), 1..500),
        second in proptest::collection::vec(doc(), 1..40),
        words in proptest::array::uniform3("[ab]{1,3}"),
        k in 1_usize..30,
    ) {
        let shared = [shelf(&first), shelf(&second)];
        let hues = [Hue::Plain, Hue::Vivid];
        let owned = (0..4).flat_map(|owner| {
            hues.map(|hue| Of::Both(owner, hue)).into_iter().chain([Of::Owner(owner)])
        });
        for of in owned.chain(hues.map(Of::Hue)) {
            prop_assert_eq!(
                asked(&shared, of, &words, k),
                asked(&alone(&shared, of), Of::All, &words, k),
                "{:?}", of
            );
        }
    }

    /// The plain ones count, and are deleted only as the query's own.
    #[test]
    fn live_documents_answer_as_if_none_had_been_deleted(
        first in proptest::collection::vec(doc(), 1..500),
        second in proptest::collection::vec(doc(), 1..40),
        words in proptest::array::uniform3("[ab]{1,3}"),
        k in 1_usize..30,
    ) {
        let held = [shelf(&first), shelf(&second)];
        let kept = held.clone().map(|shelf| -> Shelf {
            shelf.into_iter().filter(|(_, doc)| doc.state == State::Live).collect()
        });
        // Plain ones that are told of no more, though they count.
        let hidden = kept.map(|shelf| -> Shelf {
            let hide = |(key, doc): (_, Doc)| {
                let state = if doc.hue == Hue::Plain { State::Deleted } else { State::Live };
                (key, Doc { state, ..doc })
            };
            shelf.into_iter().map(hide).collect()
        });
        prop_assert_eq!(live(&held, &words, k), asked(&hidden, Of::All, &words, k));
    }
}

#[test]
fn documents_without_a_field_count_as_empty_in_it() {
    let doc = |owner, body: &[&str]| Doc {
        owner,
        hue: Hue::Plain,
        body: body.iter().copied().map(str::to_owned).collect(),
        tags: vec!["b".to_owned()],
        state: State::Live,
    };
    let bare = [doc(1, &[]), doc(1, &[]), doc(2, &[])];
    let shared = [shelf(&[doc(1, &["a", "b"]), doc(2, &["a"])]), shelf(&bare)];
    let of = Of::Owner(1);
    let words = ["a", "b", "ab"].map(str::to_owned);
    assert_eq!(
        asked(&shared, of, &words, 9),
        asked(&alone(&shared, of), Of::All, &words, 9)
    );
}

#[test]
fn a_range_of_keys_is_a_range_of_docids() {
    let docs: Vec<Doc> = (0..400)
        .map(|n| Doc {
            owner: if n < 300 { 1 } else { 3 },
            hue: Hue::Plain,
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
