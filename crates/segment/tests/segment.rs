//! Segments against a model: documents written, read back, merged and searched must agree with
//! the documents themselves, and damaged images must be errors, never panics.

#![expect(
    clippy::arithmetic_side_effects,
    clippy::unwrap_used,
    reason = "test helpers over small known inputs; a broken helper should fail the test"
)]

use concorde_index::Posting;
use concorde_rank::{B, Bm25, Bm25Params, CollectionStats, FieldNorm, Impacts, Norms};
use concorde_segment::{
    Analyzer, BuildError, CorruptSegment, DeletedDocs, Document, Edits, Expansions, FieldId,
    FieldSpec, Frequencies, Fuzzy, LengthNorms, Merge, MergeError, Phrase, PhraseError,
    PhraseQuery, PositionLists, Positions, Progress, Schema, Segment, SegmentWriter, Share, Source,
    Spool, SpoolError, Stream, View, Word, WordQuery, merge, search, search_phrase, search_words,
};
use proptest::prelude::*;
extern crate alloc;

use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use core::cell::Cell;

const BODY: FieldId = FieldId::new(0);
const TAGS: FieldId = FieldId::new(7);
/// The field that keeps positions.
const TEXT: FieldId = FieldId::new(4);
const FIELDS: [FieldId; 3] = [BODY, TEXT, TAGS];

fn schema() -> Schema {
    Schema::new([
        FieldSpec::new(BODY, Analyzer::new(1, 1)),
        FieldSpec::new(TEXT, Analyzer::new(1, 1)).with_positions(Positions::Kept),
        FieldSpec::new(TAGS, Analyzer::new(2, 3))
            .with_frequencies(Frequencies::Omitted)
            .with_norms(LengthNorms::Omitted),
    ])
    .unwrap()
}

/// A document of the model: its key and the units of each field.
#[derive(Clone, Debug)]
struct Doc {
    key: Vec<u8>,
    body: Vec<String>,
    tags: Vec<String>,
    /// Units at consecutive positions, the first at 0.
    text: Vec<String>,
}

impl Doc {
    fn document(&self) -> Document {
        let mut document = Document::new(self.key.clone());
        document.add(BODY, &self.body);
        document.add(TAGS, &self.tags);
        // Half the text one unit at a time, the rest at explicit positions: both continue.
        let (first, second) = self.text.split_at(self.text.len() >> 1);
        for unit in first {
            document.add(TEXT, [unit]);
        }
        document.add_at(TEXT, (u32::try_from(first.len()).unwrap()..).zip(second));
        document
    }

    fn units(&self, field: FieldId) -> &[String] {
        match field {
            BODY => &self.body,
            TEXT => &self.text,
            _ => &self.tags,
        }
    }

    /// The frequency the segment stores: capped at 255, and 1 for a field without frequencies.
    fn stored_tf(&self, field: FieldId, term: &str) -> u8 {
        if field == TAGS {
            1
        } else {
            u8::try_from(self.tf(field, term).min(255)).unwrap()
        }
    }

    /// Where `term` occurs in `field`.
    fn positions(&self, field: FieldId, term: &str) -> Vec<u32> {
        (0u32..)
            .zip(self.units(field))
            .filter(|(_, unit)| *unit == term)
            .map(|(position, _)| position)
            .collect()
    }

    /// Whether the text holds `phrase` as consecutive units.
    fn holds(&self, phrase: &[String]) -> bool {
        !phrase.is_empty()
            && self
                .text
                .windows(phrase.len())
                .any(|window| window == phrase)
    }

    fn tf(&self, field: FieldId, term: &str) -> u32 {
        let count = self
            .units(field)
            .iter()
            .filter(|unit| *unit == term)
            .count();
        u32::try_from(count).unwrap()
    }
}

fn wide(n: u32) -> usize {
    usize::try_from(n).unwrap()
}

fn long(n: usize) -> u64 {
    u64::try_from(n).unwrap()
}

fn write(docs: &[Doc]) -> Vec<u8> {
    let mut writer = SegmentWriter::new(schema());
    for doc in docs {
        writer.add(doc.document()).unwrap();
    }
    writer.finish().unwrap()
}

/// Docs sorted by key: the segment's docid order.
fn sorted(docs: &[Doc]) -> Vec<Doc> {
    let mut docs = docs.to_vec();
    docs.sort_by(|a, b| a.key.cmp(&b.key));
    docs
}

fn doc_strategy(keys: u32, vocab: usize) -> impl Strategy<Value = Doc> {
    let words = proptest::collection::vec(0..vocab, 0..12);
    // A small vocabulary, so phrases recur.
    let text = proptest::collection::vec(0..vocab.min(4), 0..16);
    (0..keys, words.clone(), words, text).prop_map(|(key, body, tags, text)| Doc {
        key: format!("doc/{key}").into_bytes(),
        body: body.into_iter().map(|w| format!("w{w}")).collect(),
        tags: tags.into_iter().map(|w| format!("t{w}")).collect(),
        text: text.into_iter().map(|w| format!("p{w}")).collect(),
    })
}

/// Documents with distinct keys.
fn docs_strategy(keys: u32, vocab: usize, max: usize) -> impl Strategy<Value = Vec<Doc>> {
    proptest::collection::vec(doc_strategy(keys, vocab), 0..max).prop_map(|docs| {
        let mut seen = BTreeSet::new();
        docs.into_iter()
            .filter(|d| seen.insert(d.key.clone()))
            .collect()
    })
}

/// Checks everything the segment says about `docs` against `docs`.
fn assert_reads_back(image: &[u8], docs: &[Doc]) {
    let segment = Segment::open(image).unwrap();
    segment.verify().unwrap();
    let docs = sorted(docs);
    assert_eq!(wide(segment.doc_count()), docs.len());
    assert_eq!(segment.schema(), schema());
    for (docid, doc) in (0u32..).zip(&docs) {
        assert_eq!(
            segment.key(docid).unwrap().as_deref(),
            Some(doc.key.as_slice())
        );
        assert_eq!(segment.docid(&doc.key).unwrap(), Some(docid));
    }
    assert_eq!(
        segment.key(u32::try_from(docs.len()).unwrap()).unwrap(),
        None
    );
    assert_eq!(segment.docid(b"doc/").unwrap(), None);
    assert_eq!(segment.docid(b"zzz").unwrap(), None);
    // The batch lookups agree with the single ones, on every other document and on all.
    let keys: Vec<Vec<u8>> = docs.iter().map(|d| d.key.clone()).collect();
    for step in [2, 1] {
        let docids: Vec<u32> = (0..segment.doc_count()).step_by(step).collect();
        let expected: Vec<Vec<u8>> = docids
            .iter()
            .map(|&n| keys.get(wide(n)).unwrap().clone())
            .collect();
        assert_eq!(segment.keys_of(&docids).unwrap(), expected);
        let mut probes: Vec<Vec<u8>> = vec![b"doc/".to_vec()];
        probes.extend(expected.iter().cloned());
        probes.push(b"zzz".to_vec());
        let mut found = vec![None];
        found.extend(docids.iter().map(|&n| Some(n)));
        found.push(None);
        assert_eq!(segment.docids_of(&probes).unwrap(), found);
    }
    assert_eq!(
        segment.keys_of(&[segment.doc_count()]).err(),
        Some(CorruptSegment::Order)
    );
    if segment.doc_count() > 1 {
        assert_eq!(segment.keys_of(&[1, 0]).err(), Some(CorruptSegment::Order));
    }
    for field in FIELDS {
        let lengths: Vec<u32> = docs
            .iter()
            .map(|d| u32::try_from(d.units(field).len()).unwrap())
            .collect();
        assert_eq!(segment.lengths(field).unwrap(), lengths);
        let stats = segment.field(field).unwrap();
        let total: u64 = lengths.iter().map(|&l| u64::from(l)).sum();
        assert_eq!(
            stats.collection(),
            CollectionStats::new(long(docs.len()), total)
        );
        assert_eq!(
            wide(stats.with_field()),
            lengths.iter().filter(|&&l| l > 0).count()
        );
        let vocabulary: BTreeSet<&String> = docs.iter().flat_map(|d| d.units(field)).collect();
        assert_eq!(wide(stats.terms()), vocabulary.len());
        for term in vocabulary {
            let expected: Vec<Posting> = (0u32..)
                .zip(&docs)
                .filter(|(_, d)| d.tf(field, term) > 0)
                .map(|(docid, d)| Posting::new(docid, d.stored_tf(field, term)))
                .collect();
            let postings = segment.term(field, term.as_bytes()).unwrap().unwrap();
            assert_eq!(wide(postings.df()), expected.len());
            assert_eq!(postings.postings().unwrap(), expected, "{term}");
            let positions = postings.positions().unwrap();
            assert_eq!(positions.is_some(), field == TEXT);
            let read: Vec<Vec<u32>> = positions.iter().flat_map(every_entry).collect();
            let wanted: Vec<Vec<u32>> = expected
                .iter()
                .filter(|_| field == TEXT)
                .map(|posting| {
                    let doc = docs.get(wide(posting.docid())).unwrap();
                    doc.positions(field, term)
                })
                .collect();
            assert_eq!(read, wanted, "{term}");
        }
        assert!(segment.term(field, b"absent").unwrap().is_none());
    }
    assert!(segment.field(FieldId::new(3)).is_none());
    assert!(segment.term(FieldId::new(3), b"w1").unwrap().is_none());
}

/// Every live document matching any of `terms`, scored exhaustively from the model, best first.
fn oracle(
    segments: &[(Vec<Doc>, BTreeSet<Vec<u8>>)],
    field: FieldId,
    terms: &[&str],
    k: usize,
) -> Vec<(u32, Vec<u8>)> {
    oracle_where(segments, field, terms, k, |doc| {
        terms.iter().any(|t| doc.tf(field, t) > 0)
    })
}

/// [`oracle`] over the live documents `matches` accepts.
fn oracle_where(
    segments: &[(Vec<Doc>, BTreeSet<Vec<u8>>)],
    field: FieldId,
    terms: &[&str],
    k: usize,
    matches: impl Fn(&Doc) -> bool,
) -> Vec<(u32, Vec<u8>)> {
    let docs: Vec<&Doc> = segments.iter().flat_map(|(docs, _)| docs).collect();
    let total: u64 = docs.iter().map(|d| long(d.units(field).len())).sum();
    let params = if field == TAGS {
        Bm25Params::new(Bm25Params::default().k1(), B::from_thousandths(0).unwrap())
    } else {
        Bm25Params::default()
    };
    let bm25 = Bm25::new(params, CollectionStats::new(long(docs.len()), total));
    let empty = Impacts::new(&[]).unwrap();
    let mut ranked = Vec::new();
    for (segment, deleted) in segments {
        let segment = sorted(segment);
        let norms: Vec<u8> = segment
            .iter()
            .map(|d| FieldNorm::from_len(u32::try_from(d.units(field).len()).unwrap()).to_byte())
            .collect();
        for (docid, doc) in (0u32..).zip(&segment) {
            if deleted.contains(&doc.key) || !matches(doc) {
                continue;
            }
            let score = terms
                .iter()
                .filter(|term| doc.tf(field, term) > 0)
                .map(|term| {
                    let df = long(docs.iter().filter(|d| d.tf(field, term) > 0).count());
                    let scorer = bm25.term(df, Norms::new(&norms), empty);
                    let posting = Posting::new(docid, doc.stored_tf(field, term));
                    concorde_index::Scorer::score(&scorer, posting)
                })
                .fold(0u32, u32::saturating_add);
            ranked.push((score, doc.key.clone()));
        }
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(k);
    ranked
}

#[test]
fn large_segments_span_blocks_and_store_impacts() {
    // 600 documents: three key blocks; a term in every document: a list of five posting
    // blocks with a stored impact table; long terms: many dictionary blocks.
    let docs: Vec<Doc> = (0..600)
        .map(|n| Doc {
            key: format!("k{n:05}").into_bytes(),
            body: (0..=(n % 7))
                .map(|i| {
                    if i == 0 {
                        "common".to_owned()
                    } else {
                        format!("{:0>40}", n * 7 + i)
                    }
                })
                .collect(),
            tags: vec![format!("t{}", n % 3)],
            text: vec![],
        })
        .collect();
    let image = write(&docs);
    assert_reads_back(&image, &docs);
    let segment = Segment::open(&image).unwrap();
    let none = DeletedDocs::new();
    let hits = search(
        &[View::new(&segment, &none)],
        BODY,
        &[b"common"],
        Bm25Params::default(),
        3,
    )
    .unwrap();
    // The shortest documents (one unit) rank first, ties by key.
    let keys: Vec<&[u8]> = hits.iter().map(concorde_segment::Found::key).collect();
    assert_eq!(keys, [&b"k00000"[..], b"k00007", b"k00014"]);
}

/// Storage that copies each range out, as a file or stable memory does, and counts the bytes.
struct Copying {
    image: Vec<u8>,
    read: Cell<usize>,
}

impl Source for Copying {
    fn size(&self) -> usize {
        self.image.len()
    }

    fn read(&self, offset: usize, len: usize) -> Cow<'_, [u8]> {
        self.read.set(self.read.get() + len);
        Cow::Owned(self.image.get(offset..offset + len).unwrap().to_vec())
    }
}

#[test]
fn copying_sources_read_only_what_a_query_needs() {
    let docs: Vec<Doc> = (0..20_000)
        .map(|n| Doc {
            key: format!("k{n:05}").into_bytes(),
            body: vec![format!("w{}", n % 4000), format!("{:0>30}", n)],
            tags: vec![],
            text: vec![],
        })
        .collect();
    let image = write(&docs);
    let copying = Copying {
        image: image.clone(),
        read: Cell::new(0),
    };
    let (borrowed, copied) = (
        Segment::open(image.as_slice()).unwrap(),
        Segment::open(&copying).unwrap(),
    );
    let none = DeletedDocs::new();
    let opened = copying.read.get();
    let ranked = |terms: &[&[u8]]| {
        let expected = search(
            &[View::new(&borrowed, &none)],
            BODY,
            terms,
            Bm25Params::default(),
            5,
        );
        let found = search(
            &[View::new(&copied, &none)],
            BODY,
            terms,
            Bm25Params::default(),
            5,
        );
        assert_eq!(found, expected);
    };
    ranked(&[b"w7", b"w8"]);
    // A dictionary block per term (4 KiB each), two short lists and the hits' key blocks: a
    // sliver of the image, whatever its size.
    let query = copying.read.get() - opened;
    assert!(query < 16 * 1024, "{query} of {} bytes", image.len());
    assert_eq!(copied.verify(), Ok(()));
    let merged = merge(&[View::new(&copied, &none)]).unwrap();
    assert_eq!(merged, image);
}

/// The five-letter word over `a..=h` numbered `n`.
fn five_letters(n: u32) -> String {
    (0..5)
        .rev()
        .map(|digit| char::from(b'a' + u8::try_from((n >> (3 * digit)) & 7).unwrap()))
        .collect()
}

/// The keys of the documents whose body is one of `words`, in key order.
fn wanted_among(docs: &[Doc], words: &[&str]) -> Vec<Vec<u8>> {
    docs.iter()
        .filter(|doc| {
            doc.body
                .first()
                .is_some_and(|word| words.contains(&word.as_str()))
        })
        .map(|doc| doc.key.clone())
        .collect()
}

#[test]
fn expansions_read_only_the_dictionary_blocks_that_may_hold_their_terms() {
    // Every five-letter word over a..=h, one per document: some two hundred dictionary blocks,
    // then as many blocks of tags, which no walk over the body reads.
    let docs: Vec<Doc> = (0..32_768)
        .map(|n| Doc {
            key: format!("k{n:05}").into_bytes(),
            body: vec![five_letters(n)],
            tags: vec![format!("t{n:05}")],
            text: vec![],
        })
        .collect();
    let copying = Copying {
        image: write(&docs),
        read: Cell::new(0),
    };
    let segment = Segment::open(&copying).unwrap();
    let none = DeletedDocs::new();
    let views = [View::new(&segment, &none)];
    let ranked = |word: Word<'_>, limit: u16| {
        let before = copying.read.get();
        let expansions = Expansions::new(core::num::NonZeroU16::new(limit).unwrap());
        let query = WordQuery::new([word]).with_expansions(expansions);
        let found = search_words(&views, BODY, &query, Bm25Params::default(), 40_000).unwrap();
        let mut keys: Vec<Vec<u8>> = found.iter().map(|hit| hit.key().to_vec()).collect();
        keys.sort();
        (keys, copying.read.get() - before)
    };
    let at = |pattern: &str, edits: usize| -> Vec<Vec<u8>> {
        docs.iter()
            .filter(|doc| edit_distance(pattern, &doc.body[0]) == edits)
            .map(|doc| doc.key.clone())
            .collect()
    };
    let (everything, _) = ranked(Word::Prefix(b""), u16::MAX);
    assert_eq!(everything.len(), 32_768);
    // A word the dictionary has stands for itself; one it lacks for its nearest terms.
    let (itself, _) = ranked(Word::Fuzzy(Fuzzy::new("abcda", Edits::One)), u16::MAX);
    assert_eq!(itself, at("abcda", 0));
    let (fuzzy, _) = ranked(Word::Fuzzy(Fuzzy::new("abcdx", Edits::Two)), u16::MAX);
    assert_eq!(fuzzy, at("abcdx", 1));
    assert_eq!(fuzzy.len(), 8);
    let (two, _) = ranked(Word::Fuzzy(Fuzzy::new("dcbxy", Edits::Two)), u16::MAX);
    assert_eq!(two, at("dcbxy", 2));
    let (none, _) = ranked(Word::Fuzzy(Fuzzy::new("dcbxy", Edits::One)), u16::MAX);
    assert_eq!(none, Vec::<Vec<u8>>::new());
    let (prefix, _) = ranked(Word::Prefix(b"cad"), u16::MAX);
    assert_eq!(prefix.len(), 64);
    assert!(prefix.iter().all(|key| at("cad", 2).contains(key)));
    // Keeping one term, a walk reads the dictionary blocks it visits and one posting list.
    let (_, dictionary) = ranked(Word::Prefix(b""), 1);
    let (_, fuzzy_walk) = ranked(Word::Fuzzy(Fuzzy::new("abcdx", Edits::One)), 1);
    let (_, prefix_walk) = ranked(Word::Prefix(b"cad"), 1);
    // Seeking past the starts no term within the edits can have skips most blocks.
    assert!(fuzzy_walk * 4 < dictionary, "{fuzzy_walk} of {dictionary}");
    let (_, last_walk) = ranked(Word::Fuzzy(Fuzzy::new("hhhhx", Edits::One)), 1);
    assert!(last_walk * 4 < dictionary, "{last_walk} of {dictionary}");
    assert!(
        prefix_walk * 8 < dictionary,
        "{prefix_walk} of {dictionary}"
    );
    let (beyond, _) = ranked(
        Word::Fuzzy(Fuzzy::new("abcdx", Edits::One).from_term(b"abcdf")),
        u16::MAX,
    );
    assert_eq!(beyond, wanted_among(&docs, &["abcdf", "abcdg", "abcdh"]));
    // An upper bound ends the walk, and keeps a word past it from standing for itself.
    let (before, _) = ranked(
        Word::Fuzzy(Fuzzy::new("abcdx", Edits::One).before_term(b"abcdg")),
        u16::MAX,
    );
    assert_eq!(
        before,
        wanted_among(
            &docs,
            &["abcda", "abcdb", "abcdc", "abcdd", "abcde", "abcdf"]
        )
    );
    let (shy, _) = ranked(
        Word::Fuzzy(Fuzzy::new("hhhhh", Edits::One).before_term(b"hhhhh")),
        u16::MAX,
    );
    let below: Vec<Vec<u8>> = docs
        .iter()
        .filter(|doc| {
            doc.body
                .first()
                .is_some_and(|word| word.as_str() < "hhhhh" && edit_distance("hhhhh", word) == 1)
        })
        .map(|doc| doc.key.clone())
        .collect();
    assert_eq!(shy.len(), 35);
    assert_eq!(shy, below);
    let (itself_below, _) = ranked(
        Word::Fuzzy(Fuzzy::new("abcda", Edits::One).before_term(b"b")),
        u16::MAX,
    );
    assert_eq!(itself_below, at("abcda", 0));
    // The first tags share a block with the last body words; a walk starts in that block.
    let tags = WordQuery::new([Word::Prefix(b"t0000")]);
    let found = search_words(&views, TAGS, &tags, Bm25Params::default(), 100).unwrap();
    assert_eq!(found.len(), 10);
}

#[test]
fn writer_and_schema_errors() {
    let mut writer = SegmentWriter::new(schema());
    assert!(writer.is_empty());
    writer.add(Document::new(*b"a")).unwrap();
    assert!(!writer.is_empty());
    writer.add(Document::new(*b"c")).unwrap();
    assert_eq!(writer.len(), 2);
    assert_eq!(
        writer.add(Document::new(*b"a")),
        Err(BuildError::DuplicateKey(b"a".to_vec()))
    );
    let mut stray = Document::new(*b"b");
    stray.add(FieldId::new(9), ["x"]);
    assert_eq!(
        writer.add(stray),
        Err(BuildError::UnknownField(FieldId::new(9)))
    );
    let image = writer.finish().unwrap();
    let empty = |key: &[u8]| Doc {
        key: key.to_vec(),
        body: vec![],
        tags: vec![],
        text: vec![],
    };
    assert_reads_back(&image, &[empty(b"a"), empty(b"c")]);
    assert_eq!(merge::<&[u8]>(&[]), Err(MergeError::NoInputs));
    let other =
        SegmentWriter::new(Schema::new([FieldSpec::new(BODY, Analyzer::new(1, 2))]).unwrap())
            .finish()
            .unwrap();
    let (a, b) = (
        Segment::open(&image).unwrap(),
        Segment::open(&other).unwrap(),
    );
    let none = DeletedDocs::new();
    assert_eq!(
        merge(&[View::new(&a, &none), View::new(&b, &none)]),
        Err(MergeError::SchemaMismatch)
    );
}

/// `image` with the first occurrence of `from` replaced by `to`.
fn patched(image: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let at = image
        .windows(from.len())
        .position(|window| window == from)
        .unwrap();
    let mut out = image.to_vec();
    out.get_mut(at..at + to.len()).unwrap().copy_from_slice(to);
    out
}

#[test]
fn out_of_order_entries_are_errors() {
    let docs = [
        Doc {
            key: b"kq1".to_vec(),
            body: vec!["zx1".into()],
            tags: vec![],
            text: vec![],
        },
        Doc {
            key: b"kq2".to_vec(),
            body: vec!["zx2".into()],
            tags: vec![],
            text: vec![],
        },
    ];
    let image = write(&docs);
    // The second key, front-coded as "shares 2, then `2`", repeats the first. It is the last
    // key, which opening reads.
    let keys = patched(&image, &[2, 1, b'2'], &[2, 1, b'1']);
    assert_eq!(Segment::open(&keys).err(), Some(CorruptSegment::Order));
    // A key sharing more than the previous key holds.
    let shared = patched(&image, &[2, 1, b'2'], &[9, 1, b'2']);
    assert_eq!(Segment::open(&shared).err(), Some(CorruptSegment::Order));
    // The same for the second term: field 0's key "\0\0zx2" shares four bytes.
    let terms = patched(&image, &[4, 1, b'2'], &[4, 1, b'1']);
    let segment = Segment::open(&terms).unwrap();
    assert_eq!(
        segment.term(BODY, b"zx2").unwrap_err(),
        CorruptSegment::Order
    );
    let shared = patched(&image, &[4, 1, b'2'], &[9, 1, b'2']);
    let segment = Segment::open(&shared).unwrap();
    assert_eq!(
        segment.term(BODY, b"zx2").unwrap_err(),
        CorruptSegment::Order
    );
}

#[test]
fn hits_of_several_segments_order_by_score_before_key() {
    let doc = |key: &[u8], body: &[&str]| Doc {
        key: key.to_vec(),
        body: body.iter().map(|unit| (*unit).to_owned()).collect(),
        tags: vec![],
        text: vec![],
    };
    // The lower key scores lower: a long document in the first segment, a short one in the
    // second. Equal scores, one per segment, then order by key.
    let first = write(&[doc(b"a", &["x", "y", "y", "y", "y"]), doc(b"c", &["x"])]);
    let second = write(&[doc(b"b", &["x"]), doc(b"d", &["x", "y", "y", "y", "y"])]);
    let (first, second) = (
        Segment::open(&first).unwrap(),
        Segment::open(&second).unwrap(),
    );
    let none = DeletedDocs::new();
    let views = [View::new(&first, &none), View::new(&second, &none)];
    let found = search(&views, BODY, &[b"x"], Bm25Params::default(), 10).unwrap();
    let keys: Vec<&[u8]> = found.iter().map(concorde_segment::Found::key).collect();
    assert_eq!(keys, [&b"b"[..], b"c", b"a", b"d"]);
    assert!(found.windows(2).all(|w| w[0].score() >= w[1].score()));
    // A cut inside the tie keeps the lower key.
    let top = search(&views, BODY, &[b"x"], Bm25Params::default(), 1).unwrap();
    assert_eq!(
        top.iter()
            .map(concorde_segment::Found::key)
            .collect::<Vec<_>>(),
        [&b"b"[..]]
    );
}

#[test]
fn weak_words_drop_out_while_common_and_others_remain() {
    let doc = |key: u8, body: &[&str]| Doc {
        key: vec![key],
        body: body.iter().map(|unit| (*unit).to_owned()).collect(),
        tags: vec![],
        text: vec![],
    };
    // Twenty documents over two segments: `of` in three (more than a tenth), `in` in two (a
    // tenth exactly, one per segment), `cat` and `dog` in one each.
    let body = |key: u8| -> &[&str] {
        match key {
            0 => &["of", "cat"],
            1 | 11 => &["of"],
            2 | 12 => &["in"],
            3 => &["dog"],
            _ => &["filler"],
        }
    };
    let first = write(&(0..10).map(|key| doc(key, body(key))).collect::<Vec<_>>());
    let second = write(&(10..20).map(|key| doc(key, body(key))).collect::<Vec<_>>());
    let (first, second) = (
        Segment::open(&first).unwrap(),
        Segment::open(&second).unwrap(),
    );
    let none = DeletedDocs::new();
    let views = [View::new(&first, &none), View::new(&second, &none)];
    let keys = |words: &[Word<'_>]| -> BTreeSet<u8> {
        let query = WordQuery::new(words.iter().copied());
        search_words(&views, BODY, &query, Bm25Params::default(), 20)
            .unwrap()
            .iter()
            .map(|hit| hit.key()[0])
            .collect()
    };
    let set = |keys: &[u8]| keys.iter().copied().collect::<BTreeSet<u8>>();
    let tenth = Share::percent(10);
    // Common beside another word: left out, as if never asked for.
    assert_eq!(
        keys(&[Word::Weak(b"of", tenth), Word::Exact(b"cat")]),
        set(&[0])
    );
    // A tenth exactly is not common.
    assert_eq!(
        keys(&[Word::Weak(b"in", tenth), Word::Exact(b"dog")]),
        set(&[2, 3, 12])
    );
    // Alone, or beside only common weak words, it counts.
    assert_eq!(keys(&[Word::Weak(b"of", tenth)]), set(&[0, 1, 11]));
    // A word of the query that matches nothing still remains: the common one stays out.
    assert_eq!(
        keys(&[Word::Weak(b"of", tenth), Word::Exact(b"absent")]),
        set(&[])
    );
    // Each word has its own share.
    assert_eq!(
        keys(&[Word::Weak(b"of", Share::percent(15)), Word::Exact(b"cat")]),
        set(&[0, 1, 11])
    );
    assert_eq!(
        keys(&[Word::Weak(b"of", Share::percent(100)), Word::Exact(b"cat")]),
        set(&[0, 1, 11])
    );
    assert_eq!(
        keys(&[Word::Weak(b"of", Share::percent(0)), Word::Exact(b"dog")]),
        set(&[3])
    );
    assert_eq!(Share::percent(30).get(), 30);
    // Highlighting marks it all the same.
    assert!(Word::Weak(b"of", tenth).matches(b"of"));
    assert!(!Word::Weak(b"of", tenth).matches(b"off"));
}

#[test]
fn phrases_need_positions_and_respect_the_analyzer_positions() {
    let doc = |key: &[u8], text: &[&str]| Doc {
        key: key.to_vec(),
        body: text.iter().map(|unit| (*unit).to_owned()).collect(),
        tags: vec![],
        text: text.iter().map(|unit| (*unit).to_owned()).collect(),
    };
    let image = write(&[doc(b"a", &["x", "y", "z"]), doc(b"b", &["y", "x"])]);
    let segment = Segment::open(&image).unwrap();
    let none = DeletedDocs::new();
    let views = [View::new(&segment, &none)];
    let keys = |phrase: &Phrase| -> Vec<Vec<u8>> {
        search_phrase(
            &views,
            TEXT,
            &phrase.clone().into(),
            Bm25Params::default(),
            10,
        )
        .unwrap()
        .iter()
        .map(|found| found.key().to_vec())
        .collect()
    };
    assert_eq!(keys(&Phrase::consecutive(["x", "y"])), [b"a".to_vec()]);
    assert_eq!(keys(&Phrase::consecutive(["y", "x"])), [b"b".to_vec()]);
    // A gap of one position between x and z.
    assert_eq!(keys(&Phrase::new([(10, "x"), (12, "z")])), [b"a".to_vec()]);
    let nothing: Vec<Vec<u8>> = Vec::new();
    assert_eq!(keys(&Phrase::consecutive(["x", "z"])), nothing);
    assert_eq!(keys(&Phrase::consecutive(["x", "absent"])), nothing);
    assert_eq!(keys(&Phrase::consecutive::<&str>([])), nothing);
    assert_eq!(
        search_phrase(
            &views,
            TEXT,
            &Phrase::consecutive(["x"]).into(),
            Bm25Params::default(),
            0
        )
        .unwrap()
        .iter()
        .map(|found| found.key().to_vec())
        .collect::<Vec<_>>(),
        nothing
    );
    assert_eq!(
        search_phrase(
            &views,
            FieldId::new(5),
            &Phrase::consecutive(["x"]).into(),
            Bm25Params::default(),
            3
        )
        .unwrap()
        .iter()
        .map(|found| found.key().to_vec())
        .collect::<Vec<_>>(),
        nothing
    );
    let refused = search_phrase(
        &views,
        BODY,
        &Phrase::consecutive(["x"]).into(),
        Bm25Params::default(),
        3,
    );
    assert_eq!(refused, Err(PhraseError::NoPositions(BODY)));
    assert_eq!(
        refused.unwrap_err().to_string(),
        "field 0 keeps no positions"
    );
    assert_eq!(
        PhraseError::Corrupt(CorruptSegment::Checksum).to_string(),
        "segment checksum mismatch"
    );
}

#[test]
fn units_at_one_position_all_match_there() {
    // Units an analyzer places at one position (a word and its parts) all match there.
    let none = DeletedDocs::new();
    let mut document = Document::new(*b"c");
    document.add_at(TEXT, [(0, "tokyo"), (0, "to"), (1, "kyo"), (2, "tower")]);
    let mut writer = SegmentWriter::new(schema());
    writer.add(document).unwrap();
    let image = writer.finish().unwrap();
    let segment = Segment::open(&image).unwrap();
    let views = [View::new(&segment, &none)];
    let matches = |phrase: &Phrase| {
        search_phrase(
            &views,
            TEXT,
            &phrase.clone().into(),
            Bm25Params::default(),
            1,
        )
        .unwrap()
        .len()
    };
    assert_eq!(matches(&Phrase::consecutive(["tokyo", "kyo"])), 1);
    assert_eq!(
        matches(&Phrase::new([(0, "to"), (0, "tokyo"), (2, "tower")])),
        1
    );
    assert_eq!(matches(&Phrase::consecutive(["tokyo", "tower"])), 0);
    assert_eq!(segment.lengths(TEXT).unwrap(), [4]);
    let postings = segment.term(TEXT, b"kyo").unwrap().unwrap();
    assert!(format!("{postings:?}").contains("Stored { span"));
}

#[test]
fn phrase_queries_require_every_phrase_and_score_the_other_terms() {
    let doc = |key: &[u8], text: &[&str]| Doc {
        key: key.to_vec(),
        body: vec![],
        tags: vec![],
        text: text.iter().map(|unit| (*unit).to_owned()).collect(),
    };
    let image = write(&[
        doc(b"a", &["x", "y", "z"]),
        doc(b"b", &["x", "y", "w"]),
        doc(b"c", &["w", "z"]),
    ]);
    let segment = Segment::open(&image).unwrap();
    let none = DeletedDocs::new();
    let views = [View::new(&segment, &none)];
    let ranked = |query: &PhraseQuery| -> Vec<(Vec<u8>, u32)> {
        search_phrase(&views, TEXT, query, Bm25Params::default(), 10)
            .unwrap()
            .iter()
            .map(|found| (found.key().to_vec(), found.score()))
            .collect()
    };
    let xy = || Phrase::consecutive(["x", "y"]);
    let alone = ranked(&xy().into());
    let with_w = ranked(&PhraseQuery::new([xy()], ["w", "absent"]));
    // `w` does not admit `c`, which lacks the phrase, but lifts `b` above `a`.
    let keys: Vec<&[u8]> = with_w.iter().map(|(key, _)| key.as_slice()).collect();
    assert_eq!(keys, [&b"b"[..], b"a"]);
    assert_eq!(with_w[1].1, alone[0].1);
    assert!(with_w[0].1 > alone[1].1);
    // Two phrases: both must hold.
    let both = ranked(&PhraseQuery::new(
        [xy(), Phrase::consecutive(["y", "z"])],
        ["w"],
    ));
    assert_eq!(both.len(), 1);
    assert_eq!(both[0].0, b"a");
    let no_phrase: [Phrase; 0] = [];
    let without = PhraseQuery::new(no_phrase, ["x"]);
    assert!(without.is_empty());
    assert!(!PhraseQuery::new([xy()], ["x"]).is_empty());
    assert_eq!(ranked(&without), []);
    // Prefix and fuzzy words score as the terms they expand to.
    let prefix = ranked(&PhraseQuery::with_words(
        [xy()],
        WordQuery::new([
            Word::Prefix(b"w"),
            Word::Fuzzy(Fuzzy::new("absent", Edits::One)),
        ]),
    ));
    assert_eq!(prefix, with_w);
    let fuzzy = ranked(&PhraseQuery::with_words(
        [xy()],
        WordQuery::new([Word::Fuzzy(Fuzzy::new("zz", Edits::One))]),
    ));
    let keys: Vec<&[u8]> = fuzzy.iter().map(|(key, _)| key.as_slice()).collect();
    assert_eq!(keys, [&b"a"[..], b"b"]);
}

#[test]
fn errors_and_handles_describe_themselves() {
    assert_eq!(
        CorruptSegment::Checksum.to_string(),
        "segment checksum mismatch"
    );
    assert_eq!(
        CorruptSegment::UnsupportedOptions {
            field: TAGS,
            options: 4
        }
        .to_string(),
        "field 7 sets unsupported options 0x04"
    );
    assert_eq!(
        BuildError::UnknownField(TAGS).to_string(),
        "field 7 is not in the schema"
    );
    assert_eq!(
        BuildError::TooManyDocuments.to_string(),
        "too many documents for one segment"
    );
    assert_eq!(MergeError::NoInputs.to_string(), "no segments to merge");
    assert_eq!(
        MergeError::Corrupt(CorruptSegment::Order).to_string(),
        "merge input: segment entries out of order"
    );
    let document = Document::new(*b"key");
    assert_eq!(document.key(), b"key");
    let image = write(&[]);
    let segment = Segment::open(&image).unwrap();
    let none = DeletedDocs::new();
    let view = View::new(&segment, &none);
    assert!(format!("{view:?}").starts_with("View"));
    assert!(!view.is_deleted(0));
}

#[test]
fn damaged_headers_are_errors() {
    let image = write(&[Doc {
        key: b"a".to_vec(),
        body: vec!["x".into()],
        tags: vec![],
        text: vec![],
    }]);
    assert_eq!(
        Segment::open(&[][..]).unwrap_err(),
        CorruptSegment::BadMagic
    );
    // The header follows the sections: 62 bytes, then 35 per field, then the 14-byte footer.
    let header = image.len() - 14 - (62 + 35 * 3);
    let mut format = image.clone();
    format[header + 4] = 9;
    assert_eq!(
        Segment::open(&format).unwrap_err(),
        CorruptSegment::UnsupportedFormat { format: 9 }
    );
    let mut options = image.clone();
    options[header + 62 + 2] = 1 << 3;
    assert_eq!(
        Segment::open(&options).unwrap_err(),
        CorruptSegment::UnsupportedOptions {
            field: BODY,
            options: 1 << 3
        }
    );
    let mut flipped = image.clone();
    // The last byte of the last lengths, which opening does not read.
    flipped[header - 1] ^= 1;
    let segment = Segment::open(&flipped).unwrap();
    assert_eq!(segment.verify(), Err(CorruptSegment::Checksum));
    let mut footer = image.clone();
    footer[image.len() - 14] = 2;
    assert!(Segment::open(&footer).is_err());
    let mut longer = image;
    longer.insert(0, 0);
    assert!(Segment::open(&longer).is_err());
}

/// Streams in memory that, like a file or stable memory, keep what lies past a write: a step
/// replayed from an older state overwrites its own bytes. It refuses writes once `room` bytes
/// are written, if set.
#[derive(Clone, Debug, Default)]
struct Storage {
    streams: BTreeMap<u32, Vec<u8>>,
    room: Option<usize>,
}

impl Spool for Storage {
    fn write(&mut self, stream: Stream, offset: u64, bytes: &[u8]) -> Result<(), SpoolError> {
        if let Some(room) = self.room.as_mut() {
            *room = room.checked_sub(bytes.len()).ok_or(SpoolError::new())?;
        }
        let held = self.streams.entry(stream.get()).or_default();
        // Writes never leave a gap.
        let at = usize::try_from(offset)
            .ok()
            .filter(|&at| at <= held.len())
            .ok_or(SpoolError::new())?;
        let end = at + bytes.len();
        if held.len() < end {
            held.resize(end, 0);
        }
        held.get_mut(at..end)
            .ok_or(SpoolError::new())?
            .copy_from_slice(bytes);
        Ok(())
    }

    fn read(&self, stream: Stream, offset: u64, len: usize) -> Cow<'_, [u8]> {
        let at = usize::try_from(offset).unwrap();
        let held = self
            .streams
            .get(&stream.get())
            .map_or(&[][..], Vec::as_slice);
        Cow::Borrowed(held.get(at..at + len).unwrap())
    }
}

impl Storage {
    fn image(&self, len: u64) -> Vec<u8> {
        let len = usize::try_from(len).unwrap();
        self.streams
            .get(&Stream::IMAGE.get())
            .unwrap()
            .get(..len)
            .unwrap()
            .to_vec()
    }
}

/// Runs `job` to its end, `stops` saying how many questions each step answers yes before it
/// answers no (yes ever after once they run out). Between steps the job is saved and taken up
/// again; where `replays` says, a step is run twice from the same saved state, as after a crash.
fn run_in_steps<S: Source>(
    views: &[View<'_, S>],
    storage: &mut Storage,
    stops: &[u32],
    replays: &[bool],
) -> (Vec<u8>, usize) {
    let mut state = Merge::new(views).unwrap().state();
    let mut taken = 0;
    loop {
        let schedule = stops.get(taken).copied();
        let answers = |yes: u32| {
            let asked = Cell::new(0u32);
            move || {
                asked.set(asked.get() + 1);
                asked.get() <= yes
            }
        };
        if replays.get(taken).copied().unwrap_or(false) {
            let mut crashed = Merge::from_state(&state).unwrap();
            let _ = crashed
                .step(views, storage, answers(schedule.unwrap_or(u32::MAX)))
                .unwrap();
        }
        let mut job = Merge::from_state(&state).unwrap();
        assert_eq!(job.state(), state, "a state round-trips");
        let progress = job
            .step(views, storage, answers(schedule.unwrap_or(u32::MAX)))
            .unwrap();
        taken += 1;
        state = job.state();
        if let Progress::Done(len) = progress {
            // Done stays done.
            assert_eq!(job.step(views, storage, || false).unwrap(), progress);
            let mut again = Merge::from_state(&job.state()).unwrap();
            assert_eq!(again.step(views, storage, || false).unwrap(), progress);
            return (storage.image(len), taken);
        }
    }
}

/// Segments of `inputs` with each input's `deleted` flags as deletions, and the documents that
/// survive a merge of them.
fn inputs_with_survivors(
    inputs: &[(Vec<Doc>, Vec<bool>)],
) -> (Vec<Vec<u8>>, Vec<DeletedDocs>, Vec<Doc>) {
    let images: Vec<Vec<u8>> = inputs.iter().map(|(docs, _)| write(docs)).collect();
    let mut survivors: BTreeMap<Vec<u8>, Doc> = BTreeMap::new();
    let deletions: Vec<DeletedDocs> = inputs
        .iter()
        .map(|(docs, deleted)| {
            let mut set = DeletedDocs::new();
            for (docid, doc) in (0u32..).zip(sorted(docs)) {
                if deleted.get(wide(docid)).copied().unwrap_or(false) {
                    set.insert(docid);
                } else {
                    // Newer inputs come later and replace older live documents.
                    let _older = survivors.insert(doc.key.clone(), doc);
                }
            }
            set
        })
        .collect();
    (images, deletions, survivors.into_values().collect())
}

#[test]
fn merges_stopped_at_every_question_write_what_the_writer_writes() {
    // Three inputs of a few thousand documents, overlapping keys and a fifth deleted: many
    // key blocks, dictionary blocks and long lists, so every stage stops many times.
    let inputs: Vec<(Vec<Doc>, Vec<bool>)> = (0..3u32)
        .map(|input| {
            let docs: Vec<Doc> = (0..2500u32)
                .map(|n| {
                    let key = n * 3 + input * 1000;
                    Doc {
                        key: format!("doc/{key:06}").into_bytes(),
                        body: (0..(n % 7 + 2))
                            .map(|w| format!("w{}", (n * 31 + w * 17 + input) % 900))
                            .collect(),
                        tags: (0..(n % 3)).map(|t| format!("t{}", (n + t) % 5)).collect(),
                        text: (0..=(n % 5))
                            .map(|w| format!("p{}", (n + w * input) % 40))
                            .collect(),
                    }
                })
                .collect();
            let deleted = (0..2500u32).map(|n| (n + input) % 5 == 0).collect();
            (docs, deleted)
        })
        .collect();
    let (images, deletions, survivors) = inputs_with_survivors(&inputs);
    let segments: Vec<Segment<&Vec<u8>>> =
        images.iter().map(|i| Segment::open(i).unwrap()).collect();
    let views: Vec<View<'_, &Vec<u8>>> = segments
        .iter()
        .zip(&deletions)
        .map(|(s, d)| View::new(s, d))
        .collect();
    let expected = write(&survivors);
    // Every question answered no: a step does one piece of work.
    let never = vec![0; 100_000];
    let (image, steps) = run_in_steps(&views, &mut Storage::default(), &never, &[]);
    assert_eq!(image, expected);
    assert!(steps > 20, "{steps} steps");
    // Crashes replayed after every step change nothing either.
    let (image, _) = run_in_steps(
        &views,
        &mut Storage::default(),
        &never,
        &vec![true; 100_000],
    );
    assert_eq!(image, expected);
    assert_eq!(merge(&views).unwrap(), expected);
}

#[test]
fn merges_refuse_other_inputs_damaged_states_and_full_storage() {
    let doc = |key: &str| Doc {
        key: key.as_bytes().to_vec(),
        body: vec!["x".into(), "y".into()],
        tags: vec![],
        text: vec![],
    };
    let (a, b) = (write(&[doc("a"), doc("b")]), write(&[doc("c")]));
    let (a, b) = (Segment::open(&a).unwrap(), Segment::open(&b).unwrap());
    let none = DeletedDocs::new();
    let views = [View::new(&a, &none), View::new(&b, &none)];
    let mut job = Merge::new(&views).unwrap();
    let mut storage = Storage::default();
    assert_eq!(
        job.step(&views[..1], &mut storage, || true),
        Err(MergeError::InputsChanged)
    );
    let swapped = [views[1], views[0]];
    assert_eq!(
        job.step(&swapped, &mut storage, || true),
        Err(MergeError::InputsChanged)
    );
    // As many documents as the input it replaces, but other ones.
    let other = write(&[doc("d")]);
    let other = Segment::open(&other).unwrap();
    assert_eq!(
        job.step(&[views[0], View::new(&other, &none)], &mut storage, || true),
        Err(MergeError::InputsChanged)
    );
    // An empty key is a key like any other, also as the first.
    let empty_first = write(&[doc(""), doc("a")]);
    assert_eq!(Segment::open(&empty_first).unwrap().doc_count(), 2);
    let state = job.state();
    assert!(matches!(
        Merge::from_state(&state[..state.len() - 1]),
        Err(MergeError::BadState(_))
    ));
    assert!(matches!(
        Merge::from_state(b"nope"),
        Err(MergeError::BadState(_))
    ));
    let mut extra = state.clone();
    extra.push(0);
    assert!(matches!(
        Merge::from_state(&extra),
        Err(MergeError::BadState(_))
    ));
    assert_eq!(
        Merge::new::<&Vec<u8>>(&[]).unwrap_err(),
        MergeError::NoInputs
    );
    let mut full = Storage {
        room: Some(10),
        ..Storage::default()
    };
    assert_eq!(
        Merge::from_state(&state)
            .unwrap()
            .step(&views, &mut full, || true),
        Err(MergeError::Build(BuildError::Spool(SpoolError::new())))
    );
    assert_eq!(
        MergeError::InputsChanged.to_string(),
        "merge inputs changed since the merge started"
    );
    assert_eq!(
        MergeError::Build(BuildError::Spool(SpoolError::new())).to_string(),
        "merge output: spool storage refused a write"
    );
    assert!(matches!(
        job.step(&views, &mut storage, || true),
        Ok(Progress::Done(_))
    ));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn written_segments_read_back(docs in docs_strategy(80, 12, 60)) {
        let image = write(&docs);
        assert_reads_back(&image, &docs);
        // Insertion order does not matter.
        let reversed: Vec<Doc> = docs.iter().rev().cloned().collect();
        prop_assert_eq!(write(&reversed), image);
    }

    #[test]
    fn merging_writes_what_the_writer_writes_for_the_survivors(
        inputs in proptest::collection::vec(
            (docs_strategy(40, 8, 30), proptest::collection::vec(any::<bool>(), 30)),
            1..4,
        ),
        stops in proptest::collection::vec(0u32..4, 0..40),
        replays in proptest::collection::vec(any::<bool>(), 0..40),
    ) {
        let (images, deletions, survivors) = inputs_with_survivors(&inputs);
        let segments: Vec<Segment<&Vec<u8>>> = images.iter().map(|i| Segment::open(i).unwrap()).collect();
        let views: Vec<View<'_, &Vec<u8>>> = segments
            .iter()
            .zip(&deletions)
            .map(|(s, d)| View::new(s, d))
            .collect();
        let merged = merge(&views).unwrap();
        prop_assert_eq!(&merged, &write(&survivors));
        assert_reads_back(&merged, &survivors);
        let (stepped, _) = run_in_steps(&views, &mut Storage::default(), &stops, &replays);
        prop_assert_eq!(stepped, merged);
    }

    #[test]
    fn search_ranks_like_exhaustive_scoring(
        segments in proptest::collection::vec(
            (docs_strategy(30, 6, 40), proptest::collection::vec(any::<bool>(), 40)),
            1..4,
        ),
        query in proptest::collection::vec(0usize..8, 1..4),
        k in 1usize..12,
        tags in any::<bool>(),
    ) {
        // Keys are unique across segments: each segment's keys get its own prefix.
        let segments: Vec<(Vec<Doc>, BTreeSet<Vec<u8>>)> = segments
            .into_iter()
            .enumerate()
            .map(|(at, (docs, deleted))| {
                let docs: Vec<Doc> = docs
                    .into_iter()
                    .map(|mut d| {
                        d.key.insert(0, b'a' + u8::try_from(at).unwrap());
                        d
                    })
                    .collect();
                let gone = sorted(&docs)
                    .into_iter()
                    .zip(deleted)
                    .filter(|(_, deleted)| *deleted)
                    .map(|(d, _)| d.key)
                    .collect();
                (docs, gone)
            })
            .collect();
        let images: Vec<Vec<u8>> = segments.iter().map(|(docs, _)| write(docs)).collect();
        let opened: Vec<Segment<&Vec<u8>>> = images.iter().map(|i| Segment::open(i).unwrap()).collect();
        let deletions: Vec<DeletedDocs> = opened
            .iter()
            .zip(&segments)
            .map(|(s, (_, gone))| gone.iter().map(|key| s.docid(key).unwrap().unwrap()).collect())
            .collect();
        let views: Vec<View<'_, &Vec<u8>>> = opened.iter().zip(&deletions).map(|(s, d)| View::new(s, d)).collect();
        let (field, prefix) = if tags { (TAGS, "t") } else { (BODY, "w") };
        let words: Vec<String> = query.iter().map(|w| format!("{prefix}{w}")).collect();
        let terms: Vec<&[u8]> = words.iter().map(String::as_bytes).collect();
        let found = search(&views, field, &terms, Bm25Params::default(), k).unwrap();
        let got: Vec<(u32, Vec<u8>)> = found.iter().map(|f| (f.score(), f.key().to_vec())).collect();
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        prop_assert_eq!(got, oracle(&segments, field, &words, k));
        for hit in &found {
            prop_assert_eq!(opened[hit.view()].key(hit.docid()).unwrap().unwrap(), hit.key());
        }
    }

    #[test]
    fn phrase_search_ranks_the_documents_holding_the_phrase(
        segments in proptest::collection::vec(
            (docs_strategy(30, 6, 40), proptest::collection::vec(any::<bool>(), 40)),
            1..4,
        ),
        phrase in proptest::collection::vec(0usize..4, 1..4),
        second in proptest::collection::vec(0usize..4, 0..3),
        extra in proptest::collection::vec(0usize..6, 0..3),
        k in 1usize..12,
    ) {
        let segments: Vec<(Vec<Doc>, BTreeSet<Vec<u8>>)> = segments
            .into_iter()
            .enumerate()
            .map(|(at, (docs, deleted))| {
                let docs: Vec<Doc> = docs
                    .into_iter()
                    .map(|mut d| {
                        d.key.insert(0, b'a' + u8::try_from(at).unwrap());
                        d
                    })
                    .collect();
                let gone = sorted(&docs)
                    .into_iter()
                    .zip(deleted)
                    .filter(|(_, deleted)| *deleted)
                    .map(|(d, _)| d.key)
                    .collect();
                (docs, gone)
            })
            .collect();
        let images: Vec<Vec<u8>> = segments.iter().map(|(docs, _)| write(docs)).collect();
        let opened: Vec<Segment<&Vec<u8>>> = images.iter().map(|i| Segment::open(i).unwrap()).collect();
        let deletions: Vec<DeletedDocs> = opened
            .iter()
            .zip(&segments)
            .map(|(s, (_, gone))| gone.iter().map(|key| s.docid(key).unwrap().unwrap()).collect())
            .collect();
        let views: Vec<View<'_, &Vec<u8>>> = opened.iter().zip(&deletions).map(|(s, d)| View::new(s, d)).collect();
        // Every phrase is required (an empty second one asks for nothing); the extra terms,
        // some outside the text's vocabulary, only add to the score.
        let p = |words: &[usize]| -> Vec<String> { words.iter().map(|w| format!("p{w}")).collect() };
        let (words, second, extra) = (p(&phrase), p(&second), p(&extra));
        let query = PhraseQuery::new(
            [Phrase::consecutive(&words), Phrase::consecutive(&second)],
            &extra,
        );
        let found = search_phrase(&views, TEXT, &query, Bm25Params::default(), k).unwrap();
        let got: Vec<(u32, Vec<u8>)> = found.iter().map(|f| (f.score(), f.key().to_vec())).collect();
        let distinct: BTreeSet<&str> = words.iter().chain(&second).chain(&extra).map(String::as_str).collect();
        let distinct: Vec<&str> = distinct.into_iter().collect();
        prop_assert_eq!(
            got,
            oracle_where(&segments, TEXT, &distinct, k, |doc| {
                doc.holds(&words) && (second.is_empty() || doc.holds(&second))
            })
        );
    }

    #[test]
    fn damaged_images_are_errors_not_panics(
        docs in docs_strategy(300, 40, 300),
        flips in proptest::collection::vec((any::<usize>(), any::<u8>()), 1..4),
        cut in any::<usize>(),
    ) {
        let image = write(&docs);
        let mut damaged = image.clone();
        for (at, byte) in flips {
            let at = at % damaged.len();
            damaged[at] ^= byte | 1;
        }
        exercise(&damaged);
        if let Ok(segment) = Segment::open(&damaged) {
            prop_assert_eq!(segment.verify(), Err(CorruptSegment::Checksum));
        }
        exercise(&image[..cut % image.len()]);
    }
}

/// The positions of every posting of `lists`, in list order.
/// The optimal string alignment distance between `a` and `b`.
fn edit_distance(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let width = b.len() + 1;
    let mut table: Vec<usize> = Vec::new();
    for i in 0..=a.len() {
        for j in 0..=b.len() {
            let value = edit_cell(&table, width, (&a, &b), (i, j));
            table.push(value);
        }
    }
    *table.last().unwrap()
}

/// Cell `(i, j)` of [`edit_distance`]'s table, from the cells before it.
fn edit_cell(
    table: &[usize],
    width: usize,
    (a, b): (&[char], &[char]),
    (i, j): (usize, usize),
) -> usize {
    let get = |i: usize, j: usize| *table.get(i * width + j).unwrap();
    if i == 0 || j == 0 {
        return i.max(j);
    }
    let best = (get(i - 1, j).min(get(i, j - 1)) + 1)
        .min(get(i - 1, j - 1) + usize::from(a.get(i - 1) != b.get(j - 1)));
    let swapped = i > 1 && j > 1 && a.get(i - 1) == b.get(j - 2) && a.get(i - 2) == b.get(j - 1);
    if swapped {
        best.min(get(i - 2, j - 2) + 1)
    } else {
        best
    }
}

/// A word of the model query: how it matches a term, and the term's edits when it does.
#[derive(Clone, Debug)]
enum ModelWord {
    Exact(String),
    Prefix(String),
    Fuzzy(String, Edits),
}

impl ModelWord {
    fn word(&self) -> Word<'_> {
        match self {
            Self::Exact(term) => Word::Exact(term.as_bytes()),
            Self::Prefix(prefix) => Word::Prefix(prefix.as_bytes()),
            Self::Fuzzy(word, edits) => Word::Fuzzy(Fuzzy::new(word, *edits).from_term(b"b")),
        }
    }

    fn edits(&self, term: &str) -> Option<usize> {
        match self {
            Self::Exact(word) => (term == word).then_some(0),
            Self::Prefix(prefix) => term.starts_with(prefix.as_str()).then_some(0),
            Self::Fuzzy(word, edits) => {
                let found = edit_distance(word, term);
                (term >= "b" && found <= usize::from(edits.get())).then_some(found)
            }
        }
    }
}

/// The documents of `segments` ranked for `words` as expansions are specified: each word's
/// terms over every document (deleted ones too), a fuzzy word's nearest only, the best `limit`
/// kept, each weighted with the largest document frequency among them, shared by its own
/// document frequency and scaled by its edits.
fn expanded_oracle(
    segments: &[(Vec<Doc>, BTreeSet<Vec<u8>>)],
    words: &[ModelWord],
    limit: usize,
    k: usize,
) -> Vec<(u32, Vec<u8>)> {
    let docs: Vec<&Doc> = segments.iter().flat_map(|(docs, _)| docs).collect();
    let total: u64 = docs.iter().map(|d| long(d.body.len())).sum();
    let bm25 = Bm25::new(
        Bm25Params::default(),
        CollectionStats::new(long(docs.len()), total),
    );
    let vocabulary: BTreeSet<&str> = docs
        .iter()
        .flat_map(|d| d.body.iter().map(String::as_str))
        .collect();
    let df = |term: &str| long(docs.iter().filter(|d| d.tf(BODY, term) > 0).count());
    // Every query term: its text and its weight.
    let mut terms: Vec<(String, concorde_rank::TermWeight)> = Vec::new();
    for word in words {
        let mut found: Vec<(usize, u64, String)> = match word {
            ModelWord::Exact(term) => vec![(0, df(term), term.clone())],
            ModelWord::Prefix(_) | ModelWord::Fuzzy(..) => vocabulary
                .iter()
                .filter_map(|term| word.edits(term).map(|e| (e, df(term), (*term).to_owned())))
                .collect(),
        };
        found.sort_by(|a, b| {
            (a.0, core::cmp::Reverse(a.1), &a.2).cmp(&(b.0, core::cmp::Reverse(b.1), &b.2))
        });
        // A fuzzy word keeps only its nearest terms.
        if let Some(nearest) = found.first().map(|f| f.0) {
            found.retain(|f| f.0 == nearest);
        }
        found.truncate(limit);
        let Some(top) = found.iter().map(|f| f.1).max() else {
            continue;
        };
        let chars = match word {
            ModelWord::Fuzzy(word, _) => u32::try_from(word.chars().count()).unwrap(),
            ModelWord::Exact(_) | ModelWord::Prefix(_) => 0,
        };
        for (edits, term_df, term) in found {
            let edits = u32::try_from(edits).unwrap();
            let share = (
                u32::try_from(term_df).unwrap(),
                u32::try_from(top).unwrap().max(1),
            );
            let weight = bm25.weight(top).scaled(share.0, share.1);
            let weight = if edits == 0 {
                weight
            } else {
                weight.scaled(chars.saturating_sub(edits).max(1), chars.max(1))
            };
            terms.push((term, weight));
        }
    }
    let empty = Impacts::new(&[]).unwrap();
    let mut ranked = Vec::new();
    for (segment, deleted) in segments {
        let segment = sorted(segment);
        let norms: Vec<u8> = segment
            .iter()
            .map(|d| FieldNorm::from_len(u32::try_from(d.body.len()).unwrap()).to_byte())
            .collect();
        for (docid, doc) in (0u32..).zip(&segment) {
            let matched: Vec<&(String, concorde_rank::TermWeight)> = terms
                .iter()
                .filter(|(term, _)| doc.tf(BODY, term) > 0)
                .collect();
            if deleted.contains(&doc.key) || matched.is_empty() {
                continue;
            }
            let score = matched
                .iter()
                .map(|(term, weight)| {
                    let scorer = bm25.scorer(*weight, Norms::new(&norms), empty);
                    let posting = Posting::new(docid, doc.stored_tf(BODY, term));
                    concorde_index::Scorer::score(&scorer, posting)
                })
                .fold(0u32, u32::saturating_add);
            ranked.push((score, doc.key.clone()));
        }
    }
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    ranked.truncate(k);
    ranked
}

fn model_word() -> impl Strategy<Value = ModelWord> {
    prop_oneof![
        "[a-d]{1,4}".prop_map(ModelWord::Exact),
        "[a-d]{0,3}".prop_map(ModelWord::Prefix),
        ("[a-dé]{1,5}", any::<bool>()).prop_map(|(word, two)| {
            ModelWord::Fuzzy(word, if two { Edits::Two } else { Edits::One })
        }),
    ]
}

/// Documents whose bodies are words of a vocabulary large enough to fill several dictionary
/// blocks, so that walks skip blocks.
fn wordy_docs(at: u8) -> impl Strategy<Value = (Vec<Doc>, Vec<bool>)> {
    let doc = (0u32..400, proptest::collection::vec("[a-dé]{1,5}", 1..20)).prop_map(
        move |(key, body)| Doc {
            key: format!("{}doc/{key}", char::from(b'a' + at)).into_bytes(),
            body,
            tags: Vec::new(),
            text: Vec::new(),
        },
    );
    (
        proptest::collection::vec(doc, 0..120),
        proptest::collection::vec(any::<bool>(), 120),
    )
        .prop_map(|(docs, deleted)| {
            let mut seen = BTreeSet::new();
            let docs: Vec<Doc> = docs
                .into_iter()
                .filter(|d| seen.insert(d.key.clone()))
                .collect();
            (docs, deleted)
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn expanded_words_rank_like_the_model(
        first in wordy_docs(0),
        second in wordy_docs(1),
        words in proptest::collection::vec(model_word(), 1..4),
        limit in 1u16..8,
        k in prop_oneof![1usize..12, Just(10_000)],
    ) {
        let segments: Vec<(Vec<Doc>, BTreeSet<Vec<u8>>)> = [first, second]
            .into_iter()
            .map(|(docs, deleted)| {
                let gone = sorted(&docs).into_iter().zip(deleted).filter(|(_, d)| *d).map(|(d, _)| d.key).collect();
                (docs, gone)
            })
            .collect();
        let images: Vec<Vec<u8>> = segments.iter().map(|(docs, _)| write(docs)).collect();
        let opened: Vec<Segment<&Vec<u8>>> = images.iter().map(|i| Segment::open(i).unwrap()).collect();
        let deletions: Vec<DeletedDocs> = opened
            .iter()
            .zip(&segments)
            .map(|(s, (_, gone))| gone.iter().map(|key| s.docid(key).unwrap().unwrap()).collect())
            .collect();
        let views: Vec<View<'_, &Vec<u8>>> = opened.iter().zip(&deletions).map(|(s, d)| View::new(s, d)).collect();
        let expansions = Expansions::new(core::num::NonZeroU16::new(limit).unwrap());
        let query = WordQuery::new(words.iter().map(ModelWord::word)).with_expansions(expansions);
        let found = search_words(&views, BODY, &query, Bm25Params::default(), k).unwrap();
        let got: Vec<(u32, Vec<u8>)> = found.iter().map(|f| (f.score(), f.key().to_vec())).collect();
        prop_assert_eq!(got, expanded_oracle(&segments, &words, usize::from(limit), k));
    }
}

fn every_entry(lists: &PositionLists<'_>) -> Vec<Vec<u32>> {
    let mut out = Vec::new();
    (0..lists.len())
        .map(|index| {
            lists.get(index, &mut out).unwrap();
            out.clone()
        })
        .collect()
}

/// Reads the positions of `postings`, if any, ignoring the errors.
fn read_positions(postings: &concorde_segment::TermPostings<'_>) {
    let Ok(Some(positions)) = postings.positions() else {
        return;
    };
    let mut out = Vec::new();
    for index in 0..positions.len().min(300) {
        let _positions = positions.get(index, &mut out);
    }
}

/// Reads everything a caller can read from `image`, ignoring the errors.
fn exercise(image: &[u8]) {
    let Ok(segment) = Segment::open(image) else {
        return;
    };
    let _verified = segment.verify();
    for docid in 0..segment.doc_count().min(400) {
        if let Ok(Some(key)) = segment.key(docid) {
            let _found = segment.docid(&key);
        }
    }
    for field in FIELDS {
        let _lengths = segment.lengths(field);
        for word in 0..40 {
            let prefix = match field {
                BODY => "w",
                TEXT => "p",
                _ => "t",
            };
            let term = format!("{prefix}{word}");
            if let Ok(Some(postings)) = segment.term(field, term.as_bytes()) {
                let _postings = postings.postings();
                read_positions(&postings);
            }
        }
        let none = DeletedDocs::new();
        let views = [View::new(&segment, &none)];
        let _hits = search(
            &views,
            field,
            &[b"w1", b"w2", b"t3"],
            Bm25Params::default(),
            5,
        );
    }
    let none = DeletedDocs::new();
    let views = [View::new(&segment, &none)];
    let _phrase = search_phrase(
        &views,
        TEXT,
        &PhraseQuery::new([Phrase::consecutive(["p1", "p2"])], ["p3"]),
        Bm25Params::default(),
        5,
    );
    let _merged = merge(&views);
}
