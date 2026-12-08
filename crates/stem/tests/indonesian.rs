//! The Indonesian stemmer against Snowball's own stems, rule by rule, and on any input.

use concorde_stem::indonesian;
use proptest::prelude::*;
extern crate alloc;

use alloc::borrow::Cow;

/// Every pair of `tests/indonesian.tsv` (Snowball's test vocabulary) stems as Snowball stems it.
#[test]
fn matches_snowball_vocabulary() {
    let pairs = include_str!("indonesian.tsv");
    let mismatches: Vec<String> = pairs
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split_once('\t'))
        .filter(|(word, stem)| indonesian(word) != *stem)
        .map(|(word, stem)| format!("{word}: {} (Snowball: {stem})", indonesian(word)))
        .collect();
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

#[track_caller]
fn stems(cases: &[(&str, &str)]) {
    for (word, stem) in cases {
        assert_eq!(indonesian(word), *stem, "{word}");
    }
}

// The pairs below are Snowball's (`tests/indonesian.tsv` holds them too); each group shows one
// rule at work.

#[test]
fn short_words_are_kept() {
    // Two vowels or fewer: nothing comes off.
    stems(&[
        ("bukupun", "buku"),
        ("aalah", "aa"),
        ("bel", "bel"),
        ("", ""),
    ]);
    assert!(matches!(indonesian("beliau"), Cow::Borrowed(_)));
}

#[test]
fn particles_then_possessives() {
    stems(&[
        ("bukukah", "buku"),
        ("bukunya", "buku"),
        ("rumahku", "rumah"),
        ("dirinyalah", "diri"),
        ("diambilnyalah", "ambil"),
    ]);
}

#[test]
fn first_order_prefixes() {
    stems(&[
        ("dibaca", "baca"),
        ("terbaca", "baca"),
        ("membaca", "baca"),
        ("menulis", "ulis"),
        ("mengambil", "ambil"),
        ("melempar", "lempar"),
        ("kekasih", "kasih"),
        ("pengirim", "irim"),
        ("penulis", "ulis"),
        ("pembaca", "baca"),
        // Before `y` and a vowel, men-/pen- become s-; mem-/pem- before a vowel become p-.
        ("menyapu", "sapu"),
        ("penyapu", "sapu"),
        ("pemakai", "pakai"),
        ("memakai", "paka"),
        // Not in Snowball's vocabulary: before `y` and a consonant, men- just goes.
        ("menyrapu", "yrapu"),
    ]);
}

#[test]
fn suffixes_follow_the_prefix() {
    stems(&[
        // -kan goes unless the prefix was ke-/peng- or per-.
        ("membacakan", "baca"),
        ("ditanyakan", "tanya"),
        ("perbaikan", "baik"),
        // -an goes, but not after di-/meng-/ter-.
        ("pendaratan", "darat"),
        ("pengamatan", "amat"),
        ("dimakan", "makan"),
        ("dijalan", "jalan"),
        // -i goes unless the prefix was ke-/peng- or ber-, or the word ends -si.
        ("mendekati", "dekat"),
        ("televisi", "televisi"),
        ("komunikasi", "komunikasi"),
    ]);
}

#[test]
fn second_order_prefixes() {
    stems(&[
        ("perbesar", "besar"),
        ("pelajaran", "ajar"),
        ("pelajari", "ajar"),
        ("pekerja", "kerja"),
        ("berlari", "lari"),
        ("belajar", "ajar"),
        ("bekerja", "kerja"),
        ("bepergian", "pergi"),
        ("belerang", "lerang"),
        ("belenggu", "belenggu"),
        // After a first-order prefix, only once a suffix went too.
        ("memperbesar", "perbesar"),
        ("diperkenalkan", "kenal"),
    ]);
}

#[test]
fn cursor_bounds_later_rules() {
    // After mem- → p-, Snowball's cursor sits behind `p`: the second-order prefix must start
    // there, so `pe-` of `peperoleh` stays.
    stems(&[("memeperoleh", "peperoleh"), ("menyanyikan", "sanyi")]);
}

proptest! {
    /// Any text stems without panicking, to a text no longer than itself.
    #[test]
    fn total_and_never_longer(word in "\\PC{0,24}") {
        prop_assert!(indonesian(&word).len() <= word.len());
    }

    /// Any word built from the affixes and Indonesian-looking roots stems without panicking.
    #[test]
    fn affixed_words(word in "(di|ke|ter|meng|meny|men|mem|me|peng|peny|pen|pem|pe|per|pel|be|ber|bel){0,3}[a-z]{0,8}(kan|an|i|si)?(ku|mu|nya)?(kah|lah|pun)?") {
        prop_assert!(indonesian(&word).len() <= word.len());
    }
}
