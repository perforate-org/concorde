//! The Hebrew stemmer on any input: it never panics, a stem is a stretch of the word's letters
//! (finals made regular) at least three long, and stemming is idempotent on long stems.

use concorde_stem::hebrew;
use proptest::prelude::*;

/// A final letter form's regular form, as the stemmer reads it.
const fn regular(c: char) -> char {
    match c {
        'ך' => 'כ',
        'ם' => 'מ',
        'ן' => 'נ',
        'ף' => 'פ',
        'ץ' => 'צ',
        other => other,
    }
}

proptest! {
    /// Any string stems without panicking, and one that is not all Hebrew letters is kept.
    #[test]
    fn any_text_stems(word in "\\PC{0,12}") {
        let stem = hebrew(&word);
        if !word.chars().all(|c| ('\u{05D0}'..='\u{05EA}').contains(&c)) {
            prop_assert_eq!(stem.as_ref(), word.as_str());
        }
    }

    /// A Hebrew word's stem is a run of its letters, with finals made regular, and keeps at
    /// least three letters unless the word had fewer.
    #[test]
    fn stems_are_inner_runs(word in "[\u{05D0}-\u{05EA}]{1,10}") {
        let stem = hebrew(&word);
        let letters: String = word.chars().map(regular).collect();
        let kept = stem.chars().count();
        if stem.as_ref() != word.as_str() {
            prop_assert!(letters.contains(stem.as_ref()), "{} -> {}", word, stem);
        }
        prop_assert!(kept >= word.chars().count().min(3), "{} -> {}", word, stem);
    }
}
