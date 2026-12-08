//! A light Hebrew stemmer: the proclitic letters in front of a word and its plural ending.
//!
//! Hebrew writes the conjunction, the article and most prepositions as one-letter prefixes of
//! the next word (ו and, ה the, ב in, ל to, מ from, ש that, כ as), stacked up to three deep
//! (`ובבית`, "and in the house"), and marks most plurals with ים or ות. Snowball has no Hebrew
//! stemmer, and cutting words to their first characters (which serves suffixing languages) keeps
//! exactly the letters that vary. This takes those letters off instead.
//!
//! It knows no words, so it also takes a prefix off a word whose first letter is its own
//! (`בית` keeps its ב only because three letters must remain): an index keeps the surface word
//! beside the stem for that. On six Hebrew retrieval sets (`WebFAQ`, Belebele and four translated
//! BEIR sets) the stem beside the surface gained 0.02 to 0.09 nDCG@10 over words alone, every
//! set gaining; stripping at most one or two prefix letters, keeping four letters, or also
//! possessive endings did no better.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

/// The letters that stand as proclitic words in front of another.
const PROCLITICS: [char; 7] = ['ו', 'ה', 'ב', 'ל', 'מ', 'ש', 'כ'];

/// The most proclitic letters a word sheds (`וכשה`, "and when the").
const MAX_PROCLITICS: usize = 3;

/// The plural endings: masculine ים, feminine ות (with a final letter made regular).
const PLURALS: [[char; 2]; 2] = [['י', 'מ'], ['ו', 'ת']];

/// The fewest letters a stem keeps: Hebrew roots have three.
const MIN_STEM: usize = 3;

/// The stem of `word`, or `word` itself when it is not all Hebrew letters or nothing changes.
///
/// Up to three proclitic letters go from its front and a plural ending from its back, each only
/// while three letters remain, and final letter forms (ך ם ן ף ץ) become regular so that a stem
/// reads the same wherever its last letter stood.
#[must_use]
pub fn stem(word: &str) -> Cow<'_, str> {
    if word.is_empty() || !word.chars().all(is_letter) {
        return Cow::Borrowed(word);
    }
    let letters: Vec<char> = word.chars().map(regular).collect();
    let mut stem = letters.as_slice();
    for _ in 0..MAX_PROCLITICS {
        match stem.split_first() {
            Some((first, rest)) if rest.len() >= MIN_STEM && PROCLITICS.contains(first) => {
                stem = rest;
            }
            _ => break,
        }
    }
    if let Some(singular) = PLURALS
        .iter()
        .find_map(|plural| stem.strip_suffix(plural.as_slice()))
        .filter(|singular| singular.len() >= MIN_STEM)
    {
        stem = singular;
    }
    let stem: String = stem.iter().collect();
    if stem == word {
        Cow::Borrowed(word)
    } else {
        Cow::Owned(stem)
    }
}

/// Whether `c` is one of the 27 Hebrew letters, final forms included (no points or marks).
fn is_letter(c: char) -> bool {
    ('\u{05D0}'..='\u{05EA}').contains(&c)
}

/// A final letter form's regular form; any other letter as it is.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheds_proclitics() {
        assert_eq!(stem("והבית"), "בית");
        assert_eq!(stem("בבית"), "בית");
        assert_eq!(stem("לירושלים"), "ירושל");
        assert_eq!(stem("כשהמלך"), "מלכ");
    }

    #[test]
    fn keeps_three_letters() {
        assert_eq!(stem("בית"), "בית");
        assert_eq!(stem("של"), "של");
        assert_eq!(stem("ולד"), "ולד");
        // A word's own first letter goes too while three remain: the surface keeps it.
        assert_eq!(stem("שלום"), "לומ");
    }

    #[test]
    fn sheds_plural_endings() {
        assert_eq!(stem("ספרים"), "ספר");
        assert_eq!(stem("והספרים"), "ספר");
        assert_eq!(stem("עבודות"), "עבוד");
        // The ending stays when fewer than three letters would remain.
        assert_eq!(stem("ענים"), "ענימ");
    }

    #[test]
    fn final_forms_become_regular() {
        assert_eq!(stem("מלך"), "מלכ");
        assert_eq!(stem("עם"), "עמ");
        assert_eq!(stem("עין"), "עינ");
        assert_eq!(stem("אלף"), "אלפ");
        assert_eq!(stem("ארץ"), "ארצ");
    }

    #[test]
    fn leaves_other_words() {
        assert!(matches!(stem("house"), Cow::Borrowed("house")));
        assert!(matches!(stem("ספר"), Cow::Borrowed("ספר")));
        assert!(matches!(stem("בָּבִית"), Cow::Borrowed(_)));
        assert_eq!(stem(""), "");
    }
}
