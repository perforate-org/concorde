//! Text to indexable units.

mod lemmas;
mod morph;
mod script;
mod words;

pub use lemmas::Lemmas;
pub use morph::{CjkBigrams, MorphAnalyzer, SyllableBigrams};
pub use script::ScriptDictionary;
pub use words::{
    Diacritics, Elision, Forms, Han, Hangul, Language, Stemming, StopWords, Thai, WordAnalyzer,
    WordOptions,
};

use crate::error::EvalError;
use concorde_segment::Share;
use std::collections::HashSet;

/// Turns text into the units an engine indexes and looks up.
///
/// The same analyzer runs over documents and queries; units keep input order and repeat as often as they occur, so a
/// document's term frequencies are the unit counts.
pub trait Analyzer {
    /// A short name for reports.
    fn name(&self) -> String;

    /// The units of `text`, in input order, duplicates kept.
    ///
    /// # Errors
    ///
    /// [`EvalError::Engine`] when the analyzer cannot take `text` (a dictionary analyzer's line
    /// bound, say).
    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError>;

    /// The units of `query` that stand for its stop words alone: a search leaves them out
    /// unless nothing else remains. None by default.
    ///
    /// # Errors
    ///
    /// As [`Analyzer::analyze`].
    fn stop_units(&self, query: &str) -> Result<HashSet<String>, EvalError> {
        let _ = query;
        Ok(HashSet::new())
    }

    /// How common `unit`, of a query, may be before a search leaves it out
    /// (`concorde_segment::Word::Weak`), when it says little beside the other units the
    /// analyzer emits over the same text. `None`, always counting, by default.
    fn weakness(&self, unit: &str) -> Option<Share> {
        let _ = unit;
        None
    }
}

/// A borrowed analyzer analyzes as its referent, so one opened dictionary serves several engines.
impl<A: Analyzer + ?Sized> Analyzer for &A {
    fn name(&self) -> String {
        (**self).name()
    }

    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError> {
        (**self).analyze(text)
    }

    fn stop_units(&self, query: &str) -> Result<HashSet<String>, EvalError> {
        (**self).stop_units(query)
    }

    fn weakness(&self, unit: &str) -> Option<Share> {
        (**self).weakness(unit)
    }
}

/// A dependency-free analyzer for running the harness on its own.
///
/// Fullwidth ASCII is folded to ASCII, then lowercase, words of letters and digits, and runs of kana and CJK ideographs split into
/// overlapping bigrams (a lone character stays a unigram).
///
/// It is the shape of Gleaph's `unicode-bigram` pipeline without NFKC, stemming or a
/// dictionary: a floor to compare against, not a production analyzer. Engines with their own
/// analyzer evaluate with it instead.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct SimpleAnalyzer;

impl SimpleAnalyzer {
    /// The analyzer.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Analyzer for SimpleAnalyzer {
    fn name(&self) -> String {
        "simple".to_owned()
    }

    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError> {
        Ok(simple_units(text))
    }
}

/// [`SimpleAnalyzer`]'s units: infallible, and shared with [`MorphAnalyzer`]'s bigrams.
fn simple_units(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut run: Vec<char> = Vec::new();
    for c in text
        .chars()
        .map(fold_fullwidth)
        .flat_map(char::to_lowercase)
    {
        match class(c) {
            Class::Cjk => {
                flush_word(&mut word, &mut out);
                run.push(c);
            }
            Class::Word => {
                flush_run(&mut run, &mut out);
                word.push(c);
            }
            Class::Separator => {
                flush_word(&mut word, &mut out);
                flush_run(&mut run, &mut out);
            }
        }
    }
    flush_word(&mut word, &mut out);
    flush_run(&mut run, &mut out);
    out
}

/// [`simple_units`]' CJK bigrams and lone CJK characters, without its words.
fn cjk_units(text: &str) -> impl Iterator<Item = String> {
    simple_units(text)
        .into_iter()
        .filter(|unit| unit.chars().all(|c| matches!(class(c), Class::Cjk)))
}

/// What a character contributes to.
#[derive(Clone, Copy)]
enum Class {
    /// Kana or a CJK ideograph: part of a bigram run.
    Cjk,
    /// A letter or digit of any other script: part of a word.
    Word,
    /// Anything else ends the current word or run.
    Separator,
}

fn class(c: char) -> Class {
    match c {
        // Hiragana, Katakana (with the prolonged sound mark), CJK Unified Ideographs and
        // extension A.
        '\u{3041}'..='\u{3096}'
        | '\u{30A1}'..='\u{30FF}'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}' => Class::Cjk,
        c if c.is_alphanumeric() => Class::Word,
        _ => Class::Separator,
    }
}

/// Fullwidth ASCII (U+FF01..=U+FF5E) to its ASCII counterpart, the part of NFKC that matters
/// most for mixed Japanese and English text.
fn fold_fullwidth(c: char) -> char {
    match c {
        '\u{FF01}'..='\u{FF5E}' => u32::from(c)
            .checked_sub(0xFEE0)
            .and_then(char::from_u32)
            .unwrap_or(c),
        _ => c,
    }
}

fn flush_word(word: &mut String, out: &mut Vec<String>) {
    if !word.is_empty() {
        out.push(core::mem::take(word));
    }
}

fn flush_run(run: &mut Vec<char>, out: &mut Vec<String>) {
    match run.as_slice() {
        [] => {}
        [only] => out.push(only.to_string()),
        chars => out.extend(chars.windows(2).map(|pair| pair.iter().collect())),
    }
    run.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_words_and_bigrams_cjk_runs() {
        let units = simple_units("Rust の全文検索 ＤＢ, v2!");
        assert_eq!(
            units,
            ["rust", "の全", "全文", "文検", "検索", "db", "v2"].map(str::to_owned)
        );
    }

    #[test]
    fn keeps_a_lone_cjk_character() {
        assert_eq!(simple_units("犬 cat"), ["犬", "cat"].map(str::to_owned));
    }

    #[test]
    fn empty_and_separator_only_text_has_no_units() {
        assert_eq!(simple_units(""), Vec::<String>::new());
        assert_eq!(simple_units(" .,;、。"), Vec::<String>::new());
    }
}
