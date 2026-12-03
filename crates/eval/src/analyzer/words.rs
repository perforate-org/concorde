//! Word analysis for alphabetic scripts: UAX #29 words with optional diacritic folding,
//! stemming and stop words, the knobs Lucene's language analyzers turn.

use super::{Analyzer, cjk_units, class, Class};
use crate::error::EvalError;
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

/// The language whose stemmer and stop words a [`WordAnalyzer`] uses.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Language {
    code: String,
}

impl Language {
    /// The language named by its ISO 639-1 code (`en`, `de`, ...).
    #[must_use]
    pub fn new(code: &str) -> Self {
        Self {
            code: code.to_owned(),
        }
    }

    /// The ISO 639-1 code.
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    fn snowball(&self) -> Option<rust_stemmers::Algorithm> {
        use rust_stemmers::Algorithm;
        Some(match self.code.as_str() {
            "ar" => Algorithm::Arabic,
            "da" => Algorithm::Danish,
            "nl" => Algorithm::Dutch,
            "en" => Algorithm::English,
            "fi" => Algorithm::Finnish,
            "fr" => Algorithm::French,
            "de" => Algorithm::German,
            "el" => Algorithm::Greek,
            "hu" => Algorithm::Hungarian,
            "it" => Algorithm::Italian,
            "no" => Algorithm::Norwegian,
            "pt" => Algorithm::Portuguese,
            "ro" => Algorithm::Romanian,
            "ru" => Algorithm::Russian,
            "es" => Algorithm::Spanish,
            "sv" => Algorithm::Swedish,
            "ta" => Algorithm::Tamil,
            "tr" => Algorithm::Turkish,
            _ => return None,
        })
    }

    fn stop_words(&self) -> &'static [&'static str] {
        stop_words::lookup(&self.code).unwrap_or_default()
    }
}

/// How a [`WordAnalyzer`] reduces a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stemming {
    /// The word as it is.
    None,
    /// Lucene's `EnglishMinimalStemmer`: plural `s` only (English; other languages untouched).
    Minimal,
    /// Gleaph's Porter stemmer (English rules on every Latin word, whatever the language).
    GleaphPorter,
    /// The Snowball stemmer of the analyzer's language (Porter2 for English), none when
    /// Snowball has no stemmer for it.
    Snowball,
}

/// Which forms of a stemmed word a [`WordAnalyzer`] emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Forms {
    /// The stem only.
    Stem,
    /// The surface and the stem as the same kind of term (Gleaph's `koine` today): a word whose
    /// stem is itself counts twice.
    SurfaceAndStem,
    /// The stem, and the surface behind a prefix as a term of its own, as if in a second field
    /// whose scores add.
    StemAndSurfaceField,
}

/// Whether diacritics are folded away (`café` → `cafe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Diacritics {
    /// Kept.
    Keep,
    /// Dropped after canonical decomposition (combining marks removed).
    Fold,
}

/// Whether Hangul words are cut into syllable bigrams (Lucene's `CJKAnalyzer`) or kept whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Hangul {
    /// Whole words (eojeol).
    Words,
    /// Syllable bigrams.
    Bigrams,
}

/// Whether the language's stop words (NLTK lists) are dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopWords {
    /// Kept.
    Keep,
    /// Dropped.
    Drop,
}

/// The prefix of a surface term under [`Forms::StemAndSurfaceField`].
const SURFACE_FIELD: char = '\u{1E}';

/// UAX #29 words over Gleaph's shared pre-pass (NFKC, lowercase), whole (numbers too), with
/// CJK runs as bigrams like [`super::SimpleAnalyzer`].
pub struct WordAnalyzer {
    language: Language,
    stemming: Stemming,
    forms: Forms,
    diacritics: Diacritics,
    stop_words: StopWords,
    hangul: Hangul,
    stemmer: Option<rust_stemmers::Stemmer>,
    stops: std::collections::HashSet<&'static str>,
}

/// A [`WordAnalyzer`]'s configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct WordOptions {
    stemming: Stemming,
    forms: Forms,
    diacritics: Diacritics,
    stop_words: StopWords,
    hangul: Hangul,
}

impl WordOptions {
    /// Words as they are: no folding, stemming or stop words.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            stemming: Stemming::None,
            forms: Forms::Stem,
            diacritics: Diacritics::Keep,
            stop_words: StopWords::Keep,
            hangul: Hangul::Words,
        }
    }

    /// With `hangul`.
    #[must_use]
    pub const fn with_hangul(self, hangul: Hangul) -> Self {
        Self { hangul, ..self }
    }

    /// With `stemming`.
    #[must_use]
    pub const fn with_stemming(self, stemming: Stemming) -> Self {
        Self { stemming, ..self }
    }

    /// With `forms`.
    #[must_use]
    pub const fn with_forms(self, forms: Forms) -> Self {
        Self { forms, ..self }
    }

    /// With `diacritics`.
    #[must_use]
    pub const fn with_diacritics(self, diacritics: Diacritics) -> Self {
        Self { diacritics, ..self }
    }

    /// With `stop_words`.
    #[must_use]
    pub const fn with_stop_words(self, stop_words: StopWords) -> Self {
        Self { stop_words, ..self }
    }
}

impl core::fmt::Debug for WordAnalyzer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.name())
    }
}

impl WordAnalyzer {
    /// The analyzer for `language`.
    #[must_use]
    pub fn new(language: Language, options: WordOptions) -> Self {
        let stemmer = match options.stemming {
            Stemming::Snowball => language.snowball().map(rust_stemmers::Stemmer::create),
            _ => None,
        };
        let stops = match options.stop_words {
            StopWords::Keep => std::collections::HashSet::new(),
            StopWords::Drop => language.stop_words().iter().copied().collect(),
        };
        Self {
            language,
            stemming: options.stemming,
            forms: options.forms,
            diacritics: options.diacritics,
            stop_words: options.stop_words,
            hangul: options.hangul,
            stemmer,
            stops,
        }
    }

    fn stem(&self, word: &str) -> String {
        match self.stemming {
            Stemming::None => word.to_owned(),
            Stemming::Minimal if self.language.code() == "en" => minimal_english(word),
            Stemming::Minimal => word.to_owned(),
            Stemming::GleaphPorter => super::koine::porter(word),
            Stemming::Snowball => self
                .stemmer
                .as_ref()
                .map_or_else(|| word.to_owned(), |s| s.stem(word).into_owned()),
        }
    }
}

impl Analyzer for WordAnalyzer {
    fn name(&self) -> String {
        let mut name = String::from("words");
        if self.diacritics == Diacritics::Fold {
            name.push_str("+fold");
        }
        let stem = match self.stemming {
            Stemming::None => "",
            Stemming::Minimal => "+minimal",
            Stemming::GleaphPorter => "+porter",
            Stemming::Snowball => "+snowball",
        };
        name.push_str(stem);
        if self.stemming != Stemming::None {
            name.push_str(match self.forms {
                Forms::Stem => "",
                Forms::SurfaceAndStem => "+dual",
                Forms::StemAndSurfaceField => "+surface",
            });
        }
        if self.stop_words == StopWords::Drop {
            name.push_str("+stop");
        }
        if self.hangul == Hangul::Bigrams {
            name.push_str("+hangul");
        }
        name
    }

    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError> {
        let normalized = morph_dict::normalize::prepass(text);
        let normalized = match self.diacritics {
            Diacritics::Keep => normalized,
            Diacritics::Fold => normalized
                .nfd()
                .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
                .nfc()
                .collect(),
        };
        let mut out = Vec::new();
        for (chunk, cjk) in cjk_chunks(&normalized) {
            if cjk {
                out.extend(cjk_units(chunk));
                continue;
            }
            for word in chunk.unicode_words() {
                if word.chars().any(is_unspaced) {
                    // UAX #29 leaves Thai, Lao, Khmer and Myanmar to a dictionary and yields a
                    // word per character: bigrams of grapheme clusters instead.
                    continue;
                }
                if self.hangul == Hangul::Bigrams && word.chars().any(is_hangul) {
                    out.extend(grapheme_bigrams(word));
                    continue;
                }
                self.push_word(word, &mut out);
            }
            for run in chunk.split(|c: char| !is_unspaced(c)).filter(|r| !r.is_empty()) {
                out.extend(grapheme_bigrams(run));
            }
        }
        Ok(out)
    }
}

impl WordAnalyzer {
    fn push_word(&self, word: &str, out: &mut Vec<String>) {
        {
            // Possessive 's and elisions (l', d') fold like Lucene's English and French filters.
            let word = word.strip_suffix("'s").unwrap_or(word);
            let word = word.strip_suffix("’s").unwrap_or(word);
            if self.stops.contains(word) {
                return;
            }
            let stem = self.stem(word);
            match self.forms {
                Forms::Stem => out.push(stem),
                Forms::SurfaceAndStem => {
                    out.push(word.to_owned());
                    if stem != word {
                        out.push(stem);
                    }
                }
                Forms::StemAndSurfaceField => {
                    if self.stemming != Stemming::None {
                        out.push(format!("{SURFACE_FIELD}{word}"));
                    }
                    out.push(stem);
                }
            }
        }
    }
}

/// Thai, Lao, Myanmar and Khmer: scripts written without spaces between words.
fn is_unspaced(c: char) -> bool {
    matches!(c, '\u{0E00}'..='\u{0EFF}' | '\u{1000}'..='\u{109F}' | '\u{1780}'..='\u{17FF}')
}

fn is_hangul(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}')
}

/// Overlapping bigrams of grapheme clusters; a lone cluster stays a unigram.
fn grapheme_bigrams(run: &str) -> Vec<String> {
    let clusters: Vec<&str> = run.graphemes(true).collect();
    match clusters.as_slice() {
        [] => Vec::new(),
        [only] => vec![(*only).to_owned()],
        _ => clusters.windows(2).map(|pair| pair.concat()).collect(),
    }
}

/// `text` cut into maximal runs of CJK characters and of everything else, flagged `true` for CJK.
fn cjk_chunks(text: &str) -> Vec<(&str, bool)> {
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut current: Option<bool> = None;
    for (at, c) in text.char_indices() {
        let cjk = matches!(class(c), Class::Cjk);
        if current.is_some_and(|was| was != cjk) {
            chunks.push((text.get(start..at).unwrap_or_default(), !cjk));
            start = at;
        }
        current = Some(cjk);
    }
    if let Some(cjk) = current {
        chunks.push((text.get(start..).unwrap_or_default(), cjk));
    }
    chunks
}

/// Lucene's `EnglishMinimalStemmer`: `ies` → `y`, `es` after most letters and `s` → nothing.
fn minimal_english(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    let len = chars.len();
    if len < 3 || chars.last() != Some(&'s') {
        return word.to_owned();
    }
    let at = |i: usize| chars.get(i).copied().unwrap_or(' ');
    match at(len - 2) {
        'u' | 's' => word.to_owned(),
        'e' => {
            if len > 3 && at(len - 3) == 'i' && at(len - 4) != 'a' && at(len - 4) != 'e' {
                let mut s: String = chars.iter().take(len - 3).collect();
                s.push('y');
                return s;
            }
            if matches!(at(len - 3), 'i' | 'a' | 'o' | 'e') {
                return word.to_owned();
            }
            chars.iter().take(len - 1).collect()
        }
        _ => chars.iter().take(len - 1).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opts(stemming: Stemming, forms: Forms) -> WordOptions {
        WordOptions::plain().with_stemming(stemming).with_forms(forms)
    }

    #[test]
    fn words_keep_numbers_and_scripts_whole() {
        let a = WordAnalyzer::new(Language::new("en"), opts(Stemming::None, Forms::Stem));
        assert_eq!(
            a.analyze("Running in 2019, Москва's café 東京都").unwrap(),
            ["running", "in", "2019", "москва", "café", "東京", "京都"]
        );
    }

    #[test]
    fn snowball_and_minimal() {
        let a = WordAnalyzer::new(Language::new("en"), opts(Stemming::Snowball, Forms::Stem));
        assert_eq!(a.analyze("running studies").unwrap(), ["run", "studi"]);
        let m = WordAnalyzer::new(Language::new("en"), opts(Stemming::Minimal, Forms::Stem));
        assert_eq!(m.analyze("studies dogs glass").unwrap(), ["study", "dog", "glass"]);
    }

    #[test]
    fn thai_and_hangul_bigrams() {
        let a = WordAnalyzer::new(Language::new("th"), WordOptions::plain().with_hangul(Hangul::Bigrams));
        assert_eq!(a.analyze("ภาษา ok 한국어").unwrap(), ["ok", "한국", "국어", "ภา", "าษ", "ษา"]);
    }
}
