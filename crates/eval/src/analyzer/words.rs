//! Word analysis for every script: UAX #29 words with the knobs Lucene's language analyzers
//! turn (stemming, stop words, diacritic folding), and bigrams for scripts written without
//! spaces.

use super::lemmas::{Lemmas, bulgarian};
use super::morph::{BIGRAM_FIELD, SyllableBigrams};
use super::script::ScriptDictionary;
use super::{Analyzer, Class, cjk_units, class};
use crate::error::EvalError;
use concorde_segment::Share;
use std::collections::HashSet;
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

    /// The language's Snowball stemmer, if Snowball has one.
    fn stemmer(&self) -> Option<Stemmer> {
        use rust_stemmers::Algorithm;
        let algorithm = match self.code.as_str() {
            "id" => return Some(Stemmer::Indonesian),
            "he" => return Some(Stemmer::Hebrew),
            "bg" => return Some(Stemmer::Bulgarian),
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
            _ => return self.snowball3().map(Stemmer::Snowball3),
        };
        Some(Stemmer::Ported(rust_stemmers::Stemmer::create(algorithm)))
    }

    /// The language's stemmer from Snowball 3.2 (`snowball_stemmers_rs`), which has the
    /// algorithms `rust-stemmers` lacks (Polish, Czech, Ukrainian, Serbian, ...) and newer
    /// versions of the ones it has.
    fn snowball3(&self) -> Option<snowball_stemmers_rs::Stemmer> {
        use snowball_stemmers_rs::Algorithm;
        let algorithm = match self.code.as_str() {
            "ar" => Algorithm::Arabic,
            "hy" => Algorithm::Armenian,
            "eu" => Algorithm::Basque,
            "ca" => Algorithm::Catalan,
            "cs" => Algorithm::Czech,
            "da" => Algorithm::Danish,
            "nl" => Algorithm::Dutch,
            "en" => Algorithm::English,
            "eo" => Algorithm::Esperanto,
            "et" => Algorithm::Estonian,
            "fi" => Algorithm::Finnish,
            "fr" => Algorithm::French,
            "de" => Algorithm::German,
            "el" => Algorithm::Greek,
            "hi" => Algorithm::Hindi,
            "hu" => Algorithm::Hungarian,
            "id" => Algorithm::Indonesian,
            "ga" => Algorithm::Irish,
            "it" => Algorithm::Italian,
            "lt" => Algorithm::Lithuanian,
            "ne" => Algorithm::Nepali,
            "no" => Algorithm::Norwegian,
            "fa" => Algorithm::Persian,
            "pl" => Algorithm::Polish,
            "pt" => Algorithm::Portuguese,
            "ro" => Algorithm::Romanian,
            "ru" => Algorithm::Russian,
            // Snowball's Serbian reads Latin and Cyrillic, and serves Croatian and Bosnian too.
            "sr" | "hr" | "bs" => Algorithm::Serbian,
            "st" => Algorithm::Sesotho,
            "es" => Algorithm::Spanish,
            "sv" => Algorithm::Swedish,
            "ta" => Algorithm::Tamil,
            "tr" => Algorithm::Turkish,
            "uk" => Algorithm::Ukrainian,
            "yi" => Algorithm::Yiddish,
            _ => return None,
        };
        Some(snowball_stemmers_rs::Stemmer::create(algorithm))
    }

    /// The articles and other short words the language elides before a vowel (`l'homme`,
    /// `dell'anno`), as Lucene's French and Italian analyzers strip them; empty for a language
    /// without elision. Gleaph strips the same lists.
    fn elided(&self) -> &'static [&'static str] {
        match self.code.as_str() {
            "fr" => &[
                "c", "d", "j", "jusqu", "l", "lorsqu", "m", "n", "puisqu", "qu", "quoiqu", "s", "t",
            ],
            "it" => &[
                "agl", "all", "c", "coll", "d", "dagl", "dall", "degl", "dell", "gl", "l", "m",
                "negl", "nell", "pell", "s", "sugl", "sull", "t", "un", "v",
            ],
            _ => &[],
        }
    }

    /// The language's Snowball stop list, as NLTK and `PostgreSQL` ship it (empty when there is
    /// none). Gleaph drops the same lists.
    fn stop_words(&self) -> &'static [&'static str] {
        stop_words::lookup(&self.code).unwrap_or_default()
    }
}

/// A Snowball stemmer: from `rust-stemmers`, Indonesian from `concorde-stem`, the rest from
/// Snowball 3.2 (`snowball_stemmers_rs`).
enum Stemmer {
    Ported(rust_stemmers::Stemmer),
    Snowball3(snowball_stemmers_rs::Stemmer),
    Indonesian,
    /// `concorde-stem`'s light Hebrew stemmer (Snowball has none): proclitic letters and
    /// plural endings.
    Hebrew,
    /// The first `n` characters: no language's stemmer, a probe of how much conflating
    /// inflections could win where no stemmer exists yet.
    Truncate(usize),
    /// Lucene's light Bulgarian stemmer (Snowball has none).
    Bulgarian,
    /// A lemma table's lemma, else the word cut to `fallback` characters (0: the word).
    Lemmas(Lemmas, usize),
}

impl Stemmer {
    fn stem<'a>(&self, word: &'a str) -> std::borrow::Cow<'a, str> {
        match self {
            Self::Ported(stemmer) => stemmer.stem(word),
            Self::Snowball3(stemmer) => stemmer.stem(word),
            Self::Indonesian => concorde_stem::indonesian(word),
            Self::Hebrew => concorde_stem::hebrew(word),
            Self::Truncate(n) => std::borrow::Cow::Borrowed(truncated(word, *n)),
            Self::Bulgarian => std::borrow::Cow::Owned(bulgarian(word)),
            Self::Lemmas(lemmas, fallback) => std::borrow::Cow::Owned(
                lemmas
                    .lemma(word)
                    .map_or_else(|| truncated(word, *fallback), |lemma| lemma)
                    .to_owned(),
            ),
        }
    }
}

/// `word`'s first `n` characters; the whole word for `n` 0 or a shorter word.
fn truncated(word: &str, n: usize) -> &str {
    if n == 0 {
        return word;
    }
    word.char_indices()
        .nth(n)
        .and_then(|(end, _)| word.get(..end))
        .unwrap_or(word)
}

/// Whether a [`WordAnalyzer`] stems.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stemming {
    /// Words as they are.
    None,
    /// The language's Snowball stemmer (Porter2 for English); none when Snowball has no
    /// stemmer for it.
    Snowball,
    /// Snowball 3.2's stemmer for every language it has, also where `rust-stemmers` has an
    /// older version: compares the two.
    Snowball3,
    /// Every word cut to its first `n` characters, whatever the language: a probe of what a
    /// stemmer could win for a language without one, not a production analyzer.
    Truncate(u8),
    /// A lemma table's lemma (simplemma's, loaded with [`WordAnalyzer::with_lemmas`]), else
    /// the word cut to the given number of characters (0: the word as it is).
    Lemmas(u8),
}

impl Stemming {
    /// The modifier naming it in an analyzer's name (`+snowball`), empty for none.
    const fn modifier(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Snowball => "+snowball",
            Self::Snowball3 => "+snowball3",
            Self::Truncate(4) => "+trunc4",
            Self::Truncate(5) => "+trunc5",
            Self::Truncate(_) => "+trunc6",
            Self::Lemmas(0) => "+lemma",
            Self::Lemmas(_) => "+lemma4",
        }
    }
}

/// Which forms of a stemmed word a [`WordAnalyzer`] emits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Forms {
    /// The stem only.
    Stem,
    /// The surface, and the stem when it differs, as the same kind of term (Gleaph's `koine`
    /// shape): a word whose stem is itself counts once, an inflected one twice.
    SurfaceAndStem,
    /// The stem, and the surface behind a prefix as a term of its own, as if in a second field
    /// whose scores add.
    StemAndSurfaceField,
}

impl Forms {
    /// The modifier naming it after a stemming one, empty for the stem only.
    const fn modifier(self) -> &'static str {
        match self {
            Self::Stem => "",
            Self::SurfaceAndStem => "+dual",
            Self::StemAndSurfaceField => "+surface",
        }
    }
}

/// Whether diacritics are folded away (`café` → `cafe`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Diacritics {
    /// Kept.
    Keep,
    /// Dropped: canonical decomposition without its combining marks.
    Fold,
}

/// Whether the language's stop words are dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopWords {
    /// Kept.
    Keep,
    /// Dropped: the Snowball list of the language (179 English words). The Stopwords ISO list
    /// measured before it (about 1,300 English words, `computer` and `research` among them)
    /// drops words a query means.
    Drop,
    /// Kept in documents, left out of a query unless nothing but stop words remains
    /// ([`super::Analyzer::stop_units`]): the query is as fast as with [`StopWords::Drop`], and a query
    /// of stop words alone (`The Who`) still finds its documents.
    Weak,
}

/// Whether an elided article goes from the front of a word (`l'homme` → `homme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Elision {
    /// Kept: UAX #29 keeps `l'homme` one word.
    Keep,
    /// Stripped when the part before the first apostrophe is one of the language's elided
    /// words, as Lucene's `ElisionFilter` does.
    Strip,
}

/// How Hangul words are cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Hangul {
    /// Whole words (eojeol), particles and endings attached.
    Words,
    /// Syllable bigrams, as Lucene's `CJKAnalyzer` cuts them.
    Bigrams,
    /// The lemmas of mecab-ko-dic under Gleaph's Korean profile, optionally followed by the
    /// syllable bigrams (the analyzer needs [`WordAnalyzer::with_korean`]).
    Dictionary(SyllableBigrams),
}

/// How Thai runs are cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Thai {
    /// Grapheme-cluster bigrams, like Lao, Khmer and Myanmar.
    Bigrams,
    /// The words of morph-dict's Thai dictionary, optionally followed by the grapheme bigrams
    /// (the analyzer needs [`WordAnalyzer::with_thai`]).
    Dictionary(SyllableBigrams),
}

/// How runs of CJK ideographs without kana are cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Han {
    /// Character bigrams, as for every CJK run.
    Bigrams,
    /// The words of morph-dict's Chinese dictionary, optionally followed by the character
    /// bigrams (the analyzer needs [`WordAnalyzer::with_chinese`]). Runs with kana keep their
    /// bigrams.
    Dictionary(SyllableBigrams),
}

/// A [`WordAnalyzer`]'s configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct WordOptions {
    stemming: Stemming,
    forms: Forms,
    diacritics: Diacritics,
    stop_words: StopWords,
    elision: Elision,
    hangul: Hangul,
    thai: Thai,
    han: Han,
}

impl WordOptions {
    /// Words as they are: no stemming, folding or stop words, whole Hangul words.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            stemming: Stemming::None,
            forms: Forms::Stem,
            diacritics: Diacritics::Keep,
            stop_words: StopWords::Keep,
            elision: Elision::Keep,
            hangul: Hangul::Words,
            thai: Thai::Bigrams,
            han: Han::Bigrams,
        }
    }

    /// With `stemming`.
    #[must_use]
    pub const fn with_stemming(self, stemming: Stemming) -> Self {
        Self { stemming, ..self }
    }

    /// With `forms` (they matter only with stemming).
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

    /// With `elision`.
    #[must_use]
    pub const fn with_elision(self, elision: Elision) -> Self {
        Self { elision, ..self }
    }

    /// With `hangul`.
    #[must_use]
    pub const fn with_hangul(self, hangul: Hangul) -> Self {
        Self { hangul, ..self }
    }

    /// How Hangul words are cut.
    #[must_use]
    pub const fn hangul(self) -> Hangul {
        self.hangul
    }

    /// With `thai`.
    #[must_use]
    pub const fn with_thai(self, thai: Thai) -> Self {
        Self { thai, ..self }
    }

    /// How Thai runs are cut.
    #[must_use]
    pub const fn thai(self) -> Thai {
        self.thai
    }

    /// With `han`.
    #[must_use]
    pub const fn with_han(self, han: Han) -> Self {
        Self { han, ..self }
    }

    /// How words are stemmed.
    #[must_use]
    pub const fn stemming(self) -> Stemming {
        self.stemming
    }

    /// How runs of ideographs without kana are cut.
    #[must_use]
    pub const fn han(self) -> Han {
        self.han
    }

    /// The modifiers of the analyzer's name, `+snowball+surface` say.
    fn suffix(self) -> String {
        let stemming = [
            self.stemming.modifier(),
            match self.stemming {
                Stemming::None => "",
                Stemming::Snowball
                | Stemming::Snowball3
                | Stemming::Truncate(_)
                | Stemming::Lemmas(_) => self.forms.modifier(),
            },
        ];
        let fold = match self.diacritics {
            Diacritics::Keep => "",
            Diacritics::Fold => "+fold",
        };
        let stop = match self.stop_words {
            StopWords::Keep => "",
            StopWords::Drop => "+stop",
            StopWords::Weak => "+weakstop",
        };
        let elision = match self.elision {
            Elision::Keep => "",
            Elision::Strip => "+elision",
        };
        let hangul = match self.hangul {
            Hangul::Words => "",
            Hangul::Bigrams => "+hangul",
            Hangul::Dictionary(SyllableBigrams::Without) => "+kodic",
            Hangul::Dictionary(SyllableBigrams::With) => "+kodic+bigram",
        };
        let thai = match self.thai {
            Thai::Bigrams => "",
            Thai::Dictionary(SyllableBigrams::Without) => "+thdic",
            Thai::Dictionary(SyllableBigrams::With) => "+thdic+bigram",
        };
        let han = match self.han {
            Han::Bigrams => "",
            Han::Dictionary(SyllableBigrams::Without) => "+zhdic",
            Han::Dictionary(SyllableBigrams::With) => "+zhdic+bigram",
        };
        [
            fold,
            elision,
            stemming[0],
            stemming[1],
            stop,
            hangul,
            thai,
            han,
        ]
        .concat()
    }
}

/// The prefix of a surface term under [`Forms::StemAndSurfaceField`]: a control character no
/// word contains, apart from the CJK bigram prefix of [`super::MorphAnalyzer`].
const SURFACE_FIELD: char = '\u{1E}';

/// UAX #29 words over Gleaph's shared pre-pass (NFKC, lowercase).
///
/// Words stay whole in every script, numbers too. CJK runs become bigrams like
/// [`super::SimpleAnalyzer`]'s, and Thai, Lao, Khmer and Myanmar runs grapheme bigrams.
pub struct WordAnalyzer {
    language: Language,
    options: WordOptions,
    stemmer: Option<Stemmer>,
    stops: HashSet<&'static str>,
    elided: &'static [&'static str],
    korean: Option<ScriptDictionary>,
    thai: Option<ScriptDictionary>,
    chinese: Option<ScriptDictionary>,
}

impl core::fmt::Debug for WordAnalyzer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WordAnalyzer")
            .field("language", &self.language)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl WordAnalyzer {
    /// The analyzer for `language`.
    #[must_use]
    pub fn new(language: Language, options: WordOptions) -> Self {
        let stemmer = match options.stemming {
            // A lemma table comes with `with_lemmas`.
            Stemming::None | Stemming::Lemmas(_) => None,
            Stemming::Snowball => language.stemmer(),
            // Snowball has no Hebrew stemmer: Gleaph's `LANGUAGE hebrew` is concorde-stem's.
            Stemming::Snowball3 if language.code() == "he" => Some(Stemmer::Hebrew),
            Stemming::Snowball3 => language.snowball3().map(Stemmer::Snowball3),
            Stemming::Truncate(n) => Some(Stemmer::Truncate(usize::from(n))),
        };
        let stops = match options.stop_words {
            StopWords::Keep | StopWords::Weak => HashSet::new(),
            StopWords::Drop => language.stop_words().iter().copied().collect(),
        };
        let elided = match options.elision {
            Elision::Keep => &[],
            Elision::Strip => language.elided(),
        };
        Self {
            language,
            options,
            stemmer,
            stops,
            elided,
            korean: None,
            thai: None,
            chinese: None,
        }
    }

    /// The same analyzer with the lemma table [`Stemming::Lemmas`] reads.
    #[must_use]
    pub fn with_lemmas(self, lemmas: Lemmas) -> Self {
        let stemmer = match self.options.stemming {
            Stemming::Lemmas(fallback) => Some(Stemmer::Lemmas(lemmas, usize::from(fallback))),
            Stemming::None | Stemming::Snowball | Stemming::Snowball3 | Stemming::Truncate(_) => {
                self.stemmer
            }
        };
        Self { stemmer, ..self }
    }

    /// The same analyzer with the Korean dictionary [`Hangul::Dictionary`] reads.
    #[must_use]
    pub fn with_korean(self, korean: ScriptDictionary) -> Self {
        Self {
            korean: Some(korean),
            ..self
        }
    }

    /// The same analyzer with the Thai dictionary [`Thai::Dictionary`] reads.
    #[must_use]
    pub fn with_thai(self, thai: ScriptDictionary) -> Self {
        Self {
            thai: Some(thai),
            ..self
        }
    }

    /// The same analyzer with the Chinese dictionary [`Han::Dictionary`] reads.
    #[must_use]
    pub fn with_chinese(self, chinese: ScriptDictionary) -> Self {
        Self {
            chinese: Some(chinese),
            ..self
        }
    }

    /// The units of a CJK run: a run of ideographs alone through the Chinese dictionary when
    /// [`Han::Dictionary`] asks for it, every other run [`cjk_units`].
    fn push_cjk(&self, run: &str, out: &mut Vec<String>) -> Result<(), EvalError> {
        match self.options.han {
            Han::Dictionary(bigrams) if !run.chars().any(is_kana) => self
                .chinese
                .as_ref()
                .ok_or_else(|| {
                    EvalError::Engine("Han::Dictionary needs a Chinese dictionary".to_owned())
                })?
                .push_units(bigrams, run, out),
            Han::Bigrams | Han::Dictionary(_) => {
                out.extend(cjk_units(run));
                Ok(())
            }
        }
    }

    /// The units of an unspaced run: a Thai run through the dictionary when
    /// [`Thai::Dictionary`] asks for it, every other run grapheme bigrams.
    fn push_unspaced(&self, run: &str, out: &mut Vec<String>) -> Result<(), EvalError> {
        match self.options.thai {
            Thai::Dictionary(bigrams) if run.chars().all(is_thai) => self
                .thai
                .as_ref()
                .ok_or_else(|| {
                    EvalError::Engine("Thai::Dictionary needs a Thai dictionary".to_owned())
                })?
                .push_units(bigrams, run, out),
            Thai::Bigrams | Thai::Dictionary(_) => {
                out.extend(grapheme_bigrams(run));
                Ok(())
            }
        }
    }

    /// The units of a Hangul word, unless [`Hangul::Words`] leaves it to the other words.
    fn push_hangul(&self, word: &str, out: &mut Vec<String>) -> Result<Taken, EvalError> {
        match self.options.hangul {
            Hangul::Words => return Ok(Taken::No),
            Hangul::Bigrams => out.extend(grapheme_bigrams(word)),
            Hangul::Dictionary(bigrams) => self
                .korean
                .as_ref()
                .ok_or_else(|| {
                    EvalError::Engine("Hangul::Dictionary needs a Korean dictionary".to_owned())
                })?
                .push_units(bigrams, word, out)?,
        }
        Ok(Taken::Yes)
    }

    /// `word` without an elided article in front: what follows the first apostrophe (`'` or
    /// `’`) when what precedes it is one of the language's elided words.
    fn unelided<'w>(&self, word: &'w str) -> &'w str {
        word.split_once(['\'', '’'])
            .filter(|(article, rest)| !rest.is_empty() && self.elided.contains(article))
            .map_or(word, |(_, rest)| rest)
    }

    /// `text` after Gleaph's pre-pass, its diacritics folded when the options say so.
    fn normalized(&self, text: &str) -> String {
        let normalized = morph_dict::normalize::prepass(text);
        match self.options.diacritics {
            Diacritics::Keep => normalized,
            Diacritics::Fold => normalized
                .nfd()
                .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
                .nfc()
                .collect(),
        }
    }

    /// `word` without an elided article in front or a possessive `'s` behind (it goes, as in
    /// Lucene's English analyzer).
    fn bare<'w>(&self, word: &'w str) -> &'w str {
        let word = self.unelided(word);
        word.strip_suffix("'s")
            .or_else(|| word.strip_suffix("’s"))
            .unwrap_or(word)
    }

    /// The units of one word that is neither CJK nor unspaced.
    fn push_word(&self, word: &str, out: &mut Vec<String>) -> Result<(), EvalError> {
        let word = self.bare(word);
        if self.stops.contains(word) {
            return Ok(());
        }
        if word.chars().any(is_hangul) && self.push_hangul(word, out)? == Taken::Yes {
            return Ok(());
        }
        let Some(stemmer) = &self.stemmer else {
            out.push(word.to_owned());
            return Ok(());
        };
        let stem = stemmer.stem(word).into_owned();
        match self.options.forms {
            Forms::Stem => out.push(stem),
            Forms::SurfaceAndStem => {
                let inflected = stem != word;
                out.push(word.to_owned());
                out.extend(inflected.then_some(stem));
            }
            Forms::StemAndSurfaceField => {
                out.push(format!("{SURFACE_FIELD}{word}"));
                out.push(stem);
            }
        }
        Ok(())
    }
}

impl Analyzer for WordAnalyzer {
    fn name(&self) -> String {
        format!("words{}", self.options.suffix())
    }

    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError> {
        let normalized = self.normalized(text);
        let mut out = Vec::new();
        for (cut, chunk) in chunks(&normalized) {
            match cut {
                Cut::Cjk => self.push_cjk(chunk, &mut out)?,
                Cut::Unspaced => self.push_unspaced(chunk, &mut out)?,
                Cut::Spaced => chunk
                    .unicode_words()
                    .try_for_each(|word| self.push_word(word, &mut out))?,
            }
        }
        Ok(out)
    }

    /// Under [`StopWords::Weak`], the units of the query's stop words that none of its other
    /// words analyzes to: a stop word's stem (`have` of `having`, or under a four-character
    /// prefix `zelo` of Slovenian `zelo`) still counts when a word the query means shares it.
    fn stop_units(&self, query: &str) -> Result<HashSet<String>, EvalError> {
        if self.options.stop_words != StopWords::Weak {
            return Ok(HashSet::new());
        }
        let stops: HashSet<&str> = self.language.stop_words().iter().copied().collect();
        let normalized = self.normalized(query);
        let (mut stopped, mut meant) = (HashSet::new(), HashSet::new());
        let words = chunks(&normalized)
            .into_iter()
            .filter(|(cut, _)| *cut == Cut::Spaced)
            .flat_map(|(_, chunk)| chunk.unicode_words());
        for word in words {
            let mut units = Vec::new();
            self.push_word(word, &mut units)?;
            let side = if stops.contains(self.bare(word)) {
                &mut stopped
            } else {
                &mut meant
            };
            side.extend(units);
        }
        Ok(stopped.difference(&meant).cloned().collect())
    }

    /// Under [`Han::Dictionary`] with bigrams, a Chinese run's words and bigrams cover its
    /// characters twice: each unit written in ideographs alone is weak, a one-ideograph word
    /// of the dictionary (a lone ideograph's own unigram carries the bigram marker) past a
    /// tenth of the documents, any other past three tenths.
    fn weakness(&self, unit: &str) -> Option<Share> {
        if self.options.han != Han::Dictionary(SyllableBigrams::With) {
            return None;
        }
        let marked = unit.strip_prefix(BIGRAM_FIELD);
        let body = marked.unwrap_or(unit);
        if body.is_empty() || !body.chars().all(is_dictionary_ideograph) {
            return None;
        }
        let mut chars = body.chars();
        Some(match (marked, chars.next(), chars.next()) {
            (None, Some(_), None) => ONE_IDEOGRAPH_WORDS,
            _ => IDEOGRAPH_UNITS,
        })
    }
}

/// How common a one-ideograph Chinese word may be (的, 是, 在) and still count. On MIRACL-zh
/// and MLDR-zh, leaving these out past a tenth of the documents cost 0.001 and 0.002 nDCG@10
/// and made queries 1.6 and 1.3 times faster; every one of them left out cost up to 0.011.
const ONE_IDEOGRAPH_WORDS: Share = Share::percent(10);

/// How common any other unit of a Chinese run, a longer word or a bigram, may be and still
/// count. Past three tenths, beside [`ONE_IDEOGRAPH_WORDS`], MLDR-zh's queries were 1.2 times
/// faster again for 0.0005 nDCG@10; past a fifth they lost 0.007.
const IDEOGRAPH_UNITS: Share = Share::percent(30);

/// Whether `c` is of the CJK Unified Ideographs block, the characters of the Chinese
/// dictionary's words.
const fn is_dictionary_ideograph(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}')
}

/// Whether a word's units were already emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Taken {
    Yes,
    No,
}

/// How a stretch of text is cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    /// Kana and CJK ideographs: [`cjk_units`].
    Cjk,
    /// Thai, Lao, Khmer or Myanmar letters and marks, which UAX #29 leaves to a dictionary
    /// and would yield a word per character: grapheme bigrams.
    Unspaced,
    /// Everything else: UAX #29 words.
    Spaced,
}

impl Cut {
    fn of(c: char) -> Self {
        if matches!(class(c), Class::Cjk) {
            Self::Cjk
        } else if is_unspaced(c) {
            Self::Unspaced
        } else {
            Self::Spaced
        }
    }
}

/// `text` cut into maximal stretches of one [`Cut`].
fn chunks(text: &str) -> Vec<(Cut, &str)> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut current: Option<Cut> = None;
    for (at, c) in text.char_indices() {
        let next = Cut::of(c);
        if let Some(cut) = current.filter(|was| *was != next) {
            out.push((cut, text.get(start..at).unwrap_or_default()));
            start = at;
        }
        current = Some(next);
    }
    out.extend(current.map(|cut| (cut, text.get(start..).unwrap_or_default())));
    out
}

/// Thai, Lao, Myanmar and Khmer: scripts written without spaces between words.
const fn is_unspaced(c: char) -> bool {
    matches!(c, '\u{0E00}'..='\u{0EFF}' | '\u{1000}'..='\u{109F}' | '\u{1780}'..='\u{17FF}')
}

/// Hiragana or Katakana.
const fn is_kana(c: char) -> bool {
    matches!(c, '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FF}')
}

/// The Thai block.
const fn is_thai(c: char) -> bool {
    matches!(c, '\u{0E00}'..='\u{0E7F}')
}

/// Hangul syllables and jamo.
const fn is_hangul(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}')
}

/// Overlapping bigrams of the grapheme clusters of each whitespace-separated run; a lone
/// cluster stays a unigram.
fn grapheme_bigrams(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for run in text.split_whitespace() {
        let clusters: Vec<&str> = run.graphemes(true).collect();
        match clusters.as_slice() {
            [only] => out.push((*only).to_owned()),
            many => out.extend(many.windows(2).map(<[&str]>::concat)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analyze(code: &str, options: WordOptions, text: &str) -> Vec<String> {
        WordAnalyzer::new(Language::new(code), options)
            .analyze(text)
            .unwrap()
    }

    #[test]
    fn words_stay_whole_in_every_script() {
        assert_eq!(
            analyze(
                "en",
                WordOptions::plain(),
                "Running in 2019, Москва's café हिन्दी 東京都"
            ),
            [
                "running",
                "in",
                "2019",
                "москва",
                "café",
                "हिन्दी",
                "東京",
                "京都"
            ]
        );
    }

    #[test]
    fn snowball_forms() {
        let stemmed = WordOptions::plain().with_stemming(Stemming::Snowball);
        assert_eq!(analyze("en", stemmed, "running studies"), ["run", "studi"]);
        // Indonesian: Snowball's stemmer from `concorde-stem`.
        assert_eq!(
            analyze("id", stemmed, "pembangunan bukunya"),
            ["bangun", "buku"]
        );
        assert_eq!(
            analyze(
                "en",
                stemmed.with_forms(Forms::SurfaceAndStem),
                "running run"
            ),
            ["running", "run", "run"]
        );
        assert_eq!(
            analyze(
                "en",
                stemmed.with_forms(Forms::StemAndSurfaceField),
                "running"
            ),
            ["\u{1E}running", "run"]
        );
        // No Snowball stemmer for Korean: words stay as they are.
        assert_eq!(analyze("ko", stemmed, "running"), ["running"]);
    }

    #[test]
    fn snowball3_stems_languages_rust_stemmers_lacks() {
        let stemmed = WordOptions::plain().with_stemming(Stemming::Snowball);
        for (language, text) in [
            ("pl", "książkami książka"),
            ("cs", "knihami kniha"),
            ("uk", "книгами книга"),
            ("hr", "knjigama knjiga"),
            ("lt", "knygomis knyga"),
            ("et", "raamatutega raamat"),
        ] {
            let stems = analyze(language, stemmed, text);
            assert_eq!(stems.len(), 2, "{language}");
            assert_eq!(stems.first(), stems.get(1), "{language}: {stems:?}");
        }
    }

    #[test]
    fn hebrew_sheds_proclitics_and_plurals() {
        for stemming in [Stemming::Snowball, Stemming::Snowball3] {
            let stemmed = WordOptions::plain().with_stemming(stemming);
            assert_eq!(analyze("he", stemmed, "והספרים ספר"), ["ספר", "ספר"]);
        }
    }

    #[test]
    fn truncation_cuts_characters_in_every_language() {
        let cut = WordOptions::plain().with_stemming(Stemming::Truncate(5));
        assert_eq!(analyze("pl", cut, "kotami kot"), ["kotam", "kot"]);
        // Characters, not bytes: Devanagari vowel signs count as characters.
        assert_eq!(analyze("hi", cut, "किताबें"), ["किताब"]);
        let named = WordAnalyzer::new(
            Language::new("pl"),
            cut.with_forms(Forms::StemAndSurfaceField),
        );
        assert_eq!(named.name(), "words+trunc5+surface");
    }

    #[test]
    fn folding_and_stop_words() {
        let options = WordOptions::plain()
            .with_diacritics(Diacritics::Fold)
            .with_stop_words(StopWords::Drop);
        assert_eq!(analyze("fr", options, "le café"), ["cafe"]);
    }

    #[test]
    fn elided_articles_go_only_when_asked_and_only_in_their_language() {
        let options = WordOptions::plain().with_elision(Elision::Strip);
        assert_eq!(
            analyze("fr", options, "L'homme d’eau jusqu'ici aujourd'hui"),
            ["homme", "eau", "ici", "aujourd'hui"]
        );
        assert_eq!(
            analyze("it", options, "dell'anno un'altra c'è"),
            ["anno", "altra", "è"]
        );
        assert_eq!(analyze("fr", WordOptions::plain(), "l'homme"), ["l'homme"]);
        let french = WordAnalyzer::new(Language::new("fr"), options);
        assert_eq!(french.unelided("l'"), "l'");
        // English has no elided articles; its possessive still goes.
        assert_eq!(
            analyze("en", options, "l'homme o'neill's"),
            ["l'homme", "o'neill"]
        );
        let stemmed = options
            .with_stemming(Stemming::Snowball)
            .with_forms(Forms::StemAndSurfaceField);
        assert_eq!(analyze("fr", stemmed, "l'hommes"), ["\u{1E}hommes", "homm"]);
    }

    #[test]
    fn thai_and_hangul_bigrams() {
        let options = WordOptions::plain().with_hangul(Hangul::Bigrams);
        assert_eq!(
            analyze("th", options, "ภาษา ok 한국어"),
            ["ภา", "าษ", "ษา", "ok", "한국", "국어"]
        );
        assert_eq!(
            analyze("ko", WordOptions::plain(), "한국어를"),
            ["한국어를"]
        );
    }

    /// Runs of ideographs alone go to the Chinese dictionary, so without one they fail; a run
    /// with kana keeps its bigrams.
    #[test]
    fn han_runs_need_the_chinese_dictionary() {
        let options = WordOptions::plain().with_han(Han::Dictionary(SyllableBigrams::Without));
        let analyzer = WordAnalyzer::new(Language::new("zh"), options);
        assert!(analyzer.analyze("研究生命").is_err());
        assert_eq!(analyzer.analyze("走った").unwrap(), ["走っ", "った"]);
        assert_eq!(analyzer.name(), "words+zhdic");
    }

    /// Weak stop words stay in documents; in a query their units go, but for those a word
    /// the query means shares.
    #[test]
    fn weak_stop_words_stay_but_leave_queries() {
        let options = WordOptions::plain()
            .with_stemming(Stemming::Snowball)
            .with_forms(Forms::StemAndSurfaceField)
            .with_stop_words(StopWords::Weak);
        assert_eq!(
            analyze("en", options, "the having"),
            ["\u{1E}the", "the", "\u{1E}having", "have"]
        );
        let analyzer = WordAnalyzer::new(Language::new("en"), options);
        let units = |query| {
            let mut units: Vec<String> = analyzer.stop_units(query).unwrap().into_iter().collect();
            units.sort();
            units
        };
        assert_eq!(
            units("The having graph"),
            ["\u{1E}having", "\u{1E}the", "have", "the"]
        );
        assert_eq!(units("having haves"), ["\u{1E}having"]);
        assert_eq!(units("graph"), Vec::<String>::new());
        assert_eq!(analyzer.name(), "words+snowball+surface+weakstop");
        let kept = WordAnalyzer::new(Language::new("en"), WordOptions::plain());
        assert!(kept.stop_units("the").unwrap().is_empty());
    }

    /// With the dictionary's bigrams, the units of a Chinese run are weak: a one-ideograph
    /// word past a tenth of the documents, the rest past three tenths. Nothing else is.
    #[test]
    fn chinese_units_are_weak_beside_their_bigrams() {
        let with = WordAnalyzer::new(
            Language::new("zh"),
            WordOptions::plain().with_han(Han::Dictionary(SyllableBigrams::With)),
        );
        assert_eq!(with.weakness("的"), Some(Share::percent(10)));
        assert_eq!(with.weakness("研究"), Some(Share::percent(30)));
        assert_eq!(with.weakness("\u{1F}研究"), Some(Share::percent(30)));
        assert_eq!(with.weakness("\u{1F}研"), Some(Share::percent(30)));
        for unit in ["data", "走っ", "\u{1F}", "", "研a"] {
            assert_eq!(with.weakness(unit), None, "{unit:?}");
        }
        let without = WordAnalyzer::new(
            Language::new("zh"),
            WordOptions::plain().with_han(Han::Dictionary(SyllableBigrams::Without)),
        );
        assert_eq!(without.weakness("的"), None);
        let bigrams = WordAnalyzer::new(Language::new("zh"), WordOptions::plain());
        assert_eq!(bigrams.weakness("研究"), None);
    }

    #[test]
    fn names_list_the_modifiers() {
        let options = WordOptions::plain()
            .with_diacritics(Diacritics::Fold)
            .with_stemming(Stemming::Snowball)
            .with_forms(Forms::StemAndSurfaceField)
            .with_stop_words(StopWords::Drop)
            .with_elision(Elision::Strip)
            .with_hangul(Hangul::Bigrams);
        assert_eq!(
            WordAnalyzer::new(Language::new("en"), options).name(),
            "words+fold+elision+snowball+surface+stop+hangul"
        );
        assert_eq!(
            WordAnalyzer::new(Language::new("en"), WordOptions::plain()).name(),
            "words"
        );
    }
}
