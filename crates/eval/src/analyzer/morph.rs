//! Dictionary analysis: MeCab-format morphemes through `morph-dict`, optionally with CJK bigrams.

use super::{Analyzer, cjk_units};
use crate::error::EvalError;
use morph_dict::{
    ByteImage, DictionaryProfile, Emission, HeapImage, Workspace, container, normalize,
};
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;
use unicode_segmentation::UnicodeSegmentation;

/// Whether grapheme bigrams follow a word's morphemes (a Hangul word's syllables, a Thai run's
/// clusters).
///
/// Measured on MIRACL-ko and MLDR-ko, bigrams beside the morphemes trade short-document
/// precision for long-document recall (MIRACL-ko −0.035 nDCG@10, MLDR-ko +0.011) at twice the
/// postings and four to six times the query latency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SyllableBigrams {
    /// Morphemes only.
    Without,
    /// Morphemes, then the word's syllable bigrams behind the bigram prefix, terms of their
    /// own as in Gleaph's Japanese layer.
    With,
}

/// Whether a [`MorphAnalyzer`] also emits the CJK bigrams of [`super::SimpleAnalyzer`].
///
/// Bigrams find what a dictionary segments differently in a query and in a document (an unknown
/// compound, a name split another way), at the cost of a second posting per CJK character.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CjkBigrams {
    /// Morphemes only.
    Without,
    /// Morphemes, then every CJK bigram (and lone CJK character) of the text, each behind
    /// a control-character prefix so it stays a term of its own: a bigram never adds to the frequency of
    /// the morpheme it happens to spell, as if the two lived in separate fields whose scores add.
    With,
}

/// The prefix that keeps bigram units apart from morpheme units: a control character no
/// analyzed unit contains, since the dictionary drops it as a symbol.
pub(super) const BIGRAM_FIELD: char = '\u{1F}';

/// Japanese morphological analysis the way Gleaph's dictionary analyzer runs it.
///
/// The shared `morph-dict` pre-pass (NFKC, lowercase, variation-selector strip), Viterbi segmentation over
/// mecab-ipadic, the ipadic profile's drop set, and the kana counter fold on the emitted units.
/// The profile's [`Emission`] picks lemma, surface or both.
#[derive(Debug, Clone)]
pub struct MorphAnalyzer {
    analyzer: morph_dict::Analyzer,
    bigrams: CjkBigrams,
}

/// The compiled images a MeCab-format dictionary directory holds.
const IMAGES: [&str; 4] = ["sys.dic", "unk.dic", "matrix.bin", "char.bin"];

impl MorphAnalyzer {
    /// Opens the compiled mecab-ipadic in `dir` (the four images `IMAGES` names, for example
    /// the `dicdir` of `PyPI`'s `ipadic` 1.0.0).
    ///
    /// # Errors
    ///
    /// [`EvalError::Io`] when an image cannot be read, [`EvalError::Engine`] when the images do
    /// not form a dictionary.
    pub fn open_ipadic(
        dir: &Path,
        emission: Emission,
        bigrams: CjkBigrams,
    ) -> Result<Self, EvalError> {
        let profile = DictionaryProfile::japanese_ipadic().with_emission(emission);
        let analyzer = open_dictionary(dir, profile)?;
        Ok(Self { analyzer, bigrams })
    }
}

impl Analyzer for MorphAnalyzer {
    fn name(&self) -> String {
        let emission = match self.analyzer.profile().emission() {
            Emission::Lemma => "lemma",
            Emission::Surface => "surface",
            Emission::LemmaAndSurface => "lemma+surface",
            other => return format!("ipadic-{other:?}"),
        };
        let bigrams = match self.bigrams {
            CjkBigrams::Without => "",
            CjkBigrams::With => "+bigram",
        };
        format!("ipadic-{emission}{bigrams}")
    }

    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError> {
        let normalized = normalize::prepass(text);
        let mut units = analyze(&self.analyzer, &normalized)?;
        normalize::fold_units(&mut units);
        match self.bigrams {
            CjkBigrams::Without => {}
            CjkBigrams::With => {
                units
                    .extend(cjk_units(&normalized).map(|bigram| format!("{BIGRAM_FIELD}{bigram}")));
            }
        }
        Ok(units)
    }
}

/// Opens the compiled MeCab-format dictionary in `dir` (the four images `IMAGES` names) under
/// `profile`.
///
/// # Errors
///
/// [`EvalError::Io`] when an image cannot be read, [`EvalError::Engine`] when the images do not
/// form a dictionary.
pub(super) fn open_dictionary(
    dir: &Path,
    profile: DictionaryProfile,
) -> Result<morph_dict::Analyzer, EvalError> {
    let images = IMAGES
        .into_iter()
        .map(|name| {
            let path = dir.join(name);
            std::fs::read(&path)
                .map(|bytes| (name, bytes))
                .map_err(|source| EvalError::Io { path, source })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let image: Arc<dyn ByteImage> = Arc::new(HeapImage::from_vec(
        container::build(&images).map_err(dictionary)?,
    ));
    morph_dict::Analyzer::open(&image, profile).map_err(dictionary)
}

/// The units of `text` under `analyzer`'s profile, then with `bigrams` its grapheme bigrams
/// (a lone cluster stays a unigram) behind [`BIGRAM_FIELD`], terms of their own as in
/// Gleaph's Japanese layer.
pub(super) fn push_units(
    analyzer: &morph_dict::Analyzer,
    bigrams: SyllableBigrams,
    text: &str,
    out: &mut Vec<String>,
) -> Result<(), EvalError> {
    out.extend(analyze(analyzer, text)?);
    if bigrams == SyllableBigrams::Without {
        return Ok(());
    }
    let clusters: Vec<&str> = text.graphemes(true).collect();
    match clusters.as_slice() {
        [] => {}
        [only] => out.push(format!("{BIGRAM_FIELD}{only}")),
        many => out.extend(
            many.windows(2)
                .map(|pair| format!("{BIGRAM_FIELD}{}", pair.concat())),
        ),
    }
    Ok(())
}

thread_local! {
    /// The analysis buffers, kept between documents as the Text Index canister keeps them.
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::new());
}

/// The units of `text` under `analyzer`, through this thread's workspace.
fn analyze(analyzer: &morph_dict::Analyzer, text: &str) -> Result<Vec<String>, EvalError> {
    WORKSPACE
        .with_borrow_mut(|workspace| analyzer.analyze_in(text, workspace))
        .map_err(dictionary)
}

pub(super) fn dictionary(error: impl core::fmt::Display) -> EvalError {
    EvalError::Engine(format!("dictionary: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The dictionary `MORPH_DICT_IPADIC` names; the tests skip without it.
    fn ipadic(emission: Emission, bigrams: CjkBigrams) -> Option<MorphAnalyzer> {
        let dir = PathBuf::from(std::env::var_os("MORPH_DICT_IPADIC")?);
        Some(MorphAnalyzer::open_ipadic(&dir, emission, bigrams).unwrap())
    }

    #[test]
    fn emissions_and_bigrams() {
        let text = "東京都に住んでいる";
        let Some(lemma) = ipadic(Emission::Lemma, CjkBigrams::Without) else {
            eprintln!("MORPH_DICT_IPADIC unset: skipped");
            return;
        };
        assert_eq!(lemma.name(), "ipadic-lemma");
        assert_eq!(lemma.analyze(text).unwrap(), ["東京", "都", "住む", "いる"]);
        let dual = ipadic(Emission::LemmaAndSurface, CjkBigrams::With).unwrap();
        assert_eq!(dual.name(), "ipadic-lemma+surface+bigram");
        let bigrams = [
            "東京", "京都", "都に", "に住", "住ん", "んで", "でい", "いる",
        ]
        .map(|bigram| format!("{BIGRAM_FIELD}{bigram}"));
        let expected: Vec<String> = ["東京", "都", "住む", "住ん", "いる"]
            .map(str::to_owned)
            .into_iter()
            .chain(bigrams)
            .collect();
        assert_eq!(dual.analyze(text).unwrap(), expected);
    }

    #[test]
    fn a_missing_dictionary_is_an_io_error() {
        let missing = Path::new("/nonexistent/ipadic");
        let error =
            MorphAnalyzer::open_ipadic(missing, Emission::Lemma, CjkBigrams::Without).unwrap_err();
        assert!(matches!(error, EvalError::Io { .. }), "{error}");
    }
}
