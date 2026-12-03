//! Korean morphological analysis over mecab-ko-dic, for the Hangul words of a
//! [`super::WordAnalyzer`].

use super::morph::{BIGRAM_FIELD, dictionary, open_dictionary};
use crate::error::EvalError;
use morph_dict::DictionaryProfile;
use std::path::Path;
use unicode_segmentation::UnicodeSegmentation;

/// Whether syllable bigrams follow a Hangul word's morphemes.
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

/// mecab-ko-dic opened under `morph-dict`'s Korean profile, the one Gleaph loads.
#[derive(Debug, Clone)]
pub struct KoreanDictionary {
    analyzer: morph_dict::Analyzer,
}

impl KoreanDictionary {
    /// Opens the compiled mecab-ko-dic in `dir` (`sys.dic`, `unk.dic`, `matrix.bin` and
    /// `char.bin`, as `mecab-dict-index` writes them).
    ///
    /// # Errors
    ///
    /// [`EvalError::Io`] when an image cannot be read, [`EvalError::Engine`] when the images do
    /// not form a dictionary.
    pub fn open(dir: &Path) -> Result<Self, EvalError> {
        let analyzer = open_dictionary(dir, DictionaryProfile::korean_mecab_ko_dic())?;
        Ok(Self { analyzer })
    }

    /// The units of one Hangul word: the profile's lemmas, then with `bigrams` the syllable
    /// bigrams.
    pub(super) fn push_units(
        &self,
        bigrams: SyllableBigrams,
        word: &str,
        out: &mut Vec<String>,
    ) -> Result<(), EvalError> {
        out.extend(self.analyzer.analyze(word).map_err(dictionary)?);
        match bigrams {
            SyllableBigrams::Without => {}
            SyllableBigrams::With => {
                let syllables: Vec<&str> = word.graphemes(true).collect();
                match syllables.as_slice() {
                    [] => {}
                    [only] => out.push(format!("{BIGRAM_FIELD}{only}")),
                    many => out.extend(
                        many.windows(2)
                            .map(|pair| format!("{BIGRAM_FIELD}{}", pair.concat())),
                    ),
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The dictionary `MORPH_DICT_KODIC` names; the tests skip without it.
    fn kodic() -> Option<KoreanDictionary> {
        let dir = PathBuf::from(std::env::var_os("MORPH_DICT_KODIC")?);
        Some(KoreanDictionary::open(&dir).unwrap())
    }

    fn units(dictionary: &KoreanDictionary, bigrams: SyllableBigrams, word: &str) -> Vec<String> {
        let mut out = Vec::new();
        dictionary.push_units(bigrams, word, &mut out).unwrap();
        out
    }

    #[test]
    fn stems_and_bigrams() {
        let Some(dictionary) = kodic() else {
            eprintln!("MORPH_DICT_KODIC unset: skipped");
            return;
        };
        let without = SyllableBigrams::Without;
        assert_eq!(units(&dictionary, without, "갔어요"), ["가"]);
        assert_eq!(units(&dictionary, without, "아름다운"), ["아름답"]);
        assert_eq!(units(&dictionary, without, "대한민국의"), ["대한민국"]);
        assert_eq!(
            units(&dictionary, SyllableBigrams::With, "학교에서"),
            ["학교", "\u{1F}학교", "\u{1F}교에", "\u{1F}에서"]
        );
    }
}
