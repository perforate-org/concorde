//! Dictionary segmentation for the script runs of a [`super::WordAnalyzer`] that spaces do not
//! cut into words: Hangul words over mecab-ko-dic, Thai runs over morph-dict's Thai dictionary,
//! runs of ideographs over its Chinese dictionary.

use super::morph::{SyllableBigrams, open_dictionary, push_units};
use crate::error::EvalError;
use morph_dict::DictionaryProfile;
use std::path::Path;

/// A compiled MeCab-format dictionary opened under the profile Gleaph loads it with.
#[derive(Debug, Clone)]
pub struct ScriptDictionary {
    analyzer: morph_dict::Analyzer,
}

impl ScriptDictionary {
    /// Opens the compiled mecab-ko-dic in `dir` (`sys.dic`, `unk.dic`, `matrix.bin` and
    /// `char.bin`, as `mecab-dict-index` writes them) under the Korean profile: stems of
    /// inflected words, particles and endings dropped.
    ///
    /// # Errors
    ///
    /// [`EvalError::Io`] when an image cannot be read, [`EvalError::Engine`] when the images do
    /// not form a dictionary.
    pub fn korean(dir: &Path) -> Result<Self, EvalError> {
        Self::open(dir, DictionaryProfile::korean_mecab_ko_dic())
    }

    /// Opens the Thai dictionary morph-dict's `just thai` builds, in `dir`, under the Thai
    /// profile: each word's surface, signs such as ๆ dropped.
    ///
    /// # Errors
    ///
    /// As [`Self::korean`].
    pub fn thai(dir: &Path) -> Result<Self, EvalError> {
        Self::open(dir, DictionaryProfile::thai())
    }

    /// Opens the Chinese dictionary morph-dict's `just chinese` builds, in `dir`, under the
    /// Chinese profile: each word's surface.
    ///
    /// # Errors
    ///
    /// As [`Self::korean`].
    pub fn chinese(dir: &Path) -> Result<Self, EvalError> {
        Self::open(dir, DictionaryProfile::chinese())
    }

    fn open(dir: &Path, profile: DictionaryProfile) -> Result<Self, EvalError> {
        Ok(Self {
            analyzer: open_dictionary(dir, profile)?,
        })
    }

    /// The units of one run: the profile's units, then with `bigrams` its grapheme bigrams.
    pub(super) fn push_units(
        &self,
        bigrams: SyllableBigrams,
        run: &str,
        out: &mut Vec<String>,
    ) -> Result<(), EvalError> {
        push_units(&self.analyzer, bigrams, run, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The dictionary the variable `name` names, opened by `open`; the tests skip without it.
    fn named(
        name: &str,
        open: fn(&Path) -> Result<ScriptDictionary, EvalError>,
    ) -> Option<ScriptDictionary> {
        let Some(dir) = std::env::var_os(name) else {
            eprintln!("{name} unset: skipped");
            return None;
        };
        Some(open(&PathBuf::from(dir)).unwrap())
    }

    fn units(dictionary: &ScriptDictionary, bigrams: SyllableBigrams, run: &str) -> Vec<String> {
        let mut out = Vec::new();
        dictionary.push_units(bigrams, run, &mut out).unwrap();
        out
    }

    #[test]
    fn korean_stems_and_bigrams() {
        let Some(dictionary) = named("MORPH_DICT_KODIC", ScriptDictionary::korean) else {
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

    #[test]
    fn chinese_words_and_bigrams() {
        let Some(dictionary) = named("MORPH_DICT_CHINESE", ScriptDictionary::chinese) else {
            return;
        };
        assert_eq!(
            units(&dictionary, SyllableBigrams::Without, "研究生命起源"),
            ["研究", "生命", "起源"]
        );
        assert_eq!(
            units(&dictionary, SyllableBigrams::With, "生命"),
            ["生命", "\u{1F}生命"]
        );
    }

    #[test]
    fn thai_words_and_bigrams() {
        let Some(dictionary) = named("MORPH_DICT_THAI", ScriptDictionary::thai) else {
            return;
        };
        assert_eq!(
            units(&dictionary, SyllableBigrams::Without, "ฉันชอบกินข้าวผัด"),
            ["ฉัน", "ชอบ", "กิน", "ข้าวผัด"]
        );
        assert_eq!(
            units(&dictionary, SyllableBigrams::With, "เด็กๆ"),
            ["เด็ก", "\u{1F}เด็", "\u{1F}ด็ก", "\u{1F}กๆ"]
        );
    }
}
