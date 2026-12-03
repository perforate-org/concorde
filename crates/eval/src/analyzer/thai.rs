//! Thai word segmentation over morph-dict's Thai dictionary, for the Thai runs of a
//! [`super::WordAnalyzer`].

use super::korean::SyllableBigrams;
use super::morph::{dictionary, open_dictionary, push_bigram_field};
use crate::error::EvalError;
use morph_dict::DictionaryProfile;
use std::path::Path;

/// The Thai dictionary morph-dict builds (`just thai`), opened under its Thai profile, the one
/// Gleaph loads.
#[derive(Debug, Clone)]
pub struct ThaiDictionary {
    analyzer: morph_dict::Analyzer,
}

impl ThaiDictionary {
    /// Opens the compiled dictionary in `dir` (`sys.dic`, `unk.dic`, `matrix.bin` and
    /// `char.bin`).
    ///
    /// # Errors
    ///
    /// [`EvalError::Io`] when an image cannot be read, [`EvalError::Engine`] when the images do
    /// not form a dictionary.
    pub fn open(dir: &Path) -> Result<Self, EvalError> {
        let analyzer = open_dictionary(dir, DictionaryProfile::thai())?;
        Ok(Self { analyzer })
    }

    /// The units of one Thai run: its words, then with `bigrams` its grapheme bigrams.
    pub(super) fn push_units(
        &self,
        bigrams: SyllableBigrams,
        run: &str,
        out: &mut Vec<String>,
    ) -> Result<(), EvalError> {
        out.extend(self.analyzer.analyze(run).map_err(dictionary)?);
        match bigrams {
            SyllableBigrams::Without => {}
            SyllableBigrams::With => push_bigram_field(run, out),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// The dictionary `MORPH_DICT_THAI` names; the tests skip without it.
    fn thai() -> Option<ThaiDictionary> {
        let dir = PathBuf::from(std::env::var_os("MORPH_DICT_THAI")?);
        Some(ThaiDictionary::open(&dir).unwrap())
    }

    #[test]
    fn words_and_bigrams() {
        let Some(dictionary) = thai() else {
            eprintln!("MORPH_DICT_THAI unset: skipped");
            return;
        };
        let mut out = Vec::new();
        dictionary
            .push_units(SyllableBigrams::Without, "ฉันชอบกินข้าวผัด", &mut out)
            .unwrap();
        assert_eq!(out, ["ฉัน", "ชอบ", "กิน", "ข้าวผัด"]);
        out.clear();
        dictionary
            .push_units(SyllableBigrams::With, "เด็กๆ", &mut out)
            .unwrap();
        assert_eq!(out, ["เด็ก", "\u{1F}เด็", "\u{1F}ด็ก", "\u{1F}กๆ"]);
    }
}
