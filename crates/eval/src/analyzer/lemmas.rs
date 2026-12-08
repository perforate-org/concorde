//! Lookup lemmatization and light rule stemmers for languages Snowball does not cover.

use crate::error::EvalError;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// A table from inflected forms to lemmas (one `form<TAB>lemma` per line, lowercase), as
/// simplemma ships them per language. A word the table lacks stays as it is.
#[derive(Debug, Clone)]
pub struct Lemmas {
    table: Arc<HashMap<String, String>>,
}

impl Lemmas {
    /// The table in `path`.
    ///
    /// # Errors
    ///
    /// [`EvalError::Io`] when the file cannot be read, [`EvalError::Format`] for a line
    /// without a tab.
    pub fn load(path: &Path) -> Result<Self, EvalError> {
        let text = std::fs::read_to_string(path).map_err(|source| EvalError::Io {
            path: path.to_owned(),
            source,
        })?;
        let table = text
            .lines()
            .enumerate()
            .filter(|(_, line)| !line.is_empty())
            .map(|(index, line)| {
                line.split_once('\t')
                    .map(|(form, lemma)| (form.to_owned(), lemma.to_owned()))
                    .ok_or_else(|| EvalError::Format {
                        path: path.to_owned(),
                        line: index.saturating_add(1),
                        reason: "expected form<TAB>lemma".to_owned(),
                    })
            })
            .collect::<Result<HashMap<_, _>, _>>()?;
        Ok(Self {
            table: Arc::new(table),
        })
    }

    /// A table of `pairs`, for tests.
    #[must_use]
    pub fn from_pairs<'a>(pairs: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        Self {
            table: Arc::new(
                pairs
                    .into_iter()
                    .map(|(form, lemma)| (form.to_owned(), lemma.to_owned()))
                    .collect(),
            ),
        }
    }

    /// The lemma of `word`, when the table has it.
    #[must_use]
    pub fn lemma(&self, word: &str) -> Option<&str> {
        self.table.get(word).map(String::as_str)
    }
}

/// Lucene's `BulgarianStemmer` (Nakov's light stemmer: definite articles, plurals, final
/// vowels), as tables of suffix rules over `char`s.
pub(super) fn bulgarian(word: &str) -> String {
    let mut s: Vec<char> = word.chars().collect();
    if s.len() >= 4 && !first_rule(&mut s, &[(5, "ища", "")]) {
        apply(&mut s, ARTICLES);
        if !first_rule(&mut s, PLURALS) && !soft_plural(&mut s) {
            apply(&mut s, SHORT_PLURALS);
        }
        if s.len() > 3 {
            apply(&mut s, &[(0, "я", "")]);
            apply(&mut s, &[(0, "а", ""), (0, "о", ""), (0, "е", "")]);
        }
        apply(&mut s, &[(4, "ен", "н")]);
        hard_sign(&mut s);
    }
    s.into_iter().collect()
}

/// A suffix rule: a word longer than the bound ending in the suffix takes the replacement.
type Rule = (usize, &'static str, &'static str);

/// Definite articles (`removeArticle`).
const ARTICLES: &[Rule] = &[
    (6, "ият", ""),
    (5, "ът", ""),
    (5, "то", ""),
    (5, "те", ""),
    (5, "та", ""),
    (5, "ия", ""),
    (4, "ят", ""),
];

/// Plurals of long words (`removePlural`, its first rules).
const PLURALS: &[Rule] = &[
    (6, "овци", "о"),
    (6, "ове", ""),
    (6, "еве", "й"),
    (5, "ища", ""),
    (5, "та", ""),
    (5, "ци", "к"),
    (5, "зи", "г"),
];

/// Plurals of shorter words (`removePlural`, its last rules).
const SHORT_PLURALS: &[Rule] = &[(4, "си", "х"), (4, "и", "")];

/// Applies the first rule of `rules` that matches, if any.
fn apply(s: &mut Vec<char>, rules: &[Rule]) {
    let _matched = first_rule(s, rules);
}

/// Applies the first rule of `rules` that matches; whether one did.
fn first_rule(s: &mut Vec<char>, rules: &[Rule]) -> bool {
    rules.iter().any(|&(bound, suffix, replacement)| {
        let suffix: Vec<char> = suffix.chars().collect();
        let keep = s.len().saturating_sub(suffix.len());
        let matched = s.len() > bound && s.get(keep..) == Some(suffix.as_slice());
        if matched {
            s.truncate(keep);
            s.extend(replacement.chars());
        }
        matched
    })
}

/// `е?и` at the end of a word of more than five letters becomes `я?` (`removePlural`); whether
/// it did.
fn soft_plural(s: &mut Vec<char>) -> bool {
    let [.., 'е', middle, 'и'] = s.as_slice() else {
        return false;
    };
    let middle = *middle;
    if s.len() <= 5 {
        return false;
    }
    s.truncate(s.len().saturating_sub(3));
    s.extend(['я', middle]);
    true
}

/// `ъ?` at the end of a word of more than five letters becomes `?`.
fn hard_sign(s: &mut Vec<char>) {
    if let [.., 'ъ', last] = s.as_slice()
        && s.len() > 5
    {
        let last = *last;
        s.truncate(s.len().saturating_sub(2));
        s.push(last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nouns with articles and plurals reach the same stem, as in Lucene.
    #[test]
    fn bulgarian_matches_lucene() {
        for (word, stem) in [
            ("компютри", "компютр"),
            ("компютър", "компютр"),
            ("градове", "град"),
            ("град", "град"),
            ("книгата", "книг"),
            ("книги", "книг"),
            ("красивият", "красив"),
        ] {
            assert_eq!(bulgarian(word), stem, "{word}");
        }
    }

    #[test]
    fn lemmas_look_up_or_leave_words() {
        let lemmas = Lemmas::from_pairs([("knihami", "kniha")]);
        assert_eq!(lemmas.lemma("knihami"), Some("kniha"));
        assert_eq!(lemmas.lemma("dom"), None);
    }
}
