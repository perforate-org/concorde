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
/// vowels), written out for `char`s.
#[must_use]
pub(super) fn bulgarian(word: &str) -> String {
    let mut s: Vec<char> = word.chars().collect();
    let len = bulgarian_len(&mut s);
    s.truncate(len);
    s.into_iter().collect()
}

fn ends(s: &[char], len: usize, suffix: &str) -> bool {
    let suffix: Vec<char> = suffix.chars().collect();
    len >= suffix.len()
        && s.get(len.saturating_sub(suffix.len())..len)
            .is_some_and(|tail| tail == suffix.as_slice())
}

fn set(s: &mut [char], index: usize, c: char) {
    if let Some(slot) = s.get_mut(index) {
        *slot = c;
    }
}

fn bulgarian_len(s: &mut [char]) -> usize {
    let mut len = s.len();
    if len < 4 {
        return len;
    }
    if len > 5 && ends(s, len, "ища") {
        return len.saturating_sub(3);
    }
    len = remove_article(s, len);
    len = remove_plural(s, len);
    if len > 3 {
        if ends(s, len, "я") {
            len = len.saturating_sub(1);
        }
        if ends(s, len, "а") || ends(s, len, "о") || ends(s, len, "е") {
            len = len.saturating_sub(1);
        }
    }
    if len > 4 && ends(s, len, "ен") {
        set(s, len.saturating_sub(2), 'н');
        len = len.saturating_sub(1);
    }
    if len > 5 && s.get(len.saturating_sub(2)) == Some(&'ъ') {
        if let Some(&last) = s.get(len.saturating_sub(1)) {
            set(s, len.saturating_sub(2), last);
        }
        len = len.saturating_sub(1);
    }
    len
}

fn remove_article(s: &[char], len: usize) -> usize {
    if len > 6 && ends(s, len, "ият") {
        return len.saturating_sub(3);
    }
    if len > 5
        && ["ът", "то", "те", "та", "ия"]
            .iter()
            .any(|a| ends(s, len, a))
    {
        return len.saturating_sub(2);
    }
    if len > 4 && ends(s, len, "ят") {
        return len.saturating_sub(2);
    }
    len
}

fn remove_plural(s: &mut [char], len: usize) -> usize {
    if len > 6 {
        if ends(s, len, "овци") || ends(s, len, "ове") {
            return len.saturating_sub(3);
        }
        if ends(s, len, "еве") {
            set(s, len.saturating_sub(3), 'й');
            return len.saturating_sub(2);
        }
    }
    if len > 5 {
        if ends(s, len, "ища") {
            return len.saturating_sub(3);
        }
        if ends(s, len, "та") {
            return len.saturating_sub(2);
        }
        if ends(s, len, "ци") {
            set(s, len.saturating_sub(2), 'к');
            return len.saturating_sub(1);
        }
        if ends(s, len, "зи") {
            set(s, len.saturating_sub(2), 'г');
            return len.saturating_sub(1);
        }
        if s.get(len.saturating_sub(3)) == Some(&'е') && s.get(len.saturating_sub(1)) == Some(&'и')
        {
            set(s, len.saturating_sub(3), 'я');
            return len.saturating_sub(1);
        }
    }
    if len > 4 {
        if ends(s, len, "си") {
            set(s, len.saturating_sub(2), 'х');
            return len.saturating_sub(1);
        }
        if ends(s, len, "и") {
            return len.saturating_sub(1);
        }
    }
    len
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
