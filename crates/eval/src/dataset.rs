//! Judged datasets in the BEIR layout, and their queries as people mistype them
//! ([`Perturbation`]).
//!
//! A dataset directory holds three files, the layout BEIR, MIRACL and MLDR converters share
//! (`scripts/fetch_datasets.py` writes it for every dataset the harness uses):
//!
//! ```text
//! corpus.jsonl         {"_id": "d1", "title": "...", "text": "..."}   one document a line
//! queries.jsonl        {"_id": "q1", "text": "..."}                   one query a line
//! qrels/<split>.tsv    query-id <TAB> corpus-id <TAB> grade           optional header line
//! ```
//!
//! Loading resolves judgments to document ordinals once, so metrics never touch strings. A query
//! counts only when at least one of its positively graded documents is in the corpus: queries
//! without judgments say nothing about ranking quality and would dilute every mean.

use crate::error::EvalError;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

/// One document: its dataset id and the text an engine indexes (title, then body).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Document {
    id: String,
    text: String,
}

impl Document {
    /// A document with `id` whose indexed text is `text`.
    #[must_use]
    pub const fn new(id: String, text: String) -> Self {
        Self { id, text }
    }

    /// The dataset's id for the document.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The text to index: the title and the body, separated by a newline when both exist.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// A query with its relevance judgments, resolved to document ordinals.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct JudgedQuery {
    id: String,
    text: String,
    relevant: Vec<(u32, u32)>,
}

impl JudgedQuery {
    /// The query `id` asking `text`, with `relevant` as [`Self::relevant`] lists them.
    #[must_use]
    pub const fn new(id: String, text: String, relevant: Vec<(u32, u32)>) -> Self {
        Self { id, text, relevant }
    }

    /// The dataset's id for the query.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The query text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// `(document ordinal, grade)` for every document judged relevant (grade above zero).
    #[must_use]
    pub fn relevant(&self) -> &[(u32, u32)] {
        &self.relevant
    }
}

/// A corpus and the judged queries over it.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Dataset {
    name: String,
    documents: Vec<Document>,
    queries: Vec<JudgedQuery>,
}

#[derive(Deserialize)]
struct CorpusLine {
    #[serde(rename = "_id")]
    id: String,
    #[serde(default)]
    title: String,
    text: String,
}

#[derive(Deserialize)]
struct QueryLine {
    #[serde(rename = "_id")]
    id: String,
    text: String,
}

impl Dataset {
    /// Loads the BEIR-layout dataset in `dir`, judged by `qrels/<split>.tsv`. The dataset is
    /// named after the directory.
    ///
    /// # Errors
    ///
    /// [`EvalError::Io`] when a file cannot be read, [`EvalError::Format`] when a line is not in
    /// the layout, [`EvalError::NoJudgedQueries`] when no query has a relevant document in the
    /// corpus.
    pub fn load_beir(dir: impl AsRef<Path>, split: &str) -> Result<Self, EvalError> {
        let dir = dir.as_ref();
        let documents = read_jsonl(&dir.join("corpus.jsonl"), |line: CorpusLine| {
            let text = if line.title.is_empty() {
                line.text
            } else {
                format!("{}\n{}", line.title, line.text)
            };
            Document::new(line.id, text)
        })?;
        let texts: HashMap<String, String> =
            read_jsonl(&dir.join("queries.jsonl"), |line: QueryLine| {
                (line.id, line.text)
            })?
            .into_iter()
            .collect();
        let ordinals: HashMap<&str, u32> = documents
            .iter()
            .zip(0_u32..)
            .map(|(document, ordinal)| (document.id(), ordinal))
            .collect();
        let qrels = read_qrels(&dir.join("qrels").join(format!("{split}.tsv")), &ordinals)?;
        let mut queries: Vec<JudgedQuery> = qrels
            .into_iter()
            .filter_map(|(id, mut relevant)| {
                let text = texts.get(&id)?.clone();
                relevant.sort_unstable();
                Some(JudgedQuery { id, text, relevant })
            })
            .collect();
        if queries.is_empty() {
            return Err(EvalError::NoJudgedQueries {
                path: dir.to_path_buf(),
            });
        }
        queries.sort_by(|a, b| a.id.cmp(&b.id));
        let name = dir.file_name().map_or_else(
            || dir.display().to_string(),
            |name| name.to_string_lossy().into_owned(),
        );
        Ok(Self {
            name,
            documents,
            queries,
        })
    }

    /// The dataset's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Every document; a document's ordinal is its index here.
    #[must_use]
    pub fn documents(&self) -> &[Document] {
        &self.documents
    }

    /// Every query with at least one relevant document in the corpus, ordered by id.
    #[must_use]
    pub fn queries(&self) -> &[JudgedQuery] {
        &self.queries
    }

    /// The same corpus named `name`, asked `queries` instead.
    #[must_use]
    pub fn with_queries(&self, name: String, queries: Vec<JudgedQuery>) -> Self {
        Self {
            name,
            documents: self.documents.clone(),
            queries,
        }
    }
}

fn open(path: &Path) -> Result<BufReader<File>, EvalError> {
    File::open(path)
        .map(BufReader::new)
        .map_err(|source| io_error(path, source))
}

fn io_error(path: &Path, source: std::io::Error) -> EvalError {
    EvalError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn format_error(path: &Path, index: usize, reason: String) -> EvalError {
    EvalError::Format {
        path: PathBuf::from(path),
        line: index.saturating_add(1),
        reason,
    }
}

/// Every non-blank line of `path`, with its zero-based index.
fn lines(path: &Path) -> Result<Vec<(usize, String)>, EvalError> {
    let mut out = Vec::new();
    for (index, line) in open(path)?.lines().enumerate() {
        let line = line.map_err(|source| io_error(path, source))?;
        if !line.trim().is_empty() {
            out.push((index, line));
        }
    }
    Ok(out)
}

fn read_jsonl<L, T>(path: &Path, mut convert: impl FnMut(L) -> T) -> Result<Vec<T>, EvalError>
where
    L: for<'de> Deserialize<'de>,
{
    lines(path)?
        .into_iter()
        .map(|(index, line)| {
            serde_json::from_str(&line)
                .map(&mut convert)
                .map_err(|error| format_error(path, index, error.to_string()))
        })
        .collect()
}

/// Positive judgments per query id; judgments of documents outside the corpus are dropped.
fn read_qrels(
    path: &Path,
    ordinals: &HashMap<&str, u32>,
) -> Result<HashMap<String, Vec<(u32, u32)>>, EvalError> {
    let mut qrels: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
    for (index, line) in lines(path)? {
        let mut fields = line.split('\t');
        let (Some(query), Some(document), Some(grade)) =
            (fields.next(), fields.next(), fields.next())
        else {
            return Err(format_error(
                path,
                index,
                "expected three tab-separated fields".to_owned(),
            ));
        };
        let Ok(grade) = grade.trim().parse::<i64>() else {
            if index == 0 {
                continue; // The header line.
            }
            return Err(format_error(
                path,
                index,
                format!("grade {grade:?} is not an integer"),
            ));
        };
        let (Ok(grade @ 1..), Some(&ordinal)) = (u32::try_from(grade), ordinals.get(document))
        else {
            continue;
        };
        qrels
            .entry(query.to_owned())
            .or_default()
            .push((ordinal, grade));
    }
    Ok(qrels)
}

/// How queries change before they are searched: one typo in a word, or the last word cut short
/// as a search box sees it while the user is still typing.
///
/// Each change is a function of the query's id and text alone, so every run of every engine
/// sees the same queries. Only words of four or more letters change, and only in scripts that
/// put spaces between words: a CJK or Thai run is a phrase here, not a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Perturbation {
    /// One edit (a deletion, an insertion, a substitution or a swap of neighbours) in one word.
    Typo,
    /// The last word cut to half its letters, at least three.
    Truncate,
}

impl Perturbation {
    /// The suffix of a perturbed dataset's name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Typo => "typo",
            Self::Truncate => "truncate",
        }
    }

    /// `dataset` with every query changed, named `<name>+<perturbation>`.
    #[must_use]
    pub fn dataset(self, dataset: &Dataset) -> Dataset {
        let queries = dataset
            .queries()
            .iter()
            .map(|query| {
                JudgedQuery::new(
                    query.id().to_owned(),
                    self.apply(query.id(), query.text()),
                    query.relevant().to_vec(),
                )
            })
            .collect();
        dataset.with_queries(format!("{}+{}", dataset.name(), self.name()), queries)
    }

    /// `text`, the query `id`, as this perturbation changes it; unchanged when no word fits.
    /// Punctuation around a word stays; a truncated query loses what followed its last word, as
    /// a query still being typed has not reached it.
    #[must_use]
    pub fn apply(self, id: &str, text: &str) -> String {
        let hash = fnv1a(id.as_bytes()) ^ fnv1a(text.as_bytes());
        let text = match self {
            Self::Typo => text,
            Self::Truncate => text.trim_end_matches(|c: char| !c.is_alphanumeric()),
        };
        let words: Vec<&str> = text.split(' ').collect();
        let fits = |word: &&str| {
            let letters = core_of(word);
            letters.chars().count() >= 4 && letters.chars().all(is_spaced_letter)
        };
        let fitting: Vec<usize> = (0..words.len())
            .filter(|&at| words.get(at).is_some_and(&fits))
            .collect();
        let target = match self {
            Self::Typo => usize::try_from(
                hash.checked_rem(u64::try_from(fitting.len()).unwrap_or(1))
                    .unwrap_or(0),
            )
            .ok()
            .and_then(|pick| fitting.get(pick).copied()),
            Self::Truncate => words
                .len()
                .checked_sub(1)
                .filter(|last| fitting.contains(last)),
        };
        let Some(target) = target else {
            return text.to_owned();
        };
        words
            .iter()
            .enumerate()
            .map(|(at, word)| {
                if at != target {
                    return (*word).to_owned();
                }
                let core = core_of(word);
                let (lead, trail) = word.split_once(core).unwrap_or_default();
                let letters: Vec<char> = core.chars().collect();
                let changed: String = match self {
                    Self::Typo => typo(&letters, hash >> 16),
                    Self::Truncate => letters
                        .iter()
                        .take(letters.len().div_ceil(2).max(3))
                        .collect(),
                };
                format!("{lead}{changed}{trail}")
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// `word` without the punctuation around it.
fn core_of(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_alphanumeric())
}

/// `letters` with one edit chosen by `seed`: a deletion, an insertion of one of its letters, a
/// substitution by another of its letters or a swap of two different neighbours. An edit that
/// would change nothing deletes instead.
fn typo(letters: &[char], seed: u64) -> String {
    let len = letters.len();
    let pick = |shift: u32| {
        usize::try_from(
            (seed >> shift)
                .checked_rem(u64::try_from(len).unwrap_or(1))
                .unwrap_or(0),
        )
        .unwrap_or(0)
    };
    let (at, other) = (pick(8), pick(24));
    let mut out: Vec<char> = letters.to_vec();
    let changed = match seed % 4 {
        0 => false,
        1 => letters.get(other).is_some_and(|&letter| {
            out.insert(at, letter);
            true
        }),
        2 => substitute(&mut out, at, letters.get(other).copied()),
        _ => swap_neighbours(&mut out, at.min(len.saturating_sub(2))),
    };
    if !changed && at < out.len() {
        let _ = out.remove(at);
    }
    out.into_iter().collect()
}

/// Puts `by` at `at` when it is a different letter; whether it did.
fn substitute(letters: &mut [char], at: usize, by: Option<char>) -> bool {
    match (letters.get_mut(at), by) {
        (Some(here), Some(there)) if *here != there => {
            *here = there;
            true
        }
        _ => false,
    }
}

/// Swaps the letters at `first` and the one after when they differ; whether it did.
fn swap_neighbours(letters: &mut [char], first: usize) -> bool {
    let second = first.saturating_add(1);
    let differ = matches!((letters.get(first), letters.get(second)), (Some(a), Some(b)) if a != b);
    if differ {
        letters.swap(first, second);
    }
    differ
}

/// Whether `c` is a letter of a script that separates words with spaces.
fn is_spaced_letter(c: char) -> bool {
    c.is_alphabetic()
        && !matches!(c, '\u{0E00}'..='\u{0EFF}' | '\u{1000}'..='\u{109F}' | '\u{1780}'..='\u{17FF}' | '\u{3000}'..)
}

/// 64-bit FNV-1a of `bytes`.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typo_changes_one_long_word_by_one_edit() {
        for id in ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8"] {
            let changed = Perturbation::Typo.apply(id, "the quick brown fox");
            let words: Vec<&str> = changed.split(' ').collect();
            assert_eq!(words.len(), 4);
            assert_eq!(words[0], "the");
            assert_eq!(words[3], "fox");
            let differing = [("quick", words[1]), ("brown", words[2])]
                .iter()
                .filter(|(was, now)| was != now)
                .count();
            assert_eq!(differing, 1, "{changed}");
            assert_eq!(Perturbation::Typo.apply(id, "the quick brown fox"), changed);
        }
        assert_eq!(
            Perturbation::Typo.apply("q", "a cat 東京タワー"),
            "a cat 東京タワー"
        );
    }

    #[test]
    fn truncation_cuts_the_last_word_to_half() {
        assert_eq!(
            Perturbation::Truncate.apply("q", "graph database"),
            "graph data"
        );
        assert_eq!(
            Perturbation::Truncate.apply("q", "what is rust"),
            "what is rus"
        );
        assert_eq!(Perturbation::Truncate.apply("q", "learn go"), "learn go");
        assert_eq!(Perturbation::Truncate.apply("q", "find links"), "find lin");
        assert_eq!(
            Perturbation::Truncate.apply("q", "proteins bind (in vivo)."),
            "proteins bind (in viv"
        );
        assert_eq!(Perturbation::Typo.apply("q", "(x) y."), "(x) y.");
    }
}
