//! Judged datasets in the BEIR layout.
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
