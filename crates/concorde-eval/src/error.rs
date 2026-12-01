//! Everything that can stop a run, typed.

use std::fmt;
use std::path::PathBuf;

/// Why a dataset could not be loaded or an engine could not be evaluated.
#[derive(Debug)]
#[non_exhaustive]
pub enum EvalError {
    /// A dataset file could not be read.
    Io {
        /// The file.
        path: PathBuf,
        /// The underlying failure.
        source: std::io::Error,
    },
    /// A line of a dataset file is not in the BEIR format.
    Format {
        /// The file.
        path: PathBuf,
        /// One-based line number.
        line: usize,
        /// What was wrong with it.
        reason: String,
    },
    /// A dataset has no judged query whose relevant documents are in its corpus.
    NoJudgedQueries {
        /// The dataset directory.
        path: PathBuf,
    },
    /// The engine under test failed.
    Engine(String),
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Format { path, line, reason } => {
                write!(f, "{}:{line}: {reason}", path.display())
            }
            Self::NoJudgedQueries { path } => write!(
                f,
                "{}: no query has a relevant document in the corpus",
                path.display()
            ),
            Self::Engine(reason) => write!(f, "engine: {reason}"),
        }
    }
}

impl std::error::Error for EvalError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Format { .. } | Self::NoJudgedQueries { .. } | Self::Engine(_) => None,
        }
    }
}
