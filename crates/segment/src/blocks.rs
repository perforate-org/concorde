//! The image's front-coded blocks: the term dictionary's and the document keys', and the
//! [`Key`]s the latter hand out. Both front-code their entries ([`front`]) in restart groups
//! ([`KEY_GROUP`](key_block::KEY_GROUP) and [`TERM_GROUP`](term_block::TERM_GROUP) entries)
//! behind a table of group starts, so a lookup decodes one group instead of the block from its
//! start.

mod front;
mod groups;
mod key;
mod key_block;
mod term_block;

pub use key::Key;
pub(crate) use key_block::{KeyGroups, put_key_block};
pub(crate) use term_block::{ListBase, TermBlockWriter, TermGroups, TermLists};
