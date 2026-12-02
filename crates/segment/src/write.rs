//! Writing documents as a new segment.

use crate::build::{DocStage, Pace};
use crate::error::BuildError;
use crate::field::{FieldId, Schema};
use crate::layout::term_key;
use crate::spool::MemorySpool;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use concorde_index::Posting;

/// One document as its analyzer left it: a key and, per field, the units of its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Document {
    key: Vec<u8>,
    fields: BTreeMap<FieldId, FieldText>,
}

/// One field of a document: how many units it has, and how often each term occurs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct FieldText {
    len: u32,
    tfs: BTreeMap<Vec<u8>, u32>,
}

impl Document {
    /// A document with key `key` and no text yet.
    #[must_use]
    pub fn new(key: impl Into<Vec<u8>>) -> Self {
        Self {
            key: key.into(),
            fields: BTreeMap::new(),
        }
    }

    /// Adds analyzed `units` to `field`; adding to a field again continues its text.
    pub fn add<T: AsRef<[u8]>>(&mut self, field: FieldId, units: impl IntoIterator<Item = T>) {
        let text = self.fields.entry(field).or_default();
        for unit in units {
            text.len = text.len.saturating_add(1);
            let tf = text.tfs.entry(unit.as_ref().to_vec()).or_default();
            *tf = tf.saturating_add(1);
        }
    }

    /// The document's key.
    #[must_use]
    pub fn key(&self) -> &[u8] {
        &self.key
    }
}

/// Collects documents and writes them as one segment image.
///
/// Documents may arrive in any order; the segment numbers them in key order.
#[derive(Clone, Debug)]
pub struct SegmentWriter {
    schema: Schema,
    docs: BTreeMap<Vec<u8>, BTreeMap<FieldId, FieldText>>,
}

impl SegmentWriter {
    /// A writer of segments over `schema`.
    #[must_use]
    pub const fn new(schema: Schema) -> Self {
        Self {
            schema,
            docs: BTreeMap::new(),
        }
    }

    /// Adds `document`.
    ///
    /// # Errors
    ///
    /// [`BuildError::UnknownField`] when it has text for a field the schema does not list, and
    /// [`BuildError::DuplicateKey`] when a document with its key was already added.
    pub fn add(&mut self, document: Document) -> Result<(), BuildError> {
        if let Some(field) = document
            .fields
            .keys()
            .find(|&&field| self.schema.position(field).is_none())
        {
            return Err(BuildError::UnknownField(*field));
        }
        if self.docs.contains_key(&document.key) {
            return Err(BuildError::DuplicateKey(document.key));
        }
        let _absent = self.docs.insert(document.key, document.fields);
        Ok(())
    }

    /// Documents added so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Whether no document was added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// The segment image of every document added.
    ///
    /// # Errors
    ///
    /// [`BuildError::TooManyDocuments`] past `u32::MAX` documents, and
    /// [`BuildError::Postings`] when a posting list cannot be encoded.
    pub fn finish(self) -> Result<Vec<u8>, BuildError> {
        let mut spool = MemorySpool::default();
        let mut stage = DocStage::new(self.schema.clone());
        let mut terms: BTreeMap<Vec<u8>, Vec<Posting>> = BTreeMap::new();
        for (key, fields) in self.docs {
            let lengths: Vec<u32> = self
                .schema
                .fields()
                .iter()
                .map(|spec| fields.get(&spec.id()).map_or(0, |text| text.len))
                .collect();
            let docid = stage.add(&mut spool, &key, &lengths)?;
            add_postings(&mut terms, docid, fields);
        }
        let mut stage = stage.end(&mut spool)?;
        for (key, postings) in terms {
            stage.push(&mut spool, &key, &postings)?;
        }
        let mut assembly = stage.end(&mut spool)?;
        let mut pace = Pace::new(|| true);
        while assembly.step(&mut spool, &mut pace)?.is_none() {}
        Ok(spool.into_image())
    }
}

/// Adds a document's postings: one per term of each field, its frequency capped at 255.
fn add_postings(
    terms: &mut BTreeMap<Vec<u8>, Vec<Posting>>,
    docid: u32,
    fields: BTreeMap<FieldId, FieldText>,
) {
    let postings = fields.into_iter().flat_map(|(field, text)| {
        text.tfs
            .into_iter()
            .map(move |(term, tf)| (term_key(field, &term), tf))
    });
    for (key, tf) in postings {
        let tf = u8::try_from(tf).unwrap_or(u8::MAX);
        terms.entry(key).or_default().push(Posting::new(docid, tf));
    }
}
