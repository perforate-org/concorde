//! Writing segments: from documents ([`SegmentWriter`]) and from segments ([`merge`]), through
//! the staged image builder they share ([`build`]), into the caller's [`Spool`] or one in memory.

pub(crate) mod build;
pub(crate) mod merge;

use crate::error::BuildError;
use crate::error::SpoolError;
use crate::field::{FieldId, Schema};
use crate::layout::term_key;
use crate::source::{Spool, Stream};
use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use build::{DocStage, Pace};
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

/// Streams in memory: the writer's spool, and the one-call [`merge()`](crate::merge())'s.
#[derive(Clone, Debug, Default)]
pub(crate) struct MemorySpool {
    streams: BTreeMap<Stream, Vec<u8>>,
}

impl MemorySpool {
    /// The image stream's bytes.
    pub(crate) fn into_image(mut self) -> Vec<u8> {
        self.streams.remove(&Stream::IMAGE).unwrap_or_default()
    }
}

impl Spool for MemorySpool {
    fn write(&mut self, stream: Stream, offset: u64, bytes: &[u8]) -> Result<(), SpoolError> {
        let held = self.streams.entry(stream).or_default();
        let at = usize::try_from(offset).map_err(|_| SpoolError)?;
        held.truncate(at);
        if held.len() != at {
            return Err(SpoolError);
        }
        held.extend_from_slice(bytes);
        Ok(())
    }

    fn read(&self, stream: Stream, offset: u64, len: usize) -> Cow<'_, [u8]> {
        let bytes = self.streams.get(&stream).map_or(&[][..], Vec::as_slice);
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        Cow::Borrowed(
            bytes
                .get(start..start.saturating_add(len))
                .unwrap_or_default(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn memory_streams_grow_at_their_end_and_overwrite_a_replay() {
        let mut spool = MemorySpool::default();
        let scratch = Stream::new(3);
        spool.write(Stream::IMAGE, 0, b"abc").unwrap();
        spool.write(scratch, 0, b"xy").unwrap();
        spool.write(Stream::IMAGE, 1, b"BCD").unwrap();
        assert_eq!(spool.read(Stream::IMAGE, 0, 4).as_ref(), b"aBCD");
        assert_eq!(spool.read(scratch, 1, 1).as_ref(), b"y");
        assert_eq!(spool.write(scratch, 5, b"z"), Err(SpoolError::new()));
        assert_eq!(spool.read(scratch, 1, 9).as_ref(), b"");
        assert_eq!(scratch.get(), 3);
        assert_eq!(
            SpoolError::new().to_string(),
            "spool storage refused a write"
        );
        assert_eq!(spool.into_image(), b"aBCD");
    }
}
