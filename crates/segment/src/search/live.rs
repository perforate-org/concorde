//! Which documents of a segment are live, and the statistics of those alone.

use crate::field::{FieldId, FieldSpec};
use crate::postings::{DeletedDocs, Deletions as _};
use crate::read::Segment;
use crate::source::Source;
use alloc::vec::Vec;
use concorde_rank::{CollectionStats, Norms};

/// The live documents of a segment: which were deleted, and how many are left and how long.
///
/// A [view of them](super::View::of_live) counts no deleted document, and need not read the length
/// of each live one to know their total: it is kept as they go. Lengths are as the norms have
/// them, which round long ones, so that a document counts the same in every segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveDocs {
    deleted: DeletedDocs,
    /// How many are live, of no length.
    docs: CollectionStats,
    fields: Vec<(FieldId, CollectionStats)>,
}

impl LiveDocs {
    /// All documents of `segment`. It reads the length of each.
    #[must_use]
    pub fn all_of<S: Source>(segment: &Segment<S>) -> Self {
        let docs = segment.doc_count();
        let total = |spec: &FieldSpec| {
            let norms = Norms::new(segment.norms(spec.id()));
            (spec.id(), norms.collection(0..docs))
        };
        Self {
            deleted: DeletedDocs::new(),
            docs: CollectionStats::new(u64::from(docs), 0),
            fields: segment.schema().fields().iter().map(total).collect(),
        }
    }

    /// Deletes the document `docid` of `segment`, which these are of. One deleted before, or that
    /// the segment does not have, changes nothing.
    pub fn delete<S: Source>(&mut self, segment: &Segment<S>, docid: u32) {
        if docid >= segment.doc_count() || self.deleted.is_deleted(docid) {
            return;
        }
        self.deleted.insert(docid);
        self.docs.remove_doc(0);
        for (field, stats) in &mut self.fields {
            let one = Norms::new(segment.norms(*field)).collection([docid]);
            stats.remove_doc(u32::try_from(one.total_len()).unwrap_or(u32::MAX));
        }
    }

    /// The deleted ones.
    #[must_use]
    pub const fn deleted(&self) -> &DeletedDocs {
        &self.deleted
    }

    /// The statistics of `field` in the live ones.
    pub(super) fn collection(&self, field: FieldId) -> CollectionStats {
        let of_field = self.fields.iter().find(|(own, _)| *own == field);
        of_field.map_or(self.docs, |(_, stats)| *stats)
    }
}
