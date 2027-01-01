//! Which documents of a segment are live, and the statistics of those alone.

use crate::field::{FieldId, FieldSpec};
use crate::postings::{DeletedDocs, Deletions};
use crate::read::Segment;
use crate::source::Source;
use alloc::vec::Vec;
use concorde_rank::{CollectionStats, Norms};
use core::ops::RangeInclusive;

/// The live documents of a segment: which were deleted, and how many are left and how long.
///
/// A [view of them](crate::View::of_live) counts no deleted document, and need not read the length
/// of each live one to know their total: it is kept as they go. Lengths are as the norms have
/// them, which round long ones, so that a document counts the same in every segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveDocs {
    deleted: DeletedDocs,
    /// How many are live.
    docs: u64,
    /// How long each field of theirs is, in all.
    lengths: Vec<(FieldId, u64)>,
}

impl LiveDocs {
    /// All documents of `segment`. It reads the length of each.
    #[must_use]
    pub fn all_of<S: Source>(segment: &Segment<S>) -> Self {
        let docs = segment.doc_count();
        let total = |spec: &FieldSpec| {
            let norms = Norms::new(segment.norms(spec.id()));
            (spec.id(), norms.collection(0..docs).total_len())
        };
        Self {
            deleted: DeletedDocs::new(),
            docs: u64::from(docs),
            lengths: segment.schema().fields().iter().map(total).collect(),
        }
    }

    /// Deletes the document `docid` of `segment`, which these are of. One deleted before, or that
    /// the segment does not have, changes nothing.
    pub fn delete<S: Source>(&mut self, segment: &Segment<S>, docid: u32) {
        if docid >= segment.doc_count() || self.deleted.is_deleted(docid) {
            return;
        }
        self.deleted.insert(docid);
        self.docs = self.docs.saturating_sub(1);
        for (field, length) in &mut self.lengths {
            let one = Norms::new(segment.norms(*field)).collection([docid]);
            *length = length.saturating_sub(one.total_len());
        }
    }

    /// The deleted ones.
    #[must_use]
    pub const fn deleted(&self) -> &DeletedDocs {
        &self.deleted
    }

    /// Whether none was deleted.
    pub(super) const fn are_all(&self) -> bool {
        self.deleted.is_empty()
    }

    /// The statistics of `field` in the live ones.
    pub(super) fn collection(&self, field: FieldId) -> CollectionStats {
        let of_field = self.lengths.iter().find(|(own, _)| *own == field);
        CollectionStats::new(self.docs, of_field.map_or(0, |(_, length)| *length))
    }
}

/// Its deleted ones are deleted.
impl Deletions for LiveDocs {
    fn live_run(&self, docid: u32) -> Option<RangeInclusive<u32>> {
        self.deleted.live_run(docid)
    }

    fn live_word(&self, first: u32) -> u64 {
        self.deleted.live_word(first)
    }

    fn is_deleted(&self, docid: u32) -> bool {
        self.deleted.is_deleted(docid)
    }
}
