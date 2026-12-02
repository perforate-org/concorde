//! Collection statistics: what a field's ranking needs to know about every document at once.
//!
//! BM25 weighs a term by how few documents contain it (its document frequency against the
//! document count) and normalizes each document's length by the average. The document count and
//! the total length are kept here, per field, and updated as documents come and go; document
//! frequencies are per term and come with the term's postings.

/// A field's document count and total length, in tokens.
///
/// Counters saturate instead of wrapping: statistics that drift only bend scores, while a
/// wrapped count would turn them upside down.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CollectionStats {
    docs: u64,
    total_len: u64,
}

impl CollectionStats {
    /// Statistics over `docs` documents of `total_len` tokens in all.
    #[must_use]
    pub const fn new(docs: u64, total_len: u64) -> Self {
        Self { docs, total_len }
    }

    /// Documents in the collection.
    #[must_use]
    pub const fn docs(self) -> u64 {
        self.docs
    }

    /// Tokens in every document together.
    #[must_use]
    pub const fn total_len(self) -> u64 {
        self.total_len
    }

    /// Counts a new document of `len` tokens.
    pub fn add_doc(&mut self, len: u32) {
        self.docs = self.docs.saturating_add(1);
        self.total_len = self.total_len.saturating_add(u64::from(len));
    }

    /// Uncounts a removed document of `len` tokens: the length [`Self::add_doc`] was given.
    pub fn remove_doc(&mut self, len: u32) {
        self.docs = self.docs.saturating_sub(1);
        self.total_len = self.total_len.saturating_sub(u64::from(len));
    }

    /// The statistics of two disjoint collections (segments, shards) taken together.
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        Self {
            docs: self.docs.saturating_add(other.docs),
            total_len: self.total_len.saturating_add(other.total_len),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn documents_come_and_go() {
        let mut stats = CollectionStats::default();
        stats.add_doc(10);
        stats.add_doc(4);
        stats.remove_doc(10);
        assert_eq!((stats.docs(), stats.total_len()), (1, 4));
        stats.remove_doc(9);
        stats.remove_doc(9);
        assert_eq!(stats, CollectionStats::new(0, 0));
        let full = CollectionStats::new(u64::MAX, u64::MAX);
        assert_eq!(full.merge(CollectionStats::new(1, 1)), full);
        assert_eq!(
            CollectionStats::new(2, 30).merge(CollectionStats::new(1, 5)),
            CollectionStats::new(3, 35)
        );
    }
}
