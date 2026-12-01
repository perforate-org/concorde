//! The sparse impact table against a dense model: whatever order postings arrive in and blocks
//! are asked for, every block reads as the covering of its postings.

#![expect(
    clippy::arithmetic_side_effects,
    reason = "entry counts of at most 64 blocks"
)]

extern crate alloc;

use alloc::collections::BTreeMap;
use concorde_index::docid_block;
use concorde_rank::{FieldNorm, Impact, Impacts, ImpactsBuf};
use proptest::prelude::*;

/// Postings `(docid, tf, document length)` in arrival order, and blocks to look up in order.
fn case() -> impl Strategy<Value = (Vec<(u32, u8, u32)>, Vec<usize>)> {
    let docid = prop_oneof![0u32..2048, 0u32..200_000, any::<u32>()];
    (
        prop::collection::vec((docid, any::<u8>(), 0u32..5000), 0..64),
        prop::collection::vec(prop_oneof![0usize..20, 0usize..2000, any::<usize>()], 0..64),
    )
}

/// Each block's impact, as a dense table would hold it.
fn model(postings: &[(u32, u8, u32)]) -> BTreeMap<usize, Impact> {
    let mut blocks = BTreeMap::new();
    for &(docid, tf, len) in postings {
        let impact: &mut Impact = blocks.entry(docid_block(docid)).or_insert(Impact::EMPTY);
        *impact = impact.covering(tf, FieldNorm::from_len(len));
    }
    blocks
}

proptest! {
    #[test]
    fn reads_as_the_dense_model((postings, lookups) in case()) {
        let mut buf = ImpactsBuf::new();
        for &(docid, tf, len) in &postings {
            buf.record(docid, tf, FieldNorm::from_len(len));
        }
        let blocks = model(&postings);
        let last = blocks.keys().next_back().copied();
        let expected = |block: usize| match last {
            Some(last) if block <= last => Some(blocks.get(&block).copied().unwrap_or(Impact::EMPTY)),
            _ => None,
        };
        // A cursor answers ascending and arbitrary lookups alike.
        let mut ascending = lookups.clone();
        ascending.sort_unstable();
        for order in [&lookups, &ascending] {
            let mut impacts = buf.impacts();
            for &block in order {
                prop_assert_eq!(impacts.get(block), expected(block));
            }
        }
        // Every block with postings, and nothing else, costs an entry.
        let mut reopened = Impacts::new(buf.as_bytes()).unwrap();
        for (&block, &impact) in &blocks {
            prop_assert_eq!(reopened.get(block), Some(impact));
        }
        prop_assert!(buf.as_bytes().len() <= blocks.len() * 7);
        prop_assert!(buf.as_bytes().len() >= blocks.len() * 3);
        // A store reopens the table and keeps extending it.
        prop_assert_eq!(ImpactsBuf::from_bytes(buf.as_bytes().to_vec()).unwrap(), buf);
    }

    #[test]
    fn arrival_order_does_not_matter(postings in case().prop_map(|(p, _)| p)) {
        let build = |postings: &[(u32, u8, u32)]| {
            let mut buf = ImpactsBuf::new();
            for &(docid, tf, len) in postings {
                buf.record(docid, tf, FieldNorm::from_len(len));
            }
            buf
        };
        let mut sorted = postings.clone();
        sorted.sort_unstable_by_key(|&(docid, _, _)| docid);
        prop_assert_eq!(build(&postings), build(&sorted));
    }

    #[test]
    fn any_bytes_open_or_fail_without_panicking(
        bytes in prop::collection::vec(any::<u8>(), 0..32),
        block in 0usize..4096,
    ) {
        if let Ok(mut impacts) = Impacts::new(&bytes) {
            let _ = impacts.get(block);
            let _ = impacts.get(0);
            prop_assert!(ImpactsBuf::from_bytes(bytes).is_ok());
        } else {
            prop_assert!(ImpactsBuf::from_bytes(bytes).is_err());
        }
    }
}
