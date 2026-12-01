//! The impact table against a model: whatever order postings are recorded in, every block reads
//! as the covering of its postings, and the table holds one entry per block up to the last.

#![expect(
    clippy::arithmetic_side_effects,
    reason = "positions below 2^16 and entry counts of a few hundred blocks"
)]

extern crate alloc;

use alloc::collections::BTreeMap;
use concorde_index::posting_block;
use concorde_rank::{FieldNorm, Impact, Impacts, ImpactsBuf};
use proptest::prelude::*;

/// Postings `(position, tf, document length)` in recording order, and blocks to look up.
fn case() -> impl Strategy<Value = (Vec<(u32, u8, u32)>, Vec<usize>)> {
    let position = prop_oneof![0u32..256, 0u32..40_000];
    (
        prop::collection::vec((position, any::<u8>(), 0u32..5000), 0..64),
        prop::collection::vec(prop_oneof![0usize..4, 0usize..400, any::<usize>()], 0..64),
    )
}

/// Each block's impact, as the postings recorded in it cover it.
fn model(postings: &[(u32, u8, u32)]) -> BTreeMap<usize, Impact> {
    let mut blocks = BTreeMap::new();
    for &(position, tf, len) in postings {
        let impact: &mut Impact = blocks
            .entry(posting_block(position))
            .or_insert(Impact::EMPTY);
        *impact = impact.covering(tf, FieldNorm::from_len(len));
    }
    blocks
}

fn build(postings: &[(u32, u8, u32)]) -> ImpactsBuf {
    let mut buf = ImpactsBuf::new();
    for &(position, tf, len) in postings {
        buf.record(position, tf, FieldNorm::from_len(len));
    }
    buf
}

proptest! {
    #[test]
    fn reads_as_the_model((postings, lookups) in case()) {
        let buf = build(&postings);
        let blocks = model(&postings);
        let last = blocks.keys().next_back().copied();
        let expected = |block: usize| match last {
            Some(last) if block <= last => Some(blocks.get(&block).copied().unwrap_or(Impact::EMPTY)),
            _ => None,
        };
        let reopened = Impacts::new(buf.as_bytes()).unwrap();
        for &block in &lookups {
            prop_assert_eq!(buf.impacts().get(block), expected(block));
            prop_assert_eq!(reopened.get(block), expected(block));
        }
        // Two bytes per block up to the last one recorded.
        prop_assert_eq!(buf.as_bytes().len(), last.map_or(0, |last| (last + 1) * 2));
        // A store reopens the table and keeps extending it.
        prop_assert_eq!(ImpactsBuf::from_bytes(buf.as_bytes().to_vec()).unwrap(), buf);
    }

    #[test]
    fn recording_order_does_not_matter(postings in case().prop_map(|(p, _)| p)) {
        let mut sorted = postings.clone();
        sorted.sort_unstable_by_key(|&(position, _, _)| position);
        prop_assert_eq!(build(&postings), build(&sorted));
    }
}
