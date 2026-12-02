//! Merging segments: their live documents become one new segment, deleted ones are dropped.

use crate::error::MergeError;
use crate::field::{FieldId, Schema};
use crate::layout::Draft;
use crate::read::Segment;
use crate::search::View;
use crate::source::Source;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::cmp::Reverse;

/// The image of one segment holding the live documents of `inputs`, oldest input first.
///
/// When live documents of two inputs have the same key, the newer input's is kept: an update
/// whose older version was not marked deleted is still applied once. The output is exactly the
/// image [`SegmentWriter`](crate::SegmentWriter) writes for the documents it keeps.
///
/// # Errors
///
/// [`MergeError::NoInputs`] for no inputs, [`MergeError::SchemaMismatch`] when the inputs'
/// schemas differ, [`MergeError::Corrupt`] when an input is damaged, and [`MergeError::Build`]
/// when the output cannot be written.
pub fn merge<S: Source>(inputs: &[View<'_, S>]) -> Result<Vec<u8>, MergeError> {
    let schema = inputs
        .first()
        .ok_or(MergeError::NoInputs)?
        .segment()
        .schema();
    if inputs.iter().any(|view| view.segment().schema() != schema) {
        return Err(MergeError::SchemaMismatch);
    }
    // Live documents, by key and then newest input first, each key once.
    let mut live: Vec<(Vec<u8>, usize, u32)> = Vec::new();
    for (input, view) in inputs.iter().enumerate() {
        for (docid, key) in (0u32..).zip(view.segment().keys()?) {
            if !view.is_deleted(docid) {
                live.push((key, input, docid));
            }
        }
    }
    live.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| Reverse(a.1).cmp(&Reverse(b.1))));
    live.dedup_by(|later, kept| later.0 == kept.0);

    let lengths = inputs
        .iter()
        .map(|view| all_lengths(view.segment(), &schema))
        .collect::<Result<Vec<_>, _>>()?;
    let mut remap: Vec<Vec<Option<u32>>> = inputs
        .iter()
        .map(|view| alloc::vec![None; usize::try_from(view.segment().doc_count()).unwrap_or(0)])
        .collect();
    let mut draft = Draft::new(schema);
    for (key, input, docid) in live {
        let at = usize::try_from(docid).unwrap_or(usize::MAX);
        let input_lengths = lengths.get(input);
        let new = draft.add_document(key, |field| {
            input_lengths
                .and_then(|fields| fields.get(&field))
                .and_then(|column| column.get(at))
                .copied()
                .unwrap_or(0)
        })?;
        if let Some(slot) = remap.get_mut(input).and_then(|docs| docs.get_mut(at)) {
            *slot = Some(new);
        }
    }
    for (view, remap) in inputs.iter().zip(&remap) {
        carry_postings(&mut draft, view.segment(), remap)?;
    }
    Ok(draft.encode()?)
}

/// Adds the postings of `segment`'s documents that `remap` keeps, under their new docids.
fn carry_postings<S: Source>(
    draft: &mut Draft,
    segment: &Segment<S>,
    remap: &[Option<u32>],
) -> Result<(), MergeError> {
    for (key, postings) in segment.terms()? {
        let kept = postings.postings()?.into_iter().filter_map(|posting| {
            let at = usize::try_from(posting.docid()).ok()?;
            remap
                .get(at)
                .copied()
                .flatten()
                .map(|new| (new, posting.tf()))
        });
        for (new, tf) in kept {
            draft.add_posting(&key, new, tf);
        }
    }
    Ok(())
}

/// Every field's lengths of `segment`, by docid.
fn all_lengths<S: Source>(
    segment: &Segment<S>,
    schema: &Schema,
) -> Result<BTreeMap<FieldId, Vec<u32>>, MergeError> {
    schema
        .fields()
        .iter()
        .map(|spec| Ok((spec.id(), segment.lengths(spec.id())?)))
        .collect()
}
