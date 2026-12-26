# concorde-segment

Immutable segments of an inverted index. A segment is one contiguous byte image, written once and
never changed: the term dictionary, each term's `concorde-index` posting list and `concorde-rank`
impact table, the documents' keys, and each field's exact lengths and one-byte norms.

An index built on it is a list of segments, a set of deleted docids per segment, and the documents
not yet written to one. The crate does not decide where those live: the images can be files or a
run of stable-memory pages, and the list, the deletions and the unwritten documents a key-value
store or a few cells. Gleaph's text canister and Oleaph DB use the same images.

- `SegmentWriter` writes analyzed `Document`s (a key and units per field) as an image. Docids
  follow key order, so a key's docid is a binary search and a merge renumbers monotonically.
- `Segment` opens an image and reads field statistics, a term's postings, a docid's key and a
  key's docid. `Segment::verify` checks the footer's checksum. It reads the image through a
  `Source` (a byte slice, or any storage that can copy out a range) and keeps only the term
  and key indexes, the last key and the norms in memory, so a query reads a dictionary block per
  term, the terms' lists and the hits' key blocks, not the whole image. Dictionary and key
  blocks restart their front coding every 16 entries behind a small table, so a lookup decodes
  at most 16 entries of a block. `keys_of` and `docids_of` look up many documents at once, reading
  each key block once.
- `search` ranks the live documents of several segments with BM25. Statistics (document count,
  total length, document frequency) are summed over the segments, deleted documents included, so
  they need no counter updated on every write and every replica that lists the same segments
  scores the same. Each segment is ranked, largest first, with the `k`-th score so far as the
  floor (`concorde_index::topk_disjunctive_at_least`), and ties break by key; keys are read only
  for the hits returned, a segment at a time. A segment's `Deletions` answer runs of live
  docids, so a reader checks most postings with one comparison and jumps over runs of deleted
  ones (everything but a few candidates) with the list's skip index.
- `search_fields` ranks by several fields at once, each with its share of the score, for terms the
  caller chose and weighed; `terms_matching` lists the dictionary's terms that a prefix or a
  misspelt word may stand for, to choose from. `best_in_runs` finds the best document in each run
  of docids: the piece of a text that answers a query, where a text is cut into documents.
- `merge` writes the live documents of several segments as one. The result is byte for byte the
  image `SegmentWriter` writes for those documents; when two inputs hold a live document with the
  same key, the newer input's wins.
- `Merge` does the same a step at a time, for hosts that bound the work of one call (an Internet
  Computer message) or must survive a restart in the middle. It writes to a `Spool` (the image
  and a few scratch streams, each growing at its end), stops whenever the caller's `go_on` says
  so, and between steps is a small `state()` (cursors per input, stream lengths, statistics, the
  open key and dictionary blocks) that `Merge::from_state` takes up again. Nothing it decides
  depends on where it was stopped, so the image is the same however the work was split, and a
  step replayed after a crash overwrites its own bytes. A step handles a term's postings whole.
  The inputs and their deletions must not change during a merge: deletions made meanwhile are the
  caller's to apply to the output, by key.

Fields carry options: frequencies can be omitted (docid-only lists), and norms can be omitted
(BM25 with `b = 0`). An option bit this version does not know (positions, reserved for phrase
queries) makes an image unreadable rather than misread.

The byte layout is documented in `src/layout.rs` (`cargo doc --document-private-items`). Sections
come in the order a writer produces them, with the header after them, so a merge streams the keys
and the postings straight to their place; the checksum chains `xxh3-64` over 64 KiB chunks.

Library code never panics: a damaged image is a `CorruptSegment` at the read that meets it. The
crate is `no_std` + `alloc`.
