# concorde-stem

Stemmers for full-text search that the Rust ports of Snowball (`rust-stemmers`) lack. Gleaph
and Oleaph use them for an index `LANGUAGE`, beside `rust-stemmers` for the others.

- `indonesian`: Snowball's Indonesian stemmer (Tala's "Porter stemmer for Bahasa Indonesia" as
  Snowball amends it), written out by hand. It gives Snowball's stem for every one of the 64,586
  words of Snowball's Indonesian test vocabulary; `tests/indonesian.tsv` keeps a fifth of them.

- `hebrew`: a light stemmer of its own (Snowball has none). It takes up to three proclitic
  letters (ו ה ב ל מ ש כ) from a word's front and a plural ending (ים, ות) from its back while
  three letters remain, and makes final letter forms regular. On six Hebrew retrieval sets the
  stem beside the surface word gained 0.02 to 0.09 nDCG@10 over words alone.

```rust
assert_eq!(concorde_stem::indonesian("pembangunan"), "bangun");
assert_eq!(concorde_stem::hebrew("והספרים"), "ספר");
```

The crate is `no_std` + `alloc` and never panics.
