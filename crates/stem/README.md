# concorde-stem

Stemmers for full-text search that the Rust ports of Snowball (`rust-stemmers`) lack. Gleaph
and Oleaph use them for an index `LANGUAGE`, beside `rust-stemmers` for the others.

- `indonesian`: Snowball's Indonesian stemmer (Tala's "Porter stemmer for Bahasa Indonesia" as
  Snowball amends it), written out by hand. It gives Snowball's stem for every one of the 64,586
  words of Snowball's Indonesian test vocabulary; `tests/indonesian.tsv` keeps a fifth of them.

```rust
assert_eq!(concorde_stem::indonesian("pembangunan"), "bangun");
```

The crate is `no_std` + `alloc` and never panics.
