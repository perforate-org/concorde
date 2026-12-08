//! Stemmers for full-text search that Snowball does not have, or its Rust ports lack.
//!
//! [`indonesian()`] is Snowball's Indonesian stemmer, the "Porter stemmer for Bahasa Indonesia"
//! of Tala (2003) as Snowball amends it: it gives the stem Snowball gives for every word of
//! Snowball's Indonesian test vocabulary. Like Snowball, it expects a lowercase word.
//!
//! ```
//! use concorde_stem::indonesian;
//!
//! assert_eq!(indonesian("pembangunan"), "bangun");
//! assert_eq!(indonesian("menyapu"), "sapu");
//! assert_eq!(indonesian("bukunya"), "buku");
//! ```
//!
//! [`hebrew()`] is a light stemmer of this crate's own: it takes the proclitic letters (and,
//! the, in, to, from, that, as) from a word's front and a plural ending from its back. Snowball
//! has no Hebrew stemmer.
//!
//! ```
//! use concorde_stem::hebrew;
//!
//! assert_eq!(hebrew("והספרים"), "ספר");
//! ```

#![no_std]

extern crate alloc;

mod hebrew;
mod indonesian;

pub use hebrew::stem as hebrew;
pub use indonesian::stem as indonesian;
