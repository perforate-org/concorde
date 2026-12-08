//! Stemmers for full-text search that the Rust ports of Snowball (`rust-stemmers`) lack.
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

#![no_std]

extern crate alloc;

mod indonesian;

pub use indonesian::stem as indonesian;
