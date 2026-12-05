//! Snippets and highlights for full-text search.
//!
//! The caller analyzes a text the way its index does and lists where the query matched it as
//! [`Mark`]s: the bytes of the text a matched unit came from, the part of the query it matched
//! (a term or a phrase) and that part's weight (an IDF, say). From those:
//!
//! - [`highlights`] gives every match over the whole text, overlapping and touching marks
//!   merged (the two bigrams of `東京都` make one highlight).
//! - [`snippet`] gives the window of at most [`Length`] characters that holds the most weight,
//!   with its highlights. A part counts in full once per window and a quarter for each repeat,
//!   so a window with every query word beats one with the same word many times. The window
//!   grows evenly around its matches, then its ends move to a sentence or word boundary inside
//!   it; an ellipsis (`…`) stands where it cuts the text.
//!
//! Offsets are characters (Unicode scalar values), not bytes, so any client can cut the text
//! with them. Marks that are empty, out of the text or off a character boundary are ignored.
//!
//! ```
//! use concorde_highlight::{Length, Mark, highlights, snippet};
//!
//! let text = "Rust is fast. A search engine in Rust ranks with BM25 and marks matches.";
//! let marks = [Mark::new(0..4, 0, 10), Mark::new(33..37, 0, 10), Mark::new(49..53, 1, 30)];
//! assert_eq!(highlights(text, &marks), [0..4, 33..37, 49..53]);
//! let snippet = snippet(text, &marks, Length::new(40));
//! assert_eq!(snippet.text(), "…engine in Rust ranks with BM25 and…");
//! assert_eq!(snippet.highlights(), [11..15, 27..31]);
//! ```

#![no_std]

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

/// Where a query matched a text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mark {
    span: Range<usize>,
    part: u32,
    weight: u32,
}

impl Mark {
    /// The bytes `span` of the text matched the query part numbered `part`, which weighs
    /// `weight`.
    #[must_use]
    pub const fn new(span: Range<usize>, part: u32, weight: u32) -> Self {
        Self { span, part, weight }
    }
}

/// A snippet's greatest length in characters, its ellipses left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Length(u32);

impl Length {
    /// The length a search result shows by default: two lines of text.
    pub const DEFAULT: Self = Self(160);

    /// At most `chars` characters.
    #[must_use]
    pub const fn new(chars: u32) -> Self {
        Self(chars)
    }

    /// The length in characters.
    #[must_use]
    pub const fn chars(self) -> u32 {
        self.0
    }
}

/// A window of a text with the query's matches in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snippet {
    text: String,
    highlights: Vec<Range<u32>>,
}

impl Snippet {
    /// The window, with `…` where it cuts the text.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The matches in [`Self::text`], in characters, in order and disjoint.
    #[must_use]
    pub fn highlights(&self) -> &[Range<u32>] {
        &self.highlights
    }

    /// The window and its highlights.
    #[must_use]
    pub fn into_parts(self) -> (String, Vec<Range<u32>>) {
        (self.text, self.highlights)
    }
}

/// Every match of `marks` in `text`, in characters, in order, overlapping and touching ones
/// merged.
#[must_use]
pub fn highlights(text: &str, marks: &[Mark]) -> Vec<Range<u32>> {
    let chars = Chars::new(text);
    merged(&chars.marks(marks))
}

/// The window of `text` of at most `length` characters that holds the most weight of `marks`,
/// with its highlights; the start of the text when nothing matched.
#[must_use]
pub fn snippet(text: &str, marks: &[Mark], length: Length) -> Snippet {
    let chars = Chars::new(text);
    let marks = chars.marks(marks);
    let region = best_region(&marks, length.chars());
    let window = chars.window(region, length.chars());
    let cut_before = window.start > 0;
    let cut_after = window.end < chars.len();
    let mut out = String::new();
    if cut_before {
        out.push(ELLIPSIS);
    }
    out.push_str(chars.slice(window.clone()));
    if cut_after {
        out.push(ELLIPSIS);
    }
    let shift = u32::from(cut_before);
    let highlights = merged(&marks)
        .into_iter()
        .filter_map(|span| {
            let start = span.start.max(window.start);
            let end = span.end.min(window.end);
            (start < end).then(|| {
                start.saturating_sub(window.start).saturating_add(shift)
                    ..end.saturating_sub(window.start).saturating_add(shift)
            })
        })
        .collect();
    Snippet {
        text: out,
        highlights,
    }
}

/// What stands where a snippet cuts its text.
const ELLIPSIS: char = '…';

/// A mark in characters.
#[derive(Clone, Debug)]
struct CharMark {
    span: Range<u32>,
    part: u32,
    weight: u32,
}

/// The overlapping and touching spans of `marks` (sorted by start) merged.
fn merged(marks: &[CharMark]) -> Vec<Range<u32>> {
    let mut out: Vec<Range<u32>> = Vec::new();
    for mark in marks {
        match out.last_mut() {
            Some(last) if mark.span.start <= last.end => last.end = last.end.max(mark.span.end),
            _ => out.push(mark.span.clone()),
        }
    }
    out
}

/// The characters of the marks in the window, anchored at a mark, that weighs the most: a part
/// counts in full once and a quarter for each repeat. The earliest wins a tie. Empty at 0 when
/// there are no marks.
fn best_region(marks: &[CharMark], length: u32) -> Range<u32> {
    let mut best: Option<(u64, Range<u32>)> = None;
    for at in 0..marks.len() {
        let (weight, region) = anchored_region(marks.get(at..).unwrap_or_default(), length);
        if best.as_ref().is_none_or(|(most, _)| weight > *most) {
            best = Some((weight, region));
        }
    }
    best.map_or(0..0, |(_, region)| region)
}

/// The weight and characters of the marks within `length` of the first of `marks`, the anchor.
fn anchored_region(marks: &[CharMark], length: u32) -> (u64, Range<u32>) {
    let Some(anchor) = marks.first() else {
        return (0, 0..0);
    };
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut weight: u64 = 0;
    let mut end = anchor.span.end;
    for mark in marks {
        if mark.span.start.saturating_sub(anchor.span.start) >= length {
            break;
        }
        if mark.span.end.saturating_sub(anchor.span.start) > length {
            // Marks are sorted by start, not end: a later, shorter one may still fit.
            continue;
        }
        let counted = if seen.insert(mark.part) {
            mark.weight
        } else {
            mark.weight >> 2
        };
        weight = weight.saturating_add(u64::from(counted));
        end = end.max(mark.span.end);
    }
    (weight, anchor.span.start..end)
}

/// A text and where each of its characters starts.
struct Chars<'t> {
    text: &'t str,
    starts: Vec<usize>,
}

impl<'t> Chars<'t> {
    fn new(text: &'t str) -> Self {
        Self {
            text,
            starts: text.char_indices().map(|(at, _)| at).collect(),
        }
    }

    /// The number of characters.
    fn len(&self) -> u32 {
        u32::try_from(self.starts.len()).unwrap_or(u32::MAX)
    }

    /// The character at byte `at`, which must start one (or be the end).
    fn index(&self, at: usize) -> Option<u32> {
        if at == self.text.len() {
            return Some(self.len());
        }
        let index = self.starts.binary_search(&at).ok()?;
        u32::try_from(index).ok()
    }

    /// The byte where character `index` starts (the end past the last).
    fn byte(&self, index: u32) -> usize {
        usize::try_from(index)
            .ok()
            .and_then(|index| self.starts.get(index))
            .copied()
            .unwrap_or(self.text.len())
    }

    /// The characters `range`.
    fn slice(&self, range: Range<u32>) -> &'t str {
        self.text
            .get(self.byte(range.start)..self.byte(range.end))
            .unwrap_or_default()
    }

    /// The character `index`.
    fn at(&self, index: u32) -> Option<char> {
        self.slice(index..index.saturating_add(1)).chars().next()
    }

    /// The valid marks in characters, sorted by start then end.
    fn marks(&self, marks: &[Mark]) -> Vec<CharMark> {
        let mut out: Vec<CharMark> = marks
            .iter()
            .filter_map(|mark| {
                let start = self.index(mark.span.start)?;
                let end = self.index(mark.span.end)?;
                (start < end).then_some(CharMark {
                    span: start..end,
                    part: mark.part,
                    weight: mark.weight,
                })
            })
            .collect();
        out.sort_by_key(|mark| (mark.span.start, mark.span.end));
        out
    }

    /// The window of at most `length` characters around `region`: the context split evenly on
    /// both sides (what one side cannot use goes to the other), then the start moved inward to
    /// a sentence or word boundary between it and the region, the end moved out by as much, and
    /// the end moved inward to such a boundary.
    fn window(&self, region: Range<u32>, length: u32) -> Range<u32> {
        let total = self.len();
        let region_len = region.end.saturating_sub(region.start);
        if region_len >= length {
            return region.start..region.start.saturating_add(length).min(total);
        }
        let spare = length.saturating_sub(region_len);
        let start = region.start.saturating_sub(spare >> 1);
        let end = start.saturating_add(length).min(total);
        let start = end.saturating_sub(length).min(start);
        let start = if start == 0 {
            0
        } else {
            self.boundary_after(start..region.start).unwrap_or(start)
        };
        // What the start gave up goes to the end.
        let end = start.saturating_add(length).min(total).max(end);
        let end = if end == total {
            total
        } else {
            self.boundary_before(region.end..end).unwrap_or(end)
        };
        start..end
    }

    /// The first place in `range` a snippet can start cleanly: after a sentence end and its
    /// spaces, else after a space.
    fn boundary_after(&self, range: Range<u32>) -> Option<u32> {
        let after = |is: fn(char) -> bool| {
            range.clone().find(|&at| {
                at.checked_sub(1)
                    .and_then(|before| self.at(before))
                    .is_some_and(is)
                    && !self.at(at).is_some_and(char::is_whitespace)
            })
        };
        after(ends_sentence).or_else(|| after(char::is_whitespace))
    }

    /// The last place in `range` a snippet can end cleanly: after a sentence end, else before a
    /// space.
    fn boundary_before(&self, range: Range<u32>) -> Option<u32> {
        let before = |is: fn(char) -> bool, past: u32| {
            (range.start..range.end)
                .rev()
                .find(|&at| self.at(at).is_some_and(is))
                .map(|at| at.saturating_add(past))
        };
        before(ends_sentence, 1).or_else(|| before(char::is_whitespace, 0))
    }
}

/// Whether `c` ends a sentence, in the scripts that mark one.
const fn ends_sentence(c: char) -> bool {
    matches!(
        c,
        '.' | '!' | '?' | '\n' | '。' | '．' | '！' | '？' | '؟' | '।' | '॥' | '።'
    )
}
