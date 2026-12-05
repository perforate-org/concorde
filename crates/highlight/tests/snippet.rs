//! Snippets and highlights: the window choice, its boundaries, CJK text and arbitrary input.

#![expect(
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::single_range_in_vec_init,
    reason = "test helpers over small known inputs; expected highlights are lists of ranges"
)]

use concorde_highlight::{Length, Mark, highlights, snippet};
use proptest::prelude::*;

/// Marks of `part` at each place `needle` occurs in `text`.
fn marks_of(text: &str, needle: &str, part: u32, weight: u32) -> Vec<Mark> {
    text.match_indices(needle)
        .map(|(at, found)| Mark::new(at..at + found.len(), part, weight))
        .collect()
}

#[test]
fn touching_and_overlapping_marks_merge() {
    // The two bigrams of 東京都 overlap in 京.
    let text = "私は東京都に住む";
    let marks = [Mark::new(6..12, 0, 1), Mark::new(9..15, 1, 1)];
    assert_eq!(highlights(text, &marks), [2..5]);
    assert_eq!(snippet(text, &marks, Length::DEFAULT).text(), text);
    assert_eq!(snippet(text, &marks, Length::DEFAULT).highlights(), [2..5]);
}

#[test]
fn invalid_marks_are_ignored() {
    let text = "東京";
    let marks = [
        Mark::new(1..3, 0, 1),
        Mark::new(3..3, 0, 1),
        Mark::new(0..9, 0, 1),
        Mark::new(3..6, 0, 1),
    ];
    assert_eq!(highlights(text, &marks), [1..2]);
}

#[test]
fn the_window_with_every_part_beats_repeats_of_one() {
    let filler = "lorem ipsum dolor sit amet. ".repeat(10);
    let text = format!("cats cats cats cats cats. {filler}The cats and dogs play. {filler}");
    let mut marks = marks_of(&text, "cats", 0, 10);
    marks.extend(marks_of(&text, "dogs", 1, 10));
    let snippet = snippet(&text, &marks, Length::new(40));
    assert!(
        snippet.text().contains("The cats and dogs"),
        "{}",
        snippet.text()
    );
    assert!(snippet.text().starts_with('…') && snippet.text().ends_with('…'));
    assert!(snippet.text().chars().count() <= 42);
    let shown: Vec<String> = snippet
        .highlights()
        .iter()
        .map(|span| {
            snippet
                .text()
                .chars()
                .skip(span.start as usize)
                .take((span.end - span.start) as usize)
                .collect()
        })
        .collect();
    assert_eq!(shown, ["cats", "dogs"]);
}

#[test]
fn a_heavier_part_wins() {
    let filler = "x ".repeat(100);
    let text = format!("common word here {filler} rare word here {filler}");
    let mut marks = marks_of(&text, "common", 0, 1);
    marks.extend(marks_of(&text, "rare", 1, 50));
    assert!(
        snippet(&text, &marks, Length::new(30))
            .text()
            .contains("rare")
    );
}

#[test]
fn the_window_starts_after_a_sentence_end() {
    let text = "First sentence is here. Second one holds the match and goes on for quite a while.";
    let marks = marks_of(text, "match", 0, 1);
    let snippet = snippet(text, &marks, Length::new(50));
    assert_eq!(
        snippet.text(),
        "…Second one holds the match and goes on for quite…"
    );
}

#[test]
fn nothing_matched_gives_the_start() {
    let text = "alpha beta gamma delta epsilon";
    let snippet = snippet(text, &[], Length::new(12));
    assert_eq!(snippet.text(), "alpha beta…");
    assert_eq!(snippet.highlights(), Vec::<core::ops::Range<u32>>::new());
    assert_eq!(super_short(), "");
}

fn super_short() -> String {
    snippet("", &[], Length::new(10)).text().to_owned()
}

#[test]
fn a_match_longer_than_the_window_is_cut() {
    let text = "a verylongmatchedword b";
    let marks = marks_of(text, "verylongmatchedword", 0, 1);
    let snippet = snippet(text, &marks, Length::new(5));
    assert_eq!(snippet.text(), "…veryl…");
    assert_eq!(snippet.highlights(), [1..6]);
}

#[test]
fn japanese_text_cuts_at_a_sentence_end() {
    let text = "今日は晴れです。明日は東京都で検索エンジンの会議があります。午後は雨でしょう。";
    let marks = marks_of(text, "検索", 0, 1);
    let snippet = snippet(text, &marks, Length::new(24));
    assert_eq!(
        snippet.text(),
        "…明日は東京都で検索エンジンの会議があります。…"
    );
    assert_eq!(snippet.highlights(), [8..10]);
}

proptest! {
    #[test]
    fn snippets_are_total_and_their_highlights_land_on_matches(
        text in "\\PC{0,80}",
        raw in proptest::collection::vec((0usize..400, 0usize..20, 0u32..4, 0u32..100), 0..12),
        length in 0u32..100,
    ) {
        let marks: Vec<Mark> = raw
            .iter()
            .map(|&(start, len, part, weight)| Mark::new(start..start + len, part, weight))
            .collect();
        let all = highlights(&text, &marks);
        let total = text.chars().count() as u32;
        for pair in all.windows(2) {
            prop_assert!(pair[0].end < pair[1].start);
        }
        prop_assert!(all.iter().all(|span| span.start < span.end && span.end <= total));
        let snippet = snippet(&text, &marks, Length::new(length));
        let chars: Vec<char> = snippet.text().chars().collect();
        let body = chars.iter().filter(|&&c| c != '…').count() as u32;
        prop_assert!(body <= length + text.matches('…').count() as u32);
        for span in snippet.highlights() {
            prop_assert!(span.start < span.end && span.end as usize <= chars.len());
            prop_assert!(chars[span.start as usize..span.end as usize].iter().all(|&c| c != '…') || text.contains('…'));
        }
    }
}

#[test]
fn a_mark_past_the_window_end_adds_nothing() {
    // The window ends after the sentence end, right where the `ffff` mark starts.
    let text = "dd eeee.ffff gggg hhhh";
    let marks = [Mark::new(0..2, 0, 100), Mark::new(8..12, 1, 1)];
    let snippet = snippet(text, &marks, Length::new(11));
    assert_eq!(snippet.text(), "dd eeee.…");
    assert_eq!(snippet.highlights(), [0..2]);
}

#[test]
fn a_mark_that_ends_past_the_length_from_an_anchor_does_not_count_for_it() {
    // From `aaa`, the heavy mark starts within 10 characters but ends past them, so the window
    // anchors at the heavy mark instead of carrying it from the start of the text.
    let text = "aaa bbbb ccccccccc dddd eeee";
    let marks = [Mark::new(0..3, 0, 1), Mark::new(9..18, 1, 100)];
    let snippet = snippet(text, &marks, Length::new(10));
    assert_eq!(snippet.text(), "…ccccccccc…");
    assert_eq!(snippet.highlights(), [1..10]);
}

#[test]
fn a_mark_that_ends_at_the_length_from_an_anchor_counts_for_it() {
    let text = "aaxxxxxxbbzzzzzz";
    let marks = [Mark::new(0..2, 0, 1), Mark::new(8..10, 1, 5)];
    let snippet = snippet(text, &marks, Length::new(10));
    assert_eq!(snippet.text(), "aaxxxxxxbb…");
    assert_eq!(snippet.highlights(), [0..2, 8..10]);
}

#[test]
fn the_earliest_window_wins_a_tie() {
    let text = "aaxxxxxxxxxxxxxxxxxxbbxxxxxxxxxxxxxx";
    let marks = [Mark::new(0..2, 0, 5), Mark::new(20..22, 1, 5)];
    let snippet = snippet(text, &marks, Length::new(6));
    assert_eq!(snippet.text(), "aaxxxx…");
    assert_eq!(snippet.highlights(), [0..2]);
}
