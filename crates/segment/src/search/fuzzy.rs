//! Edit distance to one word, a character at a time, for walking a sorted dictionary.
//!
//! The distance counts insertions, deletions, substitutions and swaps of two adjacent characters
//! (the optimal string alignment distance), each as one edit. An [`Automaton`] keeps one row of
//! the dynamic-programming table per character of the text fed so far, so a text sharing a
//! prefix with the previous one (as neighbours in a sorted dictionary do) only computes the rows
//! of the characters after it. Cells are capped one past the most edits allowed: beyond that,
//! only "too far" matters.

use alloc::vec::Vec;

/// The most edits a fuzzy word allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Edits {
    /// One edit.
    One,
    /// Two edits.
    Two,
}

impl Edits {
    /// One edit, then two when these are two: the edits a nearest-first search tries in turn.
    pub(crate) fn up_to(self) -> impl Iterator<Item = Self> {
        [Self::One, Self::Two]
            .into_iter()
            .take(usize::from(self.get()))
    }

    /// The edits as a number.
    #[must_use]
    pub const fn get(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Two => 2,
        }
    }
}

/// How a text stands against the word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reach {
    /// No text starting with this one is within the edits.
    Dead,
    /// The text itself is beyond the edits, but a longer one may not be.
    Beyond,
    /// The text is this many edits from the word.
    Within(u8),
}

/// The distance table of one word against the text fed so far.
#[derive(Clone, Debug)]
pub(crate) struct Automaton {
    word: Vec<char>,
    /// One past the most edits: every cell is capped here.
    cap: u8,
    /// The characters fed, one per row after the first.
    text: Vec<char>,
    /// Rows of `word.len() + 1` cells, one more than `text`: row `i` is the distance of each
    /// prefix of the word to the first `i` characters of the text.
    rows: Vec<u8>,
    /// The row being computed, kept to reuse its allocation.
    next: Vec<u8>,
}

impl Automaton {
    /// The table of `word` allowing `edits`.
    pub(crate) fn new(word: &str, edits: Edits) -> Self {
        let word: Vec<char> = word.chars().collect();
        let cap = edits.get().saturating_add(1);
        let rows = (0..=word.len()).map(|at| capped(at, cap)).collect();
        Self {
            word,
            cap,
            text: Vec::new(),
            rows,
            next: Vec::new(),
        }
    }

    /// Where `text` stands: rows of the characters it shares with the text fed before are kept,
    /// the rest are computed until the text ends or no longer text can come within the edits.
    pub(crate) fn feed(&mut self, text: &str) -> Reach {
        let shared = self
            .text
            .iter()
            .zip(text.chars())
            .take_while(|&(&kept, new)| kept == new)
            .count();
        self.truncate(shared);
        for next in text.chars().skip(shared) {
            self.push(next);
            if self.last_row().iter().all(|&cell| cell >= self.cap) {
                return Reach::Dead;
            }
        }
        if self.last_row().iter().all(|&cell| cell >= self.cap) {
            return Reach::Dead;
        }
        match self.last_row().last() {
            Some(&distance) if distance < self.cap => Reach::Within(distance),
            Some(_) | None => Reach::Beyond,
        }
    }

    /// After a text [`Self::feed`] found dead, the smallest text past every text starting with
    /// the characters it read that may start a text within the edits, or `None` when none does:
    /// where a walk over sorted texts goes next. Characters the word lacks all compare alike,
    /// so of those only the smallest past the dead one is tried.
    pub(crate) fn next_alive(&mut self) -> Option<alloc::string::String> {
        loop {
            let dead = self.text.last().copied()?;
            self.truncate(self.text.len().saturating_sub(1));
            let mut candidates: Vec<char> =
                self.word.iter().copied().filter(|&c| c > dead).collect();
            candidates.extend(self.absent_after(dead));
            candidates.sort_unstable();
            candidates.dedup();
            if candidates
                .into_iter()
                .any(|candidate| self.try_next(candidate))
            {
                return Some(self.text.iter().collect());
            }
        }
    }

    /// Feeds `next` after the text so far and keeps it if some text may start this way.
    fn try_next(&mut self, next: char) -> bool {
        self.push(next);
        let alive = self.last_row().iter().any(|&cell| cell < self.cap);
        if !alive {
            self.truncate(self.text.len().saturating_sub(1));
        }
        alive
    }

    /// The smallest character after `after` that the word lacks.
    fn absent_after(&self, after: char) -> Option<char> {
        let mut next = following(after)?;
        while self.word.contains(&next) {
            next = following(next)?;
        }
        Some(next)
    }

    /// Cells per row.
    const fn width(&self) -> usize {
        self.word.len().saturating_add(1)
    }

    /// Keeps the rows of the first `chars` characters fed.
    fn truncate(&mut self, chars: usize) {
        self.text.truncate(chars);
        self.rows
            .truncate(chars.saturating_add(1).saturating_mul(self.width()));
    }

    /// Row `at`, empty past the last.
    fn row(&self, at: usize) -> &[u8] {
        let width = self.width();
        let start = at.saturating_mul(width);
        self.rows
            .get(start..start.saturating_add(width))
            .unwrap_or_default()
    }

    /// The row of the last character fed.
    fn last_row(&self) -> &[u8] {
        self.row(self.text.len())
    }

    /// Adds the row of `next`, fed after the text so far.
    fn push(&mut self, next: char) {
        let mut row = core::mem::take(&mut self.next);
        row.clear();
        let depth = self.text.len();
        let above = self.row(depth);
        // The row before `above`, and the character it ended with, for a swap.
        let swap = depth
            .checked_sub(1)
            .map(|before| self.row(before))
            .zip(self.text.last().copied());
        row.push(capped(depth.saturating_add(1), self.cap));
        for (at, &letter) in self.word.iter().enumerate() {
            let left = row.last().copied().unwrap_or(self.cap);
            let up = above.get(at.saturating_add(1)).copied().unwrap_or(self.cap);
            let diagonal = above.get(at).copied().unwrap_or(self.cap);
            let substitution = diagonal.saturating_add(u8::from(letter != next));
            let mut best = substitution
                .min(left.saturating_add(1))
                .min(up.saturating_add(1));
            if let Some((before, last)) = swap
                && let Some(previous_letter) = at.checked_sub(1).and_then(|p| self.word.get(p))
                && *previous_letter == next
                && last == letter
                && let Some(&two_back) = at.checked_sub(1).and_then(|p| before.get(p))
            {
                best = best.min(two_back.saturating_add(1));
            }
            row.push(best.min(self.cap));
        }
        self.rows.extend_from_slice(&row);
        self.next = row;
        self.text.push(next);
    }
}

/// The character after `c` in code point order, skipping the surrogates: a `char` is never
/// one, so the only step into them is from U+D7FF.
fn following(c: char) -> Option<char> {
    if c == '\u{D7FF}' {
        return Some('\u{E000}');
    }
    char::from_u32(u32::from(c).checked_add(1)?)
}

/// `value` capped at `cap`.
fn capped(value: usize, cap: u8) -> u8 {
    u8::try_from(value).map_or(cap, |value| value.min(cap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use proptest::prelude::*;

    #[test]
    fn the_following_character_skips_the_surrogates() {
        assert_eq!(following('a'), Some('b'));
        assert_eq!(following('\u{D7FF}'), Some('\u{E000}'));
        assert_eq!(following(char::MAX), None);
    }

    /// The optimal string alignment distance, computed in full.
    fn distance(a: &str, b: &str) -> usize {
        let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
        let width = b.len().saturating_add(1);
        let mut table: Vec<usize> = Vec::new();
        for i in 0..=a.len() {
            for j in 0..=b.len() {
                let value = cell(&table, (&a, &b), width, (i, j));
                table.push(value);
            }
        }
        *table.last().unwrap()
    }

    /// Cell `(i, j)` of the table, from the cells before it.
    fn cell(
        table: &[usize],
        (a, b): (&[char], &[char]),
        width: usize,
        (i, j): (usize, usize),
    ) -> usize {
        let get = |i: usize, j: usize| table[i.saturating_mul(width).saturating_add(j)];
        let (Some(i1), Some(j1)) = (i.checked_sub(1), j.checked_sub(1)) else {
            return i.max(j);
        };
        let cost = usize::from(a[i1] != b[j1]);
        let best = get(i1, j)
            .min(get(i, j1))
            .saturating_add(1)
            .min(get(i1, j1).saturating_add(cost));
        match (i1.checked_sub(1), j1.checked_sub(1)) {
            (Some(i2), Some(j2)) if a[i1] == b[j2] && a[i2] == b[j1] => {
                best.min(get(i2, j2).saturating_add(1))
            }
            _ => best,
        }
    }

    fn expected(word: &str, text: &str, edits: Edits) -> Option<u8> {
        let found = distance(word, text);
        (found <= usize::from(edits.get())).then(|| u8::try_from(found).unwrap())
    }

    #[test]
    fn edits_count_insertions_deletions_substitutions_and_swaps() {
        let mut automaton = Automaton::new("search", Edits::One);
        assert_eq!(automaton.feed("search"), Reach::Within(0));
        assert_eq!(automaton.feed("serach"), Reach::Within(1));
        assert_eq!(automaton.feed("seach"), Reach::Within(1));
        assert_eq!(automaton.feed("searchs"), Reach::Within(1));
        assert_eq!(automaton.feed("seerch"), Reach::Within(1));
        assert_eq!(automaton.feed("sea"), Reach::Beyond);
        assert_eq!(automaton.feed("sx"), Reach::Beyond);
        assert_eq!(automaton.feed("xx"), Reach::Dead);
        assert_eq!(automaton.feed("seaxxh"), Reach::Dead);
        assert_eq!(automaton.feed("xx"), Reach::Dead);
        assert_eq!(automaton.next_alive().as_deref(), Some("y"));
        let mut short = Automaton::new("abc", Edits::One);
        assert_eq!(short.feed("cc"), Reach::Dead);
        assert_eq!(short.next_alive().as_deref(), Some("d"));
        let mut two = Automaton::new("データ", Edits::Two);
        assert_eq!(two.feed("デタ"), Reach::Within(1));
        assert_eq!(two.feed("ダータベ"), Reach::Within(2));
    }

    fn texts() -> impl Strategy<Value = Vec<String>> {
        prop::collection::vec("[abc]{0,6}", 1..12).prop_map(|mut texts| {
            texts.sort();
            texts
        })
    }

    /// Every text over `a..=e` of at most `len` letters, sorted.
    fn all_texts(len: usize) -> Vec<String> {
        let mut texts = alloc::vec![String::new()];
        let mut last = alloc::vec![String::new()];
        for _ in 0..len {
            last = last
                .iter()
                .flat_map(|text| "abcde".chars().map(move |c| alloc::format!("{text}{c}")))
                .collect();
            texts.extend(last.iter().cloned());
        }
        texts.sort();
        texts
    }

    proptest! {
        /// No text between a dead one and where the automaton goes next is within the edits.
        #[test]
        fn seeking_skips_only_texts_beyond_the_edits(word in "[abc]{0,4}", dead in "[a-e]{1,4}", two in any::<bool>()) {
            let edits = if two { Edits::Two } else { Edits::One };
            let mut automaton = Automaton::new(&word, edits);
            prop_assume!(automaton.feed(&dead) == Reach::Dead);
            let next = automaton.next_alive();
            if let Some(next) = &next {
                prop_assert!(next.as_str() > dead.as_str());
            }
            for text in all_texts(5) {
                let skipped = text.as_str() > dead.as_str()
                    && next.as_ref().is_none_or(|next| text.as_str() < next.as_str());
                if skipped {
                    prop_assert_eq!(expected(&word, &text, edits), None, "{} skipped", text);
                }
            }
        }


        /// Fed a sorted run of texts (sharing prefixes), the automaton agrees with the full
        /// table, and a dead prefix has no text within the edits.
        #[test]
        fn feeding_agrees_with_the_full_table(word in "[abc]{0,6}", texts in texts(), two in any::<bool>()) {
            let edits = if two { Edits::Two } else { Edits::One };
            let mut automaton = Automaton::new(&word, edits);
            for text in &texts {
                let reach = automaton.feed(text);
                match expected(&word, text, edits) {
                    Some(found) => prop_assert_eq!(reach, Reach::Within(found)),
                    None => prop_assert!(!matches!(reach, Reach::Within(_))),
                }
                if reach == Reach::Dead {
                    for tail in ["", "a", "b", "c", "ab", "ca", "abc", "cba"] {
                        let longer = alloc::format!("{text}{tail}");
                        prop_assert_eq!(expected(&word, &longer, edits), None);
                    }
                }
            }
        }
    }
}
