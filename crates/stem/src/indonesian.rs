//! Snowball's Indonesian stemmer (`algorithms/indonesian.sbl`), the "Porter stemmer for Bahasa
//! Indonesia" of Tala (2003).
//!
//! A word loses, in order and while it keeps more than two vowels (its *measure*):
//!
//! 1. a particle (`-kah`, `-lah`, `-pun`);
//! 2. a possessive pronoun (`-ku`, `-mu`, `-nya`);
//! 3. either a first-order prefix (`di-`, `ke-`, `ter-`, `meng-` and `peng-` with their
//!    variants), then a derivational suffix (`-kan`, `-an`, `-i`), and only if one went, a
//!    second-order prefix (`per-`, `ber-` and theirs); or, without a first-order prefix, the
//!    second-order prefix and then the suffix. Which suffix may go depends on the prefix that
//!    went. (So `memperbesar` stems to `perbesar`, `memperbesarkan` to `besar`: Snowball's
//!    reading of the paper.)
//!
//! Snowball runs the routines over a cursor: after a first-order prefix the cursor stays where
//! the routine left it, and the suffix and the second-order prefix may not reach behind it.
//! [`FirstOrder`] keeps that cursor so the stems are Snowball's to the letter.

use alloc::borrow::Cow;
use alloc::string::String;

/// The stem of `word` (lowercase), as Snowball's Indonesian stemmer gives it; `word` itself when
/// nothing comes off.
#[must_use]
pub fn stem(word: &str) -> Cow<'_, str> {
    let mut stemming = Stemming::new(word);
    let _ = stemming.run();
    if stemming.text == word {
        Cow::Borrowed(word)
    } else {
        Cow::Owned(stemming.text)
    }
}

/// The prefix taken off so far: it decides which derivational suffix may go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Prefix {
    /// None yet. (`pel-` of `pelajar` leaves the prefix as it was.)
    Other,
    /// `di-`, `ter-` or `meng-` (and `me-`, `men-`, `meny-`, `mem-`).
    Di,
    /// `per-` (and `pe-`).
    Per,
    /// `ke-` or `peng-` (and `pen-`, `peny-`, `pem-`).
    Ke,
    /// `ber-` (and `be-`, `bel-`).
    Ber,
}

/// A word part way through stemming.
#[derive(Debug)]
struct Stemming {
    text: String,
    /// Vowels left in `text`; every affix removed holds exactly one.
    measure: usize,
    prefix: Prefix,
}

/// Where a first-order prefix left Snowball's cursor: the byte offset in the word that remains.
#[derive(Clone, Copy, Debug)]
struct FirstOrder(usize);

/// A step that found nothing more to do.
#[derive(Debug)]
struct Done;

impl Stemming {
    fn new(word: &str) -> Self {
        Self {
            text: String::from(word),
            measure: word.chars().filter(|c| is_vowel(*c)).count(),
            prefix: Prefix::Other,
        }
    }

    fn run(&mut self) -> Result<(), Done> {
        self.long_enough()?;
        let _ = self.remove_ending(&["kah", "lah", "pun"]);
        self.long_enough()?;
        let _ = self.remove_ending(&["nya", "ku", "mu"]);
        self.long_enough()?;
        if let Some(FirstOrder(cursor)) = self.remove_first_order_prefix() {
            self.long_enough()?;
            self.remove_suffix(cursor)?;
            self.long_enough()?;
            self.remove_second_order_prefix(cursor)
        } else {
            let _ = self.remove_second_order_prefix(0);
            self.long_enough()?;
            self.remove_suffix(0)
        }
    }

    /// Whether more than two vowels are left: no rule takes the word below that.
    const fn long_enough(&self) -> Result<(), Done> {
        if self.measure > 2 { Ok(()) } else { Err(Done) }
    }

    /// One affix with one vowel came off.
    const fn took_one(&mut self) {
        self.measure = self.measure.saturating_sub(1);
    }

    /// Takes the first of `endings` the word ends with (none ends another).
    fn remove_ending(&mut self, endings: &[&str]) -> Result<(), Done> {
        let rest = endings
            .iter()
            .find_map(|ending| self.text.strip_suffix(ending))
            .ok_or(Done)?
            .len();
        self.text.truncate(rest);
        self.took_one();
        Ok(())
    }

    /// Takes a first-order prefix, the longest that starts the word. `men-`/`pen-` before `y`
    /// and a vowel become `s` (`menyapu` → `sapu`); `mem-`/`pem-` before a vowel become `p`
    /// (`memakai` → `pakai`).
    fn remove_first_order_prefix(&mut self) -> Option<FirstOrder> {
        const PREFIXES: [(&str, Prefix); 10] = [
            ("meng", Prefix::Di),
            ("peng", Prefix::Ke),
            ("men", Prefix::Di),
            ("pen", Prefix::Ke),
            ("mem", Prefix::Di),
            ("pem", Prefix::Ke),
            ("ter", Prefix::Di),
            ("di", Prefix::Di),
            ("me", Prefix::Di),
            ("ke", Prefix::Ke),
        ];
        let (prefix, kind, rest) = PREFIXES.iter().find_map(|(prefix, kind)| {
            self.text
                .strip_prefix(prefix)
                .map(|rest| (*prefix, *kind, rest))
        })?;
        let mut rest_chars = rest.chars();
        let (first, second) = (rest_chars.next(), rest_chars.next());
        let (cut, replacement, cursor) = match (prefix, first) {
            ("men" | "pen", Some('y')) if second.is_some_and(is_vowel) => ("meny".len(), "s", 1),
            ("mem" | "pem", Some(c)) if is_vowel(c) => (prefix.len(), "p", 1),
            _ => (prefix.len(), "", 0),
        };
        self.text.replace_range(..cut, replacement);
        self.prefix = kind;
        self.took_one();
        Some(FirstOrder(cursor))
    }

    /// Takes a second-order prefix at `cursor`: `per-`, `pel-` before `ajar`, else `pe-`;
    /// `ber-`, `bel-` before `ajar`, or `be-` before a consonant and `er`.
    fn remove_second_order_prefix(&mut self, cursor: usize) -> Result<(), Done> {
        let rest = self.text.get(cursor..).ok_or(Done)?;
        let (cut, kind) = if let Some(after) = rest.strip_prefix("pe") {
            pe(after, self.prefix)
        } else {
            rest.strip_prefix("be").and_then(be).ok_or(Done)?
        };
        let end = cursor.checked_add(cut).ok_or(Done)?;
        self.text.replace_range(cursor..end, "");
        self.prefix = kind;
        self.took_one();
        Ok(())
    }

    /// Takes a derivational suffix that lies after `cursor`: `-kan` unless the prefix was
    /// `ke-`/`peng-` or `per-`; else `-an` unless it was `di-`/`meng-`/`ter-`; `-i` unless it
    /// was `ke-`/`peng-` or `ber-`, or the word ends `-si` (`televisi`, `organisasi`).
    fn remove_suffix(&mut self, cursor: usize) -> Result<(), Done> {
        let rest = self.text.get(cursor..).ok_or(Done)?;
        let cut = if let Some(before) = rest.strip_suffix("an") {
            let kan = !matches!(self.prefix, Prefix::Ke | Prefix::Per) && before.ends_with('k');
            if kan {
                3
            } else if self.prefix == Prefix::Di {
                return Err(Done);
            } else {
                2
            }
        } else if let Some(before) = rest.strip_suffix('i') {
            if matches!(self.prefix, Prefix::Ke | Prefix::Ber) || before.ends_with('s') {
                return Err(Done);
            }
            1
        } else {
            return Err(Done);
        };
        let end = self.text.len().checked_sub(cut).ok_or(Done)?;
        self.text.truncate(end);
        self.took_one();
        Ok(())
    }
}

/// What `pe-` takes, given what follows it: `per-`, `pel-` before `ajar` (the prefix staying
/// `current`), else `pe-`.
fn pe(after: &str, current: Prefix) -> (usize, Prefix) {
    if after.starts_with('r') {
        (3, Prefix::Per)
    } else if after.starts_with("lajar") {
        (3, current)
    } else {
        (2, Prefix::Per)
    }
}

/// What `be-` takes, given what follows it: `ber-`, `bel-` before `ajar`, or `be-` before a
/// consonant and `er`; nothing otherwise.
fn be(after: &str) -> Option<(usize, Prefix)> {
    if after.starts_with('r') || after.starts_with("lajar") {
        Some((3, Prefix::Ber))
    } else if consonant_then_er(after) {
        Some((2, Prefix::Ber))
    } else {
        None
    }
}

/// Whether `text` starts with a consonant (any character but a vowel) and then `er`.
fn consonant_then_er(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| !is_vowel(c)) && chars.as_str().starts_with("er")
}

/// Snowball's Indonesian vowels.
const fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}
