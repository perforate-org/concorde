//! Query words that stand for several dictionary terms: a prefix for every term it starts, a
//! fuzzy word for every term within a few edits of it.
//!
//! A word expands in each segment's dictionary; the terms found anywhere are one set, of which
//! the [`Expansions`] most fitting are kept (fewest edits, then the most documents, then byte
//! order). A fuzzy word keeps only its nearest terms: itself when a segment has it, else those
//! one edit away, else those two away. Each kept term is then a query term of its own, weighted
//! as a guess at the term the user meant:
//!
//! - its BM25 weight comes from the largest document frequency of the set, not its own, so a
//!   rare misspelling or a rare completion does not outscore the common term on the strength
//!   of its rarity;
//! - that weight is shared out by document frequency: a term counts `df / max df` of it, so
//!   the likeliest completion weighs as the word would and the rest add a little each, however
//!   many there are;
//! - a fuzzy term counts `(n − e) / n` of its share, `n` being the characters of the word and
//!   `e` the term's edits.
//!
//! On BEIR (concorde-eval `--perturb`), sharing ranks a cut-off last word as well as keeping
//! only its likeliest completion does, without dropping the documents holding the others;
//! summing full weights over fifty completions ranked worse than not expanding at all.

use super::fuzzy::{Automaton, Edits, Reach};
use crate::blocks::TermLists;
use crate::error::CorruptSegment;
use crate::field::FieldId;
use crate::read::{Step, TermPostings, TermWalk};
use crate::search::{TermsAndWeights, View};
use crate::source::Source;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use concorde_rank::{Bm25, TermWeight};
use core::cmp::Reverse;
use core::num::NonZeroU16;

/// One word of a [`WordQuery`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Word<'q> {
    /// The term as written.
    Exact(&'q [u8]),
    /// The term as written while it is rare: left out when more than the [`Share`] of the
    /// field's documents hold it, unless no other word of the query would be left.
    ///
    /// For a unit that says little on its own beside the others an analyzer emits over the
    /// same text, such as the words and character bigrams of a Chinese run, which cover the
    /// same characters twice. A common term's list is among the longest of a query, and
    /// adding little to any score it keeps the top-k floor from rising.
    Weak(&'q [u8], Share),
    /// Every term starting with these bytes, the bytes themselves included.
    Prefix(&'q [u8]),
    /// Every term within a few edits of a word.
    Fuzzy(Fuzzy<'q>),
}

impl Word<'_> {
    /// Whether the word asks for `term`, as a search expands it (before the cap on
    /// [`Expansions`]): what a highlighter marks.
    #[must_use]
    pub fn matches(&self, term: &[u8]) -> bool {
        match self {
            Self::Exact(exact) | Self::Weak(exact, _) => term == *exact,
            Self::Prefix(prefix) => term.starts_with(prefix),
            Self::Fuzzy(fuzzy) => {
                fuzzy.bounds(term)
                    && core::str::from_utf8(term).is_ok_and(|text| {
                        matches!(
                            Automaton::new(fuzzy.word, fuzzy.edits).feed(text),
                            Reach::Within(_)
                        )
                    })
            }
        }
    }
}

/// A word and the edits a term may be from it, counted in characters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fuzzy<'q> {
    word: &'q str,
    edits: Edits,
    from: &'q [u8],
    before: Option<&'q [u8]>,
}

impl<'q> Fuzzy<'q> {
    /// The terms at most `edits` from `word`.
    #[must_use]
    pub const fn new(word: &'q str, edits: Edits) -> Self {
        Self {
            word,
            edits,
            from: b"",
            before: None,
        }
    }

    /// Only the terms sorting at or after `from`: an analyzer that marks some units with a
    /// leading byte (stems, n-grams) keeps them out of a word's expansion this way.
    #[must_use]
    pub const fn from_term(self, from: &'q [u8]) -> Self {
        Self { from, ..self }
    }

    /// Only the terms sorting before `before`. Any character may stand in for one the word
    /// has, so a walk visits each distinct first character of the terms it covers: an
    /// analyzer whose terms past some point are of another writing system (CJK words or
    /// bigrams, thousands of first characters, none a typo of a word in letters) ends the
    /// walk there.
    #[must_use]
    pub const fn before_term(self, before: &'q [u8]) -> Self {
        Self {
            before: Some(before),
            ..self
        }
    }

    /// Whether `term` lies within the bounds.
    fn bounds(&self, term: &[u8]) -> bool {
        term >= self.from && self.before.is_none_or(|before| term < before)
    }
}

/// How common a [`Word::Weak`] may be and still count: the most of a field's documents, in
/// percent, that may hold it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Share(u8);

impl Share {
    /// `percent` of the documents: from 100 on, a word always counts.
    #[must_use]
    pub const fn percent(percent: u8) -> Self {
        Self(percent)
    }

    /// The share in percent.
    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    /// Whether a term in `df` of `documents` documents is held by more than the share.
    fn exceeded(self, df: u64, documents: u64) -> bool {
        df.saturating_mul(100) > documents.saturating_mul(u64::from(self.0))
    }
}

/// The most terms a word expands to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Expansions(NonZeroU16);

impl Expansions {
    /// At most `terms` terms per word.
    #[must_use]
    pub const fn new(terms: NonZeroU16) -> Self {
        Self(terms)
    }

    /// The most terms per word.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0.get()
    }

    fn limit(self) -> usize {
        usize::from(self.0.get())
    }
}

impl Default for Expansions {
    /// Ten. With weights shared out by document frequency, the completions past the ten
    /// commonest add next to nothing: on BEIR's cut-off queries ten and fifty rank alike
    /// (nDCG@10 and recall@100 within 0.001), and on the Internet Computer a one-letter prefix
    /// over 10,000 documents costs 15 M instructions with ten and 42 M with fifty.
    fn default() -> Self {
        Self(NonZeroU16::MIN.saturating_add(9))
    }
}

/// The words of a query, ranked together as [`search_words`](crate::search_words) does.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WordQuery {
    words: Vec<Owned>,
    expansions: Expansions,
}

impl<'q> FromIterator<Word<'q>> for WordQuery {
    fn from_iter<I: IntoIterator<Item = Word<'q>>>(words: I) -> Self {
        Self {
            words: words.into_iter().map(Owned::from).collect(),
            expansions: Expansions::default(),
        }
    }
}

impl WordQuery {
    /// The query of `words` (any [`Word`]s); a word listed twice counts twice.
    pub fn new<I: IntoIterator>(words: I) -> Self
    where
        Self: FromIterator<I::Item>,
    {
        words.into_iter().collect()
    }

    /// The same words, each expanding to at most `expansions` terms.
    #[must_use]
    pub fn with_expansions(self, expansions: Expansions) -> Self {
        Self { expansions, ..self }
    }

    /// The query without the exact words in `terms` (sorted) and with each other exact word
    /// once: a phrase query's other words, which its phrases' terms already score.
    pub(super) fn without_exact(self, terms: &[Vec<u8>]) -> Self {
        let mut seen: Vec<Vec<u8>> = Vec::new();
        let words = self
            .words
            .into_iter()
            .filter(|word| match word {
                Owned::Exact(term) | Owned::Weak(term, _) => {
                    let fresh = terms.binary_search(term).is_err() && !seen.contains(term);
                    seen.push(term.clone());
                    fresh
                }
                Owned::Prefix(_) | Owned::Fuzzy { .. } => true,
            })
            .collect();
        Self { words, ..self }
    }
}

/// A [`Word`] that owns its bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Owned {
    Exact(Vec<u8>),
    Weak(Vec<u8>, Share),
    Prefix(Vec<u8>),
    Fuzzy {
        word: String,
        edits: Edits,
        from: Vec<u8>,
        before: Option<Vec<u8>>,
    },
}

impl From<Word<'_>> for Owned {
    fn from(word: Word<'_>) -> Self {
        match word {
            Word::Exact(term) => Self::Exact(term.to_vec()),
            Word::Weak(term, share) => Self::Weak(term.to_vec(), share),
            Word::Prefix(prefix) => Self::Prefix(prefix.to_vec()),
            Word::Fuzzy(fuzzy) => Self::Fuzzy {
                word: fuzzy.word.into(),
                edits: fuzzy.edits,
                from: fuzzy.from.to_vec(),
                before: fuzzy.before.map(<[u8]>::to_vec),
            },
        }
    }
}

impl Owned {
    /// The word it holds.
    fn word(&self) -> Word<'_> {
        match self {
            Self::Exact(term) => Word::Exact(term),
            Self::Weak(term, share) => Word::Weak(term, *share),
            Self::Prefix(prefix) => Word::Prefix(prefix),
            Self::Fuzzy {
                word,
                edits,
                from,
                before,
            } => Word::Fuzzy(Fuzzy {
                word,
                edits: *edits,
                from,
                before: before.as_deref(),
            }),
        }
    }
}

/// The query terms `query` stands for in `field` of `views`: by view, by term, their postings
/// there, and by term, their weights with `bm25`. A [`Word::Weak`] held by more than its share
/// of the field's `documents` stands for none while another word stands for some.
pub(super) fn resolve<'s, S: Source>(
    views: &[View<'s, S>],
    field: FieldId,
    query: &WordQuery,
    (bm25, documents): (&Bm25, u64),
) -> Result<TermsAndWeights<'s>, CorruptSegment> {
    let mut postings: Vec<Vec<Option<TermPostings<'s>>>> =
        views.iter().map(|_| Vec::new()).collect();
    let mut weights = Vec::new();
    let words = query
        .words
        .iter()
        .map(|word| {
            let word = word.word();
            Ok((
                word,
                keep(candidates(views, field, word)?, query.expansions),
            ))
        })
        .collect::<Result<Vec<_>, CorruptSegment>>()?;
    let common: Vec<bool> = words
        .iter()
        .map(|(word, kept)| {
            let Word::Weak(_, share) = word else {
                return false;
            };
            kept.iter().any(|term| share.exceeded(term.df, documents))
        })
        .collect();
    let others_remain = common.contains(&false);
    for ((word, kept), common) in words.into_iter().zip(common) {
        if common && others_remain {
            continue;
        }
        let Some(df) = kept.iter().map(|term| term.df).max() else {
            continue;
        };
        let weight = bm25.weight(df);
        for term in kept {
            weights.push(share(weight, &term, df, word));
            for (view, (found, lists)) in views.iter().zip(postings.iter_mut().zip(term.lists)) {
                found.push(
                    lists
                        .map(|lists| postings_of(view, field, lists))
                        .transpose()?
                        .flatten(),
                );
            }
        }
    }
    Ok((postings, weights))
}

/// A term a [`Word`] matches: see [`terms_matching`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Matched {
    term: Vec<u8>,
    edits: u8,
    df: u64,
}

impl Matched {
    /// The term.
    #[must_use]
    pub fn term(&self) -> &[u8] {
        &self.term
    }

    /// How many edits it is from a fuzzy word; 0 for any other word.
    #[must_use]
    pub const fn edits(&self) -> u8 {
        self.edits
    }

    /// How many documents hold it, over the views, deleted ones included.
    #[must_use]
    pub const fn df(&self) -> u64 {
        self.df
    }
}

/// The terms in `field` of `views` that `word` [matches](Word::matches), for a caller that
/// weighs them itself.
///
/// They come fewest edits first, then the most documents, then byte order, at most
/// `expansions` of them. A fuzzy word matches every term within its edits, itself included, not
/// only its nearest as in a [`WordQuery`].
///
/// # Errors
///
/// [`CorruptSegment`] when a dictionary block it reads is damaged.
pub fn terms_matching<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    word: Word<'_>,
    expansions: Expansions,
) -> Result<Vec<Matched>, CorruptSegment> {
    let found = match word {
        Word::Fuzzy(fuzzy) => expand(views, field, fuzzy.from, || FuzzyWalk::new(fuzzy))?,
        Word::Exact(_) | Word::Weak(..) | Word::Prefix(_) => candidates(views, field, word)?,
    };
    Ok(keep(found, expansions)
        .into_iter()
        .filter(|found| found.df > 0)
        .map(
            |Candidate {
                 term, edits, df, ..
             }| Matched { term, edits, df },
        )
        .collect())
}

/// The terms `word` may stand for in `field` of `views`.
fn candidates<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    word: Word<'_>,
) -> Result<Vec<Candidate>, CorruptSegment> {
    match word {
        Word::Exact(term) | Word::Weak(term, _) => exact(views, field, term),
        Word::Prefix(prefix) => expand(views, field, prefix, || PrefixWalk::new(prefix)),
        Word::Fuzzy(fuzzy) => nearest(views, field, fuzzy),
    }
}

/// The part of `weight`, the weight of the most frequent of the word's terms (`df` documents),
/// that `term` carries: its share of `df`, and for a typo also `(n − e) / n`.
fn share(weight: TermWeight, term: &Candidate, df: u64, word: Word<'_>) -> TermWeight {
    let (part, whole) = ratio(term.df, df);
    let weight = weight.scaled(part, whole);
    let edits = u32::from(term.edits);
    let chars = match word {
        Word::Fuzzy(fuzzy) => u32::try_from(fuzzy.word.chars().count()).unwrap_or(u32::MAX),
        Word::Exact(_) | Word::Weak(..) | Word::Prefix(_) => return weight,
    };
    if edits == 0 {
        weight
    } else {
        weight.scaled(chars.saturating_sub(edits).max(1), chars.max(1))
    }
}

/// `part / whole` as a ratio of `u32`s, both shifted right alike until `whole` fits.
fn ratio(part: u64, whole: u64) -> (u32, u32) {
    let shift = 64u32
        .saturating_sub(whole.leading_zeros())
        .saturating_sub(32);
    let fit = |n: u64| u32::try_from(n >> shift).unwrap_or(u32::MAX);
    (fit(part), fit(whole).max(1))
}

/// A term found for a word: its edits, its document frequency over the views and where its
/// lists are in each.
struct Candidate {
    term: Vec<u8>,
    edits: u8,
    df: u64,
    lists: Vec<Option<TermLists>>,
}

/// The term itself, kept whether or not a view has it.
fn exact<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    term: &[u8],
) -> Result<Vec<Candidate>, CorruptSegment> {
    let lists = views
        .iter()
        .map(|view| view.segment.term_lists(field, term))
        .collect::<Result<Vec<_>, _>>()?;
    let mut df = 0_u64;
    for (view, lists) in views.iter().zip(&lists) {
        let held = lists.map_or(Ok(0), |lists| df_of(view, field, lists))?;
        df = df.saturating_add(u64::from(held));
    }
    Ok(alloc::vec![Candidate {
        term: term.to_vec(),
        edits: 0,
        df,
        lists,
    }])
}

/// The terms a walk made by `walk` finds from `from` on in each view, merged.
fn expand<S: Source, W: TermWalk + Collected>(
    views: &[View<'_, S>],
    field: FieldId,
    from: &[u8],
    walk: impl Fn() -> W,
) -> Result<Vec<Candidate>, CorruptSegment> {
    let mut found: BTreeMap<Vec<u8>, Candidate> = BTreeMap::new();
    for (at, view) in views.iter().enumerate() {
        let mut walker = walk();
        view.segment.walk_terms(field, from, &mut walker)?;
        for (term, edits, lists) in walker.into_terms() {
            let df = df_of(view, field, lists)?;
            if df == 0 {
                continue;
            }
            let entry = found.entry(term.clone()).or_insert_with(|| Candidate {
                term,
                edits,
                df: 0,
                lists: views.iter().map(|_| None).collect(),
            });
            entry.df = entry.df.saturating_add(u64::from(df));
            if let Some(slot) = entry.lists.get_mut(at) {
                *slot = Some(lists);
            }
        }
    }
    Ok(found.into_values().collect())
}

/// The terms nearest `fuzzy`: the word itself when a view has it, else those an edit away,
/// else (when it allows two) those two edits away. Each walk is cheaper than the next, and a
/// nearer term is what the misspelling most likely meant.
fn nearest<S: Source>(
    views: &[View<'_, S>],
    field: FieldId,
    fuzzy: Fuzzy<'_>,
) -> Result<Vec<Candidate>, CorruptSegment> {
    if fuzzy.bounds(fuzzy.word.as_bytes()) {
        let itself = exact(views, field, fuzzy.word.as_bytes())?;
        if itself.iter().any(|term| term.df > 0) {
            return Ok(itself);
        }
    }
    for edits in fuzzy.edits.up_to() {
        let within = Fuzzy { edits, ..fuzzy };
        let found = expand(views, field, fuzzy.from, || FuzzyWalk::new(within))?;
        if !found.is_empty() {
            return Ok(found);
        }
    }
    Ok(Vec::new())
}

/// The best `expansions` of `terms`: fewest edits, then most documents, then byte order.
fn keep(mut terms: Vec<Candidate>, expansions: Expansions) -> Vec<Candidate> {
    terms.sort_by(|a, b| (a.edits, Reverse(a.df), &a.term).cmp(&(b.edits, Reverse(b.df), &b.term)));
    terms.truncate(expansions.limit());
    terms
}

/// The postings of a term of `field` at `lists` in `view`, `None` when the view lacks the field.
fn postings_of<'s, S: Source>(
    view: &View<'s, S>,
    field: FieldId,
    lists: TermLists,
) -> Result<Option<TermPostings<'s>>, CorruptSegment> {
    view.segment
        .field(field)
        .map(|stats| view.segment.postings_of(lists, stats.spec()))
        .transpose()
}

/// How many documents `view` is asked of hold the term of `field` at `lists`, deleted or not.
fn df_of<S: Source>(
    view: &View<'_, S>,
    field: FieldId,
    lists: TermLists,
) -> Result<u32, CorruptSegment> {
    if view.seen.counted().are_all() {
        return Ok(lists.df());
    }
    let held = postings_of(view, field, lists)?;
    held.map_or(Ok(0), |held| view.df(&held))
}

/// A walk that hands over the terms it collected, each with its edits.
trait Collected {
    fn into_terms(self) -> Vec<(Vec<u8>, u8, TermLists)>;
}

/// The terms starting with a prefix.
struct PrefixWalk<'q> {
    prefix: &'q [u8],
    terms: Vec<(Vec<u8>, u8, TermLists)>,
}

impl<'q> PrefixWalk<'q> {
    const fn new(prefix: &'q [u8]) -> Self {
        Self {
            prefix,
            terms: Vec::new(),
        }
    }
}

impl TermWalk for PrefixWalk<'_> {
    fn visit(&mut self, term: &[u8], lists: TermLists) -> Step {
        if !term.starts_with(self.prefix) {
            return Step::Stop;
        }
        self.terms.push((term.to_vec(), 0, lists));
        Step::Next
    }
}

impl Collected for PrefixWalk<'_> {
    fn into_terms(self) -> Vec<(Vec<u8>, u8, TermLists)> {
        self.terms
    }
}

/// The terms within some edits of a word.
struct FuzzyWalk<'q> {
    automaton: Automaton,
    /// Where the walk ends: [`Fuzzy::before_term`].
    before: Option<&'q [u8]>,
    terms: Vec<(Vec<u8>, u8, TermLists)>,
}

impl<'q> FuzzyWalk<'q> {
    fn new(fuzzy: Fuzzy<'q>) -> Self {
        Self {
            automaton: Automaton::new(fuzzy.word, fuzzy.edits),
            before: fuzzy.before,
            terms: Vec::new(),
        }
    }

    /// Whether the walk ends before `term`.
    fn ends_before(&self, term: &[u8]) -> bool {
        self.before.is_some_and(|before| term >= before)
    }
}

impl TermWalk for FuzzyWalk<'_> {
    fn visit(&mut self, term: &[u8], lists: TermLists) -> Step {
        if self.ends_before(term) {
            return Step::Stop;
        }
        let Ok(text) = core::str::from_utf8(term) else {
            return Step::Next;
        };
        match self.automaton.feed(text) {
            Reach::Within(edits) => self.terms.push((term.to_vec(), edits, lists)),
            Reach::Beyond => {}
            Reach::Dead => {
                return self
                    .automaton
                    .next_alive()
                    .map(String::into_bytes)
                    .filter(|next| !self.ends_before(next))
                    .map_or(Step::Stop, Step::Seek);
            }
        }
        Step::Next
    }
}

impl Collected for FuzzyWalk<'_> {
    fn into_terms(self) -> Vec<(Vec<u8>, u8, TermLists)> {
        self.terms
    }
}

#[cfg(test)]
mod tests {
    use super::{Edits, Expansions, Fuzzy, Word, ratio};

    #[test]
    fn words_match_what_they_ask_for() {
        assert!(Word::Exact(b"data").matches(b"data"));
        assert!(!Word::Exact(b"data").matches(b"database"));
        assert!(Word::Prefix(b"data").matches(b"database"));
        assert!(Word::Prefix(b"data").matches(b"data"));
        assert!(!Word::Prefix(b"data").matches(b"dat"));
        let fuzzy = Fuzzy::new("databse", Edits::One);
        assert!(Word::Fuzzy(fuzzy).matches(b"database"));
        assert!(Word::Fuzzy(fuzzy).matches(b"databse"));
        assert!(!Word::Fuzzy(fuzzy).matches(b"datum"));
        assert!(!Word::Fuzzy(fuzzy).matches(&[0xFF]), "not text");
        let swap = Fuzzy::new("form", Edits::One);
        assert!(
            Word::Fuzzy(swap).matches(b"from"),
            "an adjacent swap is one edit"
        );
        let bounded = fuzzy.from_term(b" ").before_term("\u{2E80}".as_bytes());
        assert!(Word::Fuzzy(bounded).matches(b"database"));
        assert!(
            !Word::Fuzzy(bounded).matches(b"\x01database"),
            "before the bounds"
        );
        let cjk = Fuzzy::new("\u{4E00}a", Edits::One).before_term("\u{2E80}".as_bytes());
        assert!(
            !Word::Fuzzy(cjk).matches("\u{4E00}".as_bytes()),
            "past the bounds"
        );
    }

    #[test]
    fn expansions_default_to_ten() {
        assert_eq!(Expansions::default().get(), 10);
    }

    #[test]
    fn ratios_shift_both_sides_until_the_whole_fits() {
        assert_eq!(ratio(3, 7), (3, 7));
        assert_eq!(ratio(3 << 33, 1 << 34), (3 << 30, 1 << 31));
        assert_eq!(ratio(0, 0), (0, 1));
    }
}
