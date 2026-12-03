//! Gleaph's `koine` analyzer as of gleaph `fea5740` (`text-canister/src/analyzer_multilingual.rs`)
//! without a resident dictionary: the baseline the other analyzers are measured against.
//!
//! The rule layers are copied verbatim so the measurement is of what Gleaph ships; only the
//! dispatch loop is restated without positions.

use super::Analyzer;
use crate::error::EvalError;
use unicode_segmentation::UnicodeSegmentation;

const BIGRAM_FIELD: char = '\u{1F}';

/// Hiragana U+3041..=U+3096, Katakana U+30A1..=U+30FF, and CJK Unified Ideographs
/// U+4E00..=U+9FFF. Mirrors `analyzer::is_cjk_char` so the composite's CJK runs align
/// with what the v1 bigram analyzer would emit (no behavior drift for pure-Han
/// fixtures on id 0 vs id 1).
fn is_cjk_char(c: char) -> bool {
    matches!(
        c,
        '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FF}' | '\u{4E00}'..='\u{9FFF}'
    )
}

/// True for Hangul ranges (Syllables + Jamo + Compatibility Jamo). The Korean layer
/// only acts on these; everything else passes through.
fn is_hangul(c: char) -> bool {
    matches!(
        c,
        '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}'
    )
}

/// True for Latin-script letters (Basic Latin U+0041..=U+007A, Latin-1 Supplement
/// U+00C0..=U+00FF, Latin Extended A/B). The Porter layer only acts on these.
fn is_latin(c: char) -> bool {
    c.is_ascii_alphabetic()
        || matches!(c, '\u{00C0}'..='\u{024F}')
        || matches!(c, '\u{1E00}'..='\u{1EFF}')
}

/// True for characters kept inside a non-CJK word token (digits, underscore, anything
/// alphanumeric outside the script-specific layer). Mirrors the v1 analyzer's
/// `is_word_char` contract for the gaps between runs.
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

// -- Script-run classification -------------------------------------------------------------

/// Per-segment run classification, the dispatch unit of the composite. A run is the
/// maximal contiguous span of characters that all belong to the same dispatch class.
/// CJK (kanji+kana) is one class, so a Japanese word that mixes kanji and kana
/// (走った, 東京都に) reaches the mecab layer whole; [`classify_run`] then tells a
/// pure-Han run from a Japanese one. Hangul is one class; Latin is one class; everything else (digits, symbols, mixed scripts within one segment)
/// falls into `Other` and is emitted whole (matching the v1 analyzer's
/// non-CJK-pass contract).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptClass {
    /// Han + Hiragana + Katakana: the class of every CJK character, and of a run that
    /// holds kana → bigrams, plus the mecab layer's lemmas (the Japanese layer).
    Japanese,
    /// A run of CJK Unified Ideographs only → bigrams alone.
    HanOnly,
    /// Hangul → 조사/어미 suffix strip.
    Hangul,
    /// Latin-script word → Porter stem.
    Latin,
    /// Any other character (digit, symbol, mixed script in one segment) → emit whole.
    Other,
}

fn classify(c: char) -> ScriptClass {
    if is_cjk_char(c) {
        // Kanji and kana share one run; `classify_run` decides pure Han by inspecting
        // the whole run.
        ScriptClass::Japanese
    } else if is_hangul(c) {
        ScriptClass::Hangul
    } else if is_latin(c) {
        ScriptClass::Latin
    } else {
        ScriptClass::Other
    }
}

/// Classifies a maximal run by inspecting the run as a whole. A Han-only run
/// (no kana anywhere in it) is `HanOnly`; a Han+kana mixed run is `Japanese` (the
/// mecab layer treats it as one chunked piece of Japanese text). A Hangul run is
/// always `Hangul`; a Latin run is `Latin`; everything else is `Other`. Empty runs
/// map to `Other` (caller must drop them).
fn classify_run(run: &str) -> ScriptClass {
    if run.is_empty() {
        return ScriptClass::Other;
    }
    let mut has_kanji = false;
    let mut has_kana = false;
    let mut has_hangul = false;
    let mut has_latin = false;
    let mut has_mixed = false;
    for c in run.chars() {
        if ('\u{4E00}'..='\u{9FFF}').contains(&c) {
            has_kanji = true;
        } else if matches!(c, '\u{3041}'..='\u{3096}' | '\u{30A1}'..='\u{30FF}') {
            has_kana = true;
        } else if is_hangul(c) {
            has_hangul = true;
        } else if is_latin(c) {
            has_latin = true;
        } else {
            has_mixed = true;
        }
    }
    // Mixed-script runs (e.g. embedded punctuation or different scripts) route to
    // Japanese when they contain any CJK content; otherwise the first detected
    // class wins (the per-character dispatch above already broke the run on
    // script-class changes, so a single-class run is the common case here).
    if has_mixed {
        if has_kanji || has_kana {
            ScriptClass::Japanese
        } else if has_hangul {
            ScriptClass::Hangul
        } else if has_latin {
            ScriptClass::Latin
        } else {
            ScriptClass::Other
        }
    } else if has_kana {
        // Kana present (with or without Han): Japanese (the mecab layer).
        ScriptClass::Japanese
    } else if has_kanji {
        ScriptClass::HanOnly
    } else if has_hangul {
        ScriptClass::Hangul
    } else if has_latin {
        ScriptClass::Latin
    } else {
        ScriptClass::Other
    }
}

// -- Layer dispatch ------------------------------------------------------------------------

/// Analyzes a maximal CJK run: when it is `Japanese` (it holds kana) and the Japanese
/// dictionary is resident, the mecab layer's lemmas over the whole run (one Viterbi
/// call; the dictionary decides word boundaries); then, for every run, its bigrams.

/// Expands one CJK run into overlapping character bigrams, a lone character staying a
/// unigram (the v1 contract), each behind [`BIGRAM_FIELD`]. The bigrams form over the
/// kana counter-variant fold (ヶ/ヵ → ケ), like id 1's, so 3ヶ月 and 3ケ月 share them; the
/// fold never reaches the mecab layer's input (dictionary fidelity, plan 0339).
fn emit_bigrams(run: &str, out: &mut Vec<String>) {
    let mut folded = run.to_owned();
    morph_dict::normalize::fold_unit(&mut folded);
    let chars: Vec<char> = folded.chars().collect();
    match chars.as_slice() {
        [c] => out.push([BIGRAM_FIELD, *c].iter().collect()),
        _ => out.extend(
            chars
                .windows(2)
                .map(|pair| core::iter::once(&BIGRAM_FIELD).chain(pair).collect()),
        ),
    }
}
// -- Hangul layer (closed-class 조사/어미 suffix strip) -------------------------------------

/// Hangul L-consonant (받침) extraction: maps one Hangul syllable to its 받침
/// codepoint, or 0 if there is no 받침. The vowel + 받침 decomposition uses the
/// standard formula (Unicode PR #209): base = 0xAC00, onset = 21, coda = 28.
fn jongseong(c: char) -> u32 {
    let code = c as u32;
    if !(0xAC00..=0xD7A3).contains(&code) {
        return 0;
    }
    (code - 0xAC00) % 28
}

/// True if the Hangul syllable has a 받침 (final consonant).
fn has_jongseong(c: char) -> bool {
    (0xAC00..=0xD7A3).contains(&(c as u32)) && jongseong(c) != 0
}

/// One 조사 (postposition): `jongsung` is the form required after a 받침-final
/// syllable, `no_jongsung` the form after a vowel-final syllable. Invariable 조사
/// (no allomorphy) carry the same form in both slots. The ㄹ 받침 follows the
/// vowel-final form for the instrumental pair (으로/로) — handled by the validator.
struct JosaPair {
    jongsung: &'static str,
    no_jongsung: &'static str,
}

/// Closed-class 조사 table (the plan's "~80 조사" v0 core, deduplicated). Each
/// allomorphic pair is one row; invariable 조사 repeat their surface.
const JOSA_TABLE: &[JosaPair] = &[
    JosaPair {
        jongsung: "은",
        no_jongsung: "는",
    }, // topic
    JosaPair {
        jongsung: "이",
        no_jongsung: "가",
    }, // subject
    JosaPair {
        jongsung: "을",
        no_jongsung: "를",
    }, // object
    JosaPair {
        jongsung: "으로",
        no_jongsung: "로",
    }, // instrumental (ㄹ 받침 → 로)
    JosaPair {
        jongsung: "과",
        no_jongsung: "와",
    }, // and/with
    JosaPair {
        jongsung: "과의",
        no_jongsung: "와의",
    },
    JosaPair {
        jongsung: "과는",
        no_jongsung: "와는",
    },
    JosaPair {
        jongsung: "과도",
        no_jongsung: "와도",
    },
    JosaPair {
        jongsung: "으로는",
        no_jongsung: "로는",
    },
    JosaPair {
        jongsung: "으로서",
        no_jongsung: "로서",
    },
    JosaPair {
        jongsung: "으로써",
        no_jongsung: "로써",
    },
    JosaPair {
        jongsung: "으로부터",
        no_jongsung: "로부터",
    },
    JosaPair {
        jongsung: "이나",
        no_jongsung: "나",
    }, // or
    JosaPair {
        jongsung: "이랑",
        no_jongsung: "랑",
    }, // and (colloquial)
    JosaPair {
        jongsung: "이며",
        no_jongsung: "며",
    },
    JosaPair {
        jongsung: "이라",
        no_jongsung: "라",
    }, // called
    JosaPair {
        jongsung: "이든",
        no_jongsung: "든",
    },
    JosaPair {
        jongsung: "이라도",
        no_jongsung: "라도",
    },
    JosaPair {
        jongsung: "이야",
        no_jongsung: "야",
    },
    JosaPair {
        jongsung: "이여",
        no_jongsung: "여",
    },
    // Invariable (no 받침 allomorphy): both slots identical.
    JosaPair {
        jongsung: "에서",
        no_jongsung: "에서",
    }, // locative
    JosaPair {
        jongsung: "에",
        no_jongsung: "에",
    },
    JosaPair {
        jongsung: "에게",
        no_jongsung: "에게",
    }, // dative (person)
    JosaPair {
        jongsung: "에게서",
        no_jongsung: "에게서",
    },
    JosaPair {
        jongsung: "한테",
        no_jongsung: "한테",
    },
    JosaPair {
        jongsung: "한테서",
        no_jongsung: "한테서",
    },
    JosaPair {
        jongsung: "께",
        no_jongsung: "께",
    }, // honorific dative
    JosaPair {
        jongsung: "도",
        no_jongsung: "도",
    }, // also
    JosaPair {
        jongsung: "만",
        no_jongsung: "만",
    }, // only
    JosaPair {
        jongsung: "부터",
        no_jongsung: "부터",
    }, // from (time/place)
    JosaPair {
        jongsung: "처럼",
        no_jongsung: "처럼",
    }, // like
    JosaPair {
        jongsung: "같이",
        no_jongsung: "같이",
    }, // together/like
    JosaPair {
        jongsung: "마다",
        no_jongsung: "마다",
    }, // every
    JosaPair {
        jongsung: "보다",
        no_jongsung: "보다",
    }, // than
    JosaPair {
        jongsung: "마다의",
        no_jongsung: "마다의",
    },
    JosaPair {
        jongsung: "의",
        no_jongsung: "의",
    }, // genitive
    JosaPair {
        jongsung: "에 대한",
        no_jongsung: "에 대한",
    },
    JosaPair {
        jongsung: "에서의",
        no_jongsung: "에서의",
    },
    JosaPair {
        jongsung: "에는",
        no_jongsung: "에는",
    },
    JosaPair {
        jongsung: "에게는",
        no_jongsung: "에게는",
    },
];

/// 어미 (verbal endings) — closed-class table, longest match first. The list covers
/// the common conjugation suffixes including the ㄷ/ㅂ/르 irregular surface forms
/// (웠/워 for ㅂ stems, 어 for ㄷ stems, 라/랐 for 르 stems): the strip is
/// deliberately approximate (it does not reconstruct the dictionary stem), and the
/// surface+stem dual emission preserves the recall path when the stem extraction
/// under- or over-strips.
const EOMI_TABLE: &[&str] = &[
    // Honorific/formal endings (longest first within the match loop).
    "시겠습니다",
    "셨습니다",
    "십니다",
    "셨어요",
    "세요",
    "겠습니다",
    "었습니다",
    "였습니다",
    "습니까",
    "ㅂ니까",
    "ㅂ니다",
    "습니다",
    // Polite endings.
    "었어요",
    "었습니까",
    "아요",
    "어요",
    "여요",
    "이에요",
    "예요",
    // Past/evidential morphology (incl. ㅂ-irregular 워/웠 and ㄹ-irregular 랄/랐).
    "었었",
    "였었",
    "았었",
    "웠",
    "워",
    "랐",
    "라",
    "았",
    "었",
    "였",
    "겠",
    "았어",
    "었어",
    "였어",
    "았고",
    "었고",
    "였고",
    "았다",
    "었다",
    "였다",
    "았지",
    "었지",
    "였지",
    // Connective / causal / conditional.
    "아서",
    "어서",
    "여서",
    "으니",
    "으면",
    "이니",
    "이라서",
    "라서",
    "아도",
    "어도",
    "이라도",
    "라도",
    "지만",
    "는데",
    "은데",
    "ㄴ데",
    "면서",
    "며",
    "고",
    "거나",
    "나",
    // Nominalizer / sentence-final.
    "는것",
    "을것",
    "것",
    "음",
    "임",
    "기",
    // Adnominal.
    "는",
    "을",
    "ㄴ",
    "ㄹ",
    "은",
    // Plain / informal sentence endings.
    "야",
    "지",
    "네",
    "군",
    "다",
    "이다",
    "ㄴ다",
    // Irregular-stem residue (받침 units after ㄷ/ㅂ/르 contraction).
    "ㄹ",
    "ㅁ",
];

/// Longest 어미 match: returns the STEM LENGTH (chars kept after stripping) or
/// `None` when no 어미 matches. A strip must leave at least one syllable.
fn match_eomi(chars: &[char]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &eomi in EOMI_TABLE {
        let eomi_chars: Vec<char> = eomi.chars().collect();
        if eomi_chars.is_empty() || chars.len() <= eomi_chars.len() {
            continue;
        }
        let tail = &chars[chars.len() - eomi_chars.len()..];
        if tail == eomi_chars.as_slice() {
            let stem_len = chars.len() - eomi_chars.len();
            if stem_len > 0 {
                best = Some(best.map_or(stem_len, |b: usize| b.max(stem_len)));
            }
        }
    }
    best
}

/// Validity of a 조사 surface after the preceding syllable: the matched form must
/// agree with the preceding syllable's 받침 (the allomorphy contract). The special
/// ㄹ 받침 follows the vowel-final form for every allomorphic pair ( 으로/로 is the
/// visible case: 길로, not 길으로).
fn josa_valid_after(surface: &str, preceding: char) -> bool {
    let jongsungful = has_jongseong(preceding) && jongseong(preceding) != 8; // ㄹ 받침 = index 8
    for pair in JOSA_TABLE {
        if pair.jongsung == pair.no_jongsung {
            // Invariable 조사: valid after any syllable.
            if pair.jongsung == surface {
                return true;
            }
            continue;
        }
        if pair.jongsung == surface {
            return jongsungful;
        }
        if pair.no_jongsung == surface {
            return !jongsungful;
        }
    }
    false
}

/// Longest valid 조사 match: returns the STEM LENGTH or `None`.
fn match_josa(chars: &[char]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for pair in JOSA_TABLE {
        for surface in [pair.jongsung, pair.no_jongsung] {
            let surface_chars: Vec<char> = surface.chars().collect();
            if surface_chars.is_empty() || chars.len() <= surface_chars.len() {
                continue;
            }
            let stem_len = chars.len() - surface_chars.len();
            let tail = &chars[stem_len..];
            if tail != surface_chars.as_slice() {
                continue;
            }
            let preceding = chars[stem_len - 1];
            if josa_valid_after(surface, preceding) {
                best = Some(best.map_or(stem_len, |b: usize| b.max(stem_len)));
            }
        }
    }
    best
}

/// Korean layer: dictionary-or-strip dispatch (plan 0343). When the Korean dictionary
/// is loaded the run goes through the pinned mecab analyzer (ko-dic lemma units — the
/// same emission as the dedicated id-3 pipeline); otherwise the legacy surface+stem
/// dual emission below applies (closed-class strip, dict-free).
/// The surface keeps the eojeol recall (a query for the eojeol itself); the stem adds
/// the base-form recall (a query for the root word matches the eojeol via the
/// stem unit). The strip is approximate (closed class, no dictionary stem
/// reconstruction); the surface unit makes the layer recall-safe regardless.
/// Returns how its units take slots: a slot per lemma from the dictionary, otherwise the
/// surface and its stem in one.
fn layer_hangul(run: &str, out: &mut Vec<String>) {
    let chars: Vec<char> = run.chars().collect();
    if chars.is_empty() {
        return;
    }
    out.push(run.to_string());
    let stem_len = match_eomi(&chars).or_else(|| match_josa(&chars));
    if let Some(stem_len) = stem_len
        && stem_len > 0
    {
        let stem: String = chars[..stem_len].iter().collect();
        if stem != run {
            out.push(stem);
        }
    }
}

// -- Latin layer (canonical Porter stemmer) ------------------------------------------------

/// Canonical Porter stemmer (the 1973 reference algorithm; the well-known five-step
/// measure-and-strip pipeline; English-only applied to Latin runs). The implementation
/// here is the compact reference form (~200 lines): each step is a list of
/// (condition, suffix, replacement) rules. Non-English Latin over-stem risk is
/// accepted and recorded; surface+stem dual emission preserves precision.
/// Gleaph's Porter stemmer.
pub(crate) fn porter(word: &str) -> String {
    porter_stem(word)
}

fn porter_stem(word: &str) -> String {
    // Step 1a: plurals → singular.
    let mut stem = word.to_string();
    if stem.ends_with("sses") {
        stem.truncate(stem.len() - 2); // ssess → ss
    } else if stem.ends_with("ies") {
        stem.truncate(stem.len() - 2); // ies → i
    } else if stem.ends_with("ss") {
        // leave alone
    } else if stem.ends_with("s") && stem.len() > 1 {
        stem.truncate(stem.len() - 1);
    }
    // Step 1b: past/gerund → present.
    if stem.len() >= 4 && stem.ends_with("eed") && measure(&stem[..stem.len() - 3]) > 0 {
        stem.truncate(stem.len() - 1);
    } else if stem.len() >= 5 && stem.ends_with("ed") && contains_vowel(&stem[..stem.len() - 2]) {
        stem.truncate(stem.len() - 2);
        // Re-apply step 1a rules to the trimmed stem.
        if stem.ends_with("at") || stem.ends_with("bl") || stem.ends_with("iz") {
            stem.push('e');
        } else if ends_with_double_consonant(&stem) && !ends_with_double_l_s_z(&stem) {
            stem.truncate(stem.len() - 1);
        } else if is_short_word(&stem) {
            stem.push('e');
        }
    } else if stem.len() >= 6 && stem.ends_with("ing") && contains_vowel(&stem[..stem.len() - 3]) {
        stem.truncate(stem.len() - 3);
        // Re-apply step 1a rules to the trimmed stem.
        if stem.ends_with("at") || stem.ends_with("bl") || stem.ends_with("iz") {
            stem.push('e');
        } else if ends_with_double_consonant(&stem) && !ends_with_double_l_s_z(&stem) {
            stem.truncate(stem.len() - 1);
        } else if is_short_word(&stem) {
            stem.push('e');
        }
    }
    // Step 1c: y → i (vowel in stem).
    if stem.len() >= 2 && stem.ends_with('y') && contains_vowel(&stem[..stem.len() - 1]) {
        stem.truncate(stem.len() - 1);
        stem.push('i');
    }
    // Step 2: common derivational suffixes.
    let step2 = [
        ("ational", "ate"),
        ("tional", "tion"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("ization", "ize"),
        ("ization", "ize"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ];
    for (suffix, repl) in step2 {
        if stem.len() > suffix.len()
            && stem.ends_with(suffix)
            && measure(&stem[..stem.len() - suffix.len()]) > 0
        {
            stem.truncate(stem.len() - suffix.len());
            stem.push_str(repl);
            break;
        }
    }
    // Step 3: more derivational suffixes.
    let step3 = [
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ];
    for (suffix, repl) in step3 {
        if stem.len() > suffix.len()
            && stem.ends_with(suffix)
            && measure(&stem[..stem.len() - suffix.len()]) > 0
        {
            stem.truncate(stem.len() - suffix.len());
            stem.push_str(repl);
            break;
        }
    }
    // Step 4: derivational cleanup.
    let suffixes_step4 = [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ou",
        "ism", "ate", "iti", "ous", "ive", "ize",
    ];
    for suffix in suffixes_step4 {
        if stem.len() > suffix.len()
            && stem.ends_with(suffix)
            && measure(&stem[..stem.len() - suffix.len()]) > 1
        {
            stem.truncate(stem.len() - suffix.len());
            break;
        }
    }
    // Step 5a: terminal e.
    if stem.len() >= 2
        && stem.ends_with('e')
        && (measure(&stem[..stem.len() - 1]) > 1
            || (measure(&stem[..stem.len() - 1]) == 1 && !ends_with_cvc(&stem[..stem.len() - 1])))
    {
        stem.truncate(stem.len() - 1);
    }
    // Step 5b: double-suffix collapse.
    if stem.len() >= 2 && measure(&stem) > 1 && stem.ends_with('l') && ends_with_double_l(&stem) {
        stem.truncate(stem.len() - 1);
    }
    stem
}

/// Measure = number of VC sequences `[C](VC){m}[V]` in the stem. The Porter
/// definition (compact form).
fn measure(stem: &str) -> usize {
    let mut m = 0;
    let mut prev = VcClass::None;
    for c in stem.chars() {
        let cur = if is_consonant(c) {
            VcClass::C
        } else if is_vowel(c) {
            VcClass::V
        } else {
            VcClass::None
        };
        if prev == VcClass::C && cur == VcClass::V {
            m += 1;
        }
        if cur != VcClass::None {
            prev = cur;
        }
    }
    m
}

#[derive(PartialEq, Eq, Copy, Clone)]
enum VcClass {
    None,
    C,
    V,
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U')
}

fn is_consonant(c: char) -> bool {
    c.is_ascii_alphabetic() && !is_vowel(c)
}

fn contains_vowel(s: &str) -> bool {
    s.chars().any(is_vowel)
}

fn ends_with_double_consonant(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        return false;
    }
    let last = chars[chars.len() - 1];
    let prev = chars[chars.len() - 2];
    last == prev && is_consonant(last) && last != 'l' && last != 's' && last != 'z'
}

fn ends_with_double_l_s_z(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        return false;
    }
    let last = chars[chars.len() - 1];
    last == 'l' || last == 's' || last == 'z'
}

fn ends_with_double_l(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 2 {
        return false;
    }
    chars[chars.len() - 1] == 'l' && chars[chars.len() - 2] == 'l'
}

fn is_short_word(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 3 {
        return false;
    }
    if !ends_with_cvc(s) {
        return false;
    }
    chars.len() == measure(s) * 2 + 2
}

fn ends_with_cvc(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    if chars.len() < 3 {
        return false;
    }
    let last = chars[chars.len() - 1];
    let mid = chars[chars.len() - 2];
    let first = chars[chars.len() - 3];
    is_consonant(first)
        && is_vowel(mid)
        && is_consonant(last)
        && last != 'w'
        && last != 'x'
        && last != 'y'
}

/// Latin layer: surface + Porter stem dual emission.
fn layer_latin(run: &str, out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    out.push(run.to_string());
    let stem = porter_stem(run);
    if !stem.is_empty() && stem != run {
        out.push(stem);
    }
}

// -- Top-level analyzer entry point --------------------------------------------------------

/// The composite analyzer. Walks the pre-passed text under UAX #29 segmentation,

/// Gleaph's `koine` pipeline without a dictionary.
#[derive(Debug, Clone, Copy, Default)]
#[non_exhaustive]
pub struct KoineAnalyzer;

impl KoineAnalyzer {
    /// The analyzer.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Analyzer for KoineAnalyzer {
    fn name(&self) -> String {
        "koine".to_owned()
    }

    fn analyze(&self, text: &str) -> Result<Vec<String>, EvalError> {
        Ok(analyze(text))
    }
}

/// The dispatch loop of Gleaph's `analyze_positioned`, without positions.
pub(crate) fn analyze(text: &str) -> Vec<String> {
    let pre = morph_dict::normalize::prepass(text);
    let mut out = Vec::new();
    let mut run = String::new();
    let mut run_class: Option<ScriptClass> = None;
    let mut prev_segment_end: Option<usize> = None;
    for (start, segment) in pre.split_word_bound_indices() {
        if !segment.chars().any(is_word_char) {
            flush_run(&mut run, &mut run_class, &mut out);
            continue;
        }
        if prev_segment_end != Some(start) {
            flush_run(&mut run, &mut run_class, &mut out);
        }
        for c in segment.chars() {
            let class = classify(c);
            if class == ScriptClass::Other {
                flush_run(&mut run, &mut run_class, &mut out);
                if c.is_alphanumeric() {
                    out.push(c.to_string());
                }
            } else if run_class == Some(class) {
                run.push(c);
            } else {
                flush_run(&mut run, &mut run_class, &mut out);
                run.push(c);
                run_class = Some(class);
            }
        }
        prev_segment_end = Some(start + segment.len());
    }
    flush_run(&mut run, &mut run_class, &mut out);
    out
}

fn flush_run(run: &mut String, run_class: &mut Option<ScriptClass>, out: &mut Vec<String>) {
    if run.is_empty() {
        return;
    }
    match classify_run(run) {
        ScriptClass::Japanese | ScriptClass::HanOnly => emit_bigrams(run, out),
        ScriptClass::Hangul => layer_hangul(run, out),
        ScriptClass::Latin => layer_latin(run, out),
        ScriptClass::Other => out.push(run.clone()),
    }
    run.clear();
    *run_class = None;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digits_and_other_scripts_split_into_characters() {
        assert_eq!(analyze("Running 2019 москва"), ["running", "run", "2", "0", "1", "9", "м", "о", "с", "к", "в", "а"]);
    }
}
