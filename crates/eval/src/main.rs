//! `concorde-eval`: evaluate the reference engine on BEIR-layout datasets.
//!
//! ```text
//! concorde-eval [--split test] [--scoring tf-sum,bm25,rank-bm25] [--k1 1.2] [--b 0.75]
//!               [--analyzer simple,words+snowball,ipadic-lemma,...] [--ipadic DIR]
//!               [--language CODE]
//!               [--passes 1] [--json report.json] [--trec DIR]
//!               [--expand exact,fuzzy,prefix] [--perturb none,typo,truncate] DATASET_DIR...
//! ```
//!
//! Prints a Markdown report; `--json` also writes the full report as JSON, and `--trec DIR`
//! writes each run's top 100 per query as `DIR/<dataset>.<retriever>.trec` (`/` in the
//! retriever's name becomes `_`), for fusing BM25
//! with other runs (a dense retriever's) outside this tool. Each dataset is
//! evaluated once per analyzer and scoring. Analyzers:
//!
//! - `simple` (the default): dependency-free words and CJK bigrams;
//! - `ipadic-lemma`, `ipadic-surface`, `ipadic-lemma+surface`: Gleaph's dictionary analysis over
//!   the compiled mecab-ipadic in `--ipadic DIR` (`MORPH_DICT_IPADIC` when the flag is absent),
//!   emitting lemmas, surfaces or both; a `+bigram` suffix adds the CJK bigrams as their own
//!   terms;
//! - `words` and its modifiers: UAX #29 words in every script, numbers whole, CJK bigrams and
//!   grapheme bigrams for Thai, Lao, Khmer and Myanmar. `+snowball` stems with the dataset
//!   language's Snowball stemmer (Indonesian from `concorde-stem`; Polish, Czech, Ukrainian,
//!   Serbian and the others `rust-stemmers` lacks from Snowball 3.2), emitting the stem only, `+dual` the surface and the stem as
//!   the same kind of term, `+surface` the surface as a term of its own; `+snowball3` takes every
//!   stemmer from Snowball 3.2, to compare with `rust-stemmers`' older ones; `+trunc4`, `+trunc5`
//!   and `+trunc6` instead cut every word to its first 4, 5 or 6 characters, a probe of what a
//!   stemmer could win for a language without one; `+lemma` looks each word up in the
//!   dataset language's lemma table `{code}.tsv` (form, tab, lemma; simplemma's) in `--lemmas
//!   DIR` (`CONCORDE_LEMMAS`), keeping a word it lacks, `+lemma4` cutting such a word to 4
//!   characters; Bulgarian's `+snowball` is Lucene's light stemmer, Hebrew's `+snowball`
//!   `concorde-stem`'s light stemmer of proclitics and plurals (Gleaph's `LANGUAGE hebrew`); `+fold` drops
//!   diacritics, `+stop` the language's Snowball stop list (`+weakstop` keeps it in documents and
//!   leaves it out of a query beside other words, under `segment` scoring), `+elision` the elided article in
//!   front of a French or Italian word (`l'homme` → `homme`, as Lucene does), `+hangul` cuts Hangul into syllable bigrams.
//!   `+kodic` analyzes Hangul words with the compiled mecab-ko-dic in `--kodic DIR`
//!   (`MORPH_DICT_KODIC` when the flag is absent) under Gleaph's Korean profile; `+kodic+bigram`
//!   adds the syllable bigrams as terms of their own. `+thdic` segments Thai runs with
//!   morph-dict's Thai dictionary in `--thdic DIR` (`MORPH_DICT_THAI` when the flag is absent);
//!   `+thdic+bigram` adds the grapheme bigrams as terms of their own. `+zhdic` segments runs of
//!   ideographs without kana with morph-dict's Chinese dictionary in `--zhdic DIR`
//!   (`MORPH_DICT_CHINESE` when the flag is absent); `+zhdic+bigram` adds the character bigrams.
//!   The language is the suffix of the dataset directory's name (`mldr-de`, `miracl-sw`),
//!   English otherwise; `--language` overrides it.
//!
//! Scorings:
//!
//! - `tf-sum`: Gleaph's current `1 + tf` per matched term;
//! - `bm25`: BM25 with length normalization baked into a byte per posting at index time;
//! - `rank-bm25`: `concorde-rank`'s BM25, normalizing at query time from a norm byte per
//!   document;
//! - `segment`: `concorde-segment` itself (the same BM25 as `rank-bm25`), once per expansion of
//!   `--expand`: `exact` words, `fuzzy` words within their `AUTO` edits, or the last word a
//!   `prefix`.
//!
//! `--perturb` runs each dataset once per perturbation of its queries: `none` as written,
//! `typo` with one edit in one word, `truncate` with the last word cut to half; a perturbed
//! dataset is reported as `<name>+<perturbation>`.

use concorde_eval::{
    Analyzer, Bm25, CjkBigrams, ConcordeIndex, Dataset, Diacritics, Elision, Emission, EvalError,
    Expansion, Forms, Han, Hangul, Language, Lemmas, MorphAnalyzer, Perturbation, RankIndex,
    Report, Retriever, RunConfig, RunReport, ScriptDictionary, SegmentIndex, SimpleAnalyzer,
    Stemming, StopWords, SyllableBigrams, TfSum, Thai, WordAnalyzer, WordOptions, evaluate,
};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: concorde-eval [--split NAME] [--scoring tf-sum,bm25,rank-bm25] [--k1 X] [--b X] [--analyzer simple,words[+fold][+elision][+snowball|+snowball3|+trunc4|+trunc5|+trunc6|+lemma|+lemma4[+dual|+surface]][+stop|+weakstop][+hangul|+kodic[+bigram]][+thdic[+bigram]][+zhdic[+bigram]],ipadic-lemma,ipadic-surface,ipadic-lemma+surface[+bigram]] [--ipadic DIR] [--kodic DIR] [--thdic DIR] [--zhdic DIR] [--lemmas DIR] [--language CODE] [--passes N] [--json PATH] [--trec DIR] [--expand exact,fuzzy,prefix] [--perturb none,typo,truncate] DATASET_DIR...";

/// A scoring named on the command line.
#[derive(Debug, Clone, Copy)]
enum ScoringChoice {
    TfSum,
    Bm25,
    RankBm25,
    Segment,
}

/// An analyzer named on the command line.
#[derive(Debug, Clone, Copy)]
enum AnalyzerChoice {
    Simple,
    Words(WordOptions),
    Ipadic(Emission, CjkBigrams),
}

#[derive(Debug)]
struct Args {
    split: String,
    scorings: Vec<ScoringChoice>,
    analyzers: Vec<AnalyzerChoice>,
    ipadic: Option<PathBuf>,
    kodic: Option<PathBuf>,
    thdic: Option<PathBuf>,
    zhdic: Option<PathBuf>,
    lemmas: Option<PathBuf>,
    language: Option<String>,
    k1: f64,
    b: f64,
    passes: u32,
    json: Option<PathBuf>,
    trec: Option<PathBuf>,
    expansions: Vec<Expansion>,
    perturbations: Vec<Option<Perturbation>>,
    datasets: Vec<PathBuf>,
}

fn parse(mut raw: impl Iterator<Item = String>) -> Result<Args, String> {
    let defaults = Bm25::default();
    let mut args = Args {
        split: "test".to_owned(),
        scorings: vec![
            ScoringChoice::TfSum,
            ScoringChoice::Bm25,
            ScoringChoice::RankBm25,
        ],
        analyzers: vec![AnalyzerChoice::Simple],
        ipadic: std::env::var_os("MORPH_DICT_IPADIC").map(PathBuf::from),
        kodic: std::env::var_os("MORPH_DICT_KODIC").map(PathBuf::from),
        thdic: std::env::var_os("MORPH_DICT_THAI").map(PathBuf::from),
        zhdic: std::env::var_os("MORPH_DICT_CHINESE").map(PathBuf::from),
        lemmas: std::env::var_os("CONCORDE_LEMMAS").map(PathBuf::from),
        language: None,
        k1: defaults.k1(),
        b: defaults.b(),
        passes: 1,
        json: None,
        trec: None,
        expansions: vec![Expansion::Exact],
        perturbations: vec![None],
        datasets: Vec::new(),
    };
    while let Some(arg) = raw.next() {
        let mut value = || raw.next().ok_or_else(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--split" => args.split = value()?,
            "--scoring" => args.scorings = scorings(&value()?)?,
            "--analyzer" => args.analyzers = analyzers(&value()?)?,
            "--ipadic" => args.ipadic = Some(PathBuf::from(value()?)),
            "--kodic" => args.kodic = Some(PathBuf::from(value()?)),
            "--thdic" => args.thdic = Some(PathBuf::from(value()?)),
            "--zhdic" => args.zhdic = Some(PathBuf::from(value()?)),
            "--lemmas" => args.lemmas = Some(PathBuf::from(value()?)),
            "--language" => args.language = Some(value()?),
            "--k1" => args.k1 = number(&value()?)?,
            "--b" => args.b = number(&value()?)?,
            "--passes" => args.passes = number(&value()?)?,
            "--json" => args.json = Some(PathBuf::from(value()?)),
            "--trec" => args.trec = Some(PathBuf::from(value()?)),
            "--expand" => args.expansions = expansions(&value()?)?,
            "--perturb" => args.perturbations = perturbations(&value()?)?,
            "-h" | "--help" => return Err(USAGE.to_owned()),
            flag if flag.starts_with("--") => return Err(format!("unknown flag {flag}\n{USAGE}")),
            _ => args.datasets.push(PathBuf::from(arg)),
        }
    }
    if args.datasets.is_empty() {
        return Err(USAGE.to_owned());
    }
    Ok(args)
}

fn scorings(list: &str) -> Result<Vec<ScoringChoice>, String> {
    list.split(',')
        .map(|name| match name.trim() {
            "tf-sum" => Ok(ScoringChoice::TfSum),
            "bm25" => Ok(ScoringChoice::Bm25),
            "rank-bm25" => Ok(ScoringChoice::RankBm25),
            "segment" => Ok(ScoringChoice::Segment),
            other => Err(format!(
                "unknown scoring {other:?} (tf-sum, bm25, rank-bm25)"
            )),
        })
        .collect()
}

fn expansions(list: &str) -> Result<Vec<Expansion>, String> {
    list.split(',')
        .map(|name| match name.trim() {
            "exact" => Ok(Expansion::Exact),
            "fuzzy" => Ok(Expansion::Fuzzy),
            "prefix" => Ok(Expansion::Prefix),
            other => Err(format!("unknown expansion {other}\n{USAGE}")),
        })
        .collect()
}

fn perturbations(list: &str) -> Result<Vec<Option<Perturbation>>, String> {
    list.split(',')
        .map(|name| match name.trim() {
            "none" => Ok(None),
            "typo" => Ok(Some(Perturbation::Typo)),
            "truncate" => Ok(Some(Perturbation::Truncate)),
            other => Err(format!("unknown perturbation {other}\n{USAGE}")),
        })
        .collect()
}

fn analyzers(list: &str) -> Result<Vec<AnalyzerChoice>, String> {
    list.split(',')
        .map(|name| {
            let name = name.trim();
            if name == "simple" {
                return Ok(AnalyzerChoice::Simple);
            }
            if let Some(rest) = name.strip_prefix("words") {
                return words(rest).map(AnalyzerChoice::Words);
            }
            let unknown = || format!("unknown analyzer {name:?} (simple, words[+modifiers], ipadic-lemma, ipadic-surface, ipadic-lemma+surface, each ipadic one with an optional +bigram)");
            let rest = name.strip_prefix("ipadic-").ok_or_else(unknown)?;
            let (rest, bigrams) = rest
                .strip_suffix("+bigram")
                .map_or((rest, CjkBigrams::Without), |rest| (rest, CjkBigrams::With));
            let emission = match rest {
                "lemma" => Emission::Lemma,
                "surface" => Emission::Surface,
                "lemma+surface" => Emission::LemmaAndSurface,
                _ => return Err(unknown()),
            };
            Ok(AnalyzerChoice::Ipadic(emission, bigrams))
        })
        .collect()
}

/// `words` modifiers: `+fold`, `+snowball` with `+dual` or `+surface`, `+stop` or `+weakstop`, `+elision`, `+hangul` or
/// `+kodic`, `+thdic` and `+zhdic`; a `+bigram` adds bigrams to the dictionary named just before it.
fn words(rest: &str) -> Result<WordOptions, String> {
    let mut options = WordOptions::plain();
    let mut previous = None;
    for modifier in rest.split('+').filter(|m| !m.is_empty()) {
        options = match modifier {
            "fold" => options.with_diacritics(Diacritics::Fold),
            "snowball" => options.with_stemming(Stemming::Snowball),
            "snowball3" => options.with_stemming(Stemming::Snowball3),
            "trunc4" => options.with_stemming(Stemming::Truncate(4)),
            "trunc5" => options.with_stemming(Stemming::Truncate(5)),
            "trunc6" => options.with_stemming(Stemming::Truncate(6)),
            "lemma" => options.with_stemming(Stemming::Lemmas(0)),
            "lemma4" => options.with_stemming(Stemming::Lemmas(4)),
            "dual" => options.with_forms(Forms::SurfaceAndStem),
            "surface" => options.with_forms(Forms::StemAndSurfaceField),
            "stop" => options.with_stop_words(StopWords::Drop),
            "weakstop" => options.with_stop_words(StopWords::Weak),
            "elision" => options.with_elision(Elision::Strip),
            "hangul" => options.with_hangul(Hangul::Bigrams),
            "kodic" => options.with_hangul(Hangul::Dictionary(SyllableBigrams::Without)),
            "thdic" => options.with_thai(Thai::Dictionary(SyllableBigrams::Without)),
            "zhdic" => options.with_han(Han::Dictionary(SyllableBigrams::Without)),
            "bigram" if previous == Some("zhdic") => {
                options.with_han(Han::Dictionary(SyllableBigrams::With))
            }
            "bigram" if previous == Some("thdic") => {
                options.with_thai(Thai::Dictionary(SyllableBigrams::With))
            }
            "bigram" if previous == Some("kodic") => {
                options.with_hangul(Hangul::Dictionary(SyllableBigrams::With))
            }
            other => return Err(format!("unknown words modifier {other:?}")),
        };
        previous = Some(modifier);
    }
    Ok(options)
}

/// The language of a dataset directory: the suffix of `mldr-de`, `miracl-sw`; English for the
/// BEIR sets.
fn language_of(dir: &Path) -> String {
    dir.file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.rsplit_once('-'))
        .map_or_else(|| "en".to_owned(), |(_, code)| code.to_owned())
}

fn number<T: core::str::FromStr>(text: &str) -> Result<T, String> {
    text.parse()
        .map_err(|_| format!("{text:?} is not a number"))
}

/// The dictionaries a run's analyzers read, each opened once.
struct Dictionaries<'a> {
    ipadic: Option<&'a Path>,
    lemmas: Option<&'a Path>,
    kodic: Option<ScriptDictionary>,
    thdic: Option<ScriptDictionary>,
    zhdic: Option<ScriptDictionary>,
}

impl<'a> Dictionaries<'a> {
    fn open(args: &'a Args) -> Result<Self, EvalError> {
        let kodic = open_script(
            args,
            |options| matches!(options.hangul(), Hangul::Dictionary(_)),
            (
                args.kodic.as_deref(),
                "+kodic needs --kodic DIR or MORPH_DICT_KODIC",
            ),
            ScriptDictionary::korean,
        )?;
        let thdic = open_script(
            args,
            |options| matches!(options.thai(), Thai::Dictionary(_)),
            (
                args.thdic.as_deref(),
                "+thdic needs --thdic DIR or MORPH_DICT_THAI",
            ),
            ScriptDictionary::thai,
        )?;
        let zhdic = open_script(
            args,
            |options| matches!(options.han(), Han::Dictionary(_)),
            (
                args.zhdic.as_deref(),
                "+zhdic needs --zhdic DIR or MORPH_DICT_CHINESE",
            ),
            ScriptDictionary::chinese,
        )?;
        Ok(Self {
            ipadic: args.ipadic.as_deref(),
            lemmas: args.lemmas.as_deref(),
            kodic,
            thdic,
            zhdic,
        })
    }
}

/// The script dictionary in `dir` opened by `open` when some `words` analyzer `reads` it;
/// `missing` is the error when no directory names it.
fn open_script(
    args: &Args,
    reads: fn(WordOptions) -> bool,
    (dir, missing): (Option<&Path>, &str),
    open: fn(&Path) -> Result<ScriptDictionary, EvalError>,
) -> Result<Option<ScriptDictionary>, EvalError> {
    let needed = args
        .analyzers
        .iter()
        .any(|choice| matches!(choice, AnalyzerChoice::Words(options) if reads(*options)));
    if !needed {
        return Ok(None);
    }
    let dir = dir.ok_or_else(|| EvalError::Engine(missing.to_owned()))?;
    open(dir).map(Some)
}

fn open(
    choice: AnalyzerChoice,
    dictionaries: &Dictionaries<'_>,
    language: &str,
) -> Result<Box<dyn Analyzer>, EvalError> {
    let ipadic = dictionaries.ipadic;
    Ok(match choice {
        AnalyzerChoice::Simple => Box::new(SimpleAnalyzer::new()),
        AnalyzerChoice::Words(options) => {
            let analyzer = WordAnalyzer::new(Language::new(language), options);
            let analyzer = if matches!(options.stemming(), Stemming::Lemmas(_)) {
                let dir = dictionaries.lemmas.ok_or_else(|| {
                    EvalError::Engine("+lemma needs --lemmas DIR or CONCORDE_LEMMAS".to_owned())
                })?;
                analyzer.with_lemmas(Lemmas::load(&dir.join(format!("{language}.tsv")))?)
            } else {
                analyzer
            };
            let analyzer = match &dictionaries.kodic {
                Some(kodic) => analyzer.with_korean(kodic.clone()),
                None => analyzer,
            };
            let analyzer = match &dictionaries.thdic {
                Some(thdic) => analyzer.with_thai(thdic.clone()),
                None => analyzer,
            };
            Box::new(match &dictionaries.zhdic {
                Some(zhdic) => analyzer.with_chinese(zhdic.clone()),
                None => analyzer,
            })
        }
        AnalyzerChoice::Ipadic(emission, bigrams) => {
            let dir = ipadic.ok_or_else(|| {
                EvalError::Engine(
                    "ipadic analyzers need --ipadic DIR or MORPH_DICT_IPADIC".to_owned(),
                )
            })?;
            Box::new(MorphAnalyzer::open_ipadic(dir, emission, bigrams)?)
        }
    })
}

fn engines<'a>(
    analyzer: &'a dyn Analyzer,
    scoring: ScoringChoice,
    args: &Args,
) -> Result<Vec<Box<dyn Retriever + 'a>>, EvalError> {
    Ok(match scoring {
        ScoringChoice::TfSum => vec![Box::new(ConcordeIndex::new(analyzer, TfSum::new()))],
        ScoringChoice::Bm25 => vec![Box::new(ConcordeIndex::new(
            analyzer,
            Bm25::new(args.k1, args.b),
        ))],
        ScoringChoice::RankBm25 => vec![Box::new(RankIndex::new(analyzer, args.k1, args.b)?)],
        ScoringChoice::Segment => args
            .expansions
            .iter()
            .map(|&expansion| {
                SegmentIndex::new(analyzer, (args.k1, args.b), expansion)
                    .map(|index| -> Box<dyn Retriever + 'a> { Box::new(index) })
            })
            .collect::<Result<_, _>>()?,
    })
}

fn run(args: &Args) -> Result<Report, EvalError> {
    let mut report = Report::new();
    let dictionaries = Dictionaries::open(args)?;
    for dir in &args.datasets {
        let language = args.language.clone().unwrap_or_else(|| language_of(dir));
        let analyzers = args
            .analyzers
            .iter()
            .map(|choice| open(*choice, &dictionaries, &language))
            .collect::<Result<Vec<_>, _>>()?;
        let loaded = Dataset::load_beir(dir, &args.split)?;
        let datasets: Vec<Dataset> = args
            .perturbations
            .iter()
            .map(|perturbation| perturbation.map_or_else(|| loaded.clone(), |p| p.dataset(&loaded)))
            .collect();
        for analyzer in &analyzers {
            for scoring in &args.scorings {
                let engines = engines(analyzer.as_ref(), *scoring, args)?;
                run_each(engines, &datasets, args, &mut report)?;
            }
        }
    }
    Ok(report)
}

/// Evaluates every engine on every dataset into `report`.
fn run_each(
    engines: Vec<Box<dyn Retriever + '_>>,
    datasets: &[Dataset],
    args: &Args,
    report: &mut Report,
) -> Result<(), EvalError> {
    let config = RunConfig::with_passes(args.passes);
    for mut engine in engines {
        for dataset in datasets {
            let run = evaluate(dataset, engine.as_mut(), &config)?;
            write_trec(args.trec.as_deref(), dataset, &run)?;
            report.push(run);
        }
    }
    Ok(())
}

/// Writes `run` as `dir/<dataset>.<retriever>.trec` when `--trec dir` was given.
fn write_trec(dir: Option<&Path>, dataset: &Dataset, run: &RunReport) -> Result<(), EvalError> {
    let Some(dir) = dir else {
        return Ok(());
    };
    // Retriever names hold `/` (`concorde/words/rank-bm25(...)`), which a file name cannot.
    let retriever = run.retriever().replace(['/', ' '], "_");
    let path = dir.join(format!("{}.{retriever}.trec", run.dataset()));
    let io = |source: std::io::Error| EvalError::Io {
        path: path.clone(),
        source,
    };
    std::fs::create_dir_all(dir).map_err(io)?;
    let file = std::fs::File::create(&path).map_err(io)?;
    let mut out = std::io::BufWriter::new(file);
    run.write_trec(dataset, &mut out).map_err(io)?;
    std::io::Write::flush(&mut out).map_err(io)
}

fn main() -> ExitCode {
    let args = match parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    let outcome = run(&args).and_then(|report| {
        if let Some(path) = &args.json {
            std::fs::write(path, report.to_json()?).map_err(|source| EvalError::Io {
                path: path.clone(),
                source,
            })?;
        }
        Ok(report)
    });
    match outcome {
        Ok(report) => {
            print!("{}", report.to_markdown());
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("concorde-eval: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: Dictionaries<'static> = Dictionaries {
        ipadic: None,
        kodic: None,
        thdic: None,
        zhdic: None,
        lemmas: None,
    };

    #[test]
    fn analyzer_names_parse_to_emissions_and_bigrams() {
        let parsed =
            analyzers("simple, ipadic-lemma,ipadic-surface+bigram,ipadic-lemma+surface").unwrap();
        let shown: Vec<String> = parsed.iter().map(|choice| format!("{choice:?}")).collect();
        assert_eq!(
            shown,
            [
                "Simple",
                "Ipadic(Lemma, Without)",
                "Ipadic(Surface, With)",
                "Ipadic(LemmaAndSurface, Without)",
            ]
        );
        assert!(analyzers("ipadic-stem").is_err());
        assert!(analyzers("mecab").is_err());
    }

    #[test]
    fn ipadic_analyzers_need_a_dictionary() {
        let choice = AnalyzerChoice::Ipadic(Emission::Lemma, CjkBigrams::With);
        assert!(matches!(
            open(choice, &NONE, "ja"),
            Err(EvalError::Engine(_))
        ));
        assert_eq!(
            open(AnalyzerChoice::Simple, &NONE, "ja").unwrap().name(),
            "simple"
        );
    }

    #[test]
    fn word_analyzers_parse_and_take_the_dataset_language() {
        let parsed = analyzers("words,words+snowball+surface+hangul").unwrap();
        let names: Vec<String> = parsed
            .iter()
            .map(|choice| open(*choice, &NONE, "de").unwrap().name())
            .collect();
        assert_eq!(names, ["words", "words+snowball+surface+hangul"]);
        assert!(analyzers("words+porter").is_err());
        let probe = analyzers("words+trunc4,words+trunc6+surface").unwrap();
        let probe: Vec<String> = probe
            .iter()
            .map(|choice| open(*choice, &NONE, "pl").unwrap().name())
            .collect();
        assert_eq!(probe, ["words+trunc4", "words+trunc6+surface"]);
        assert!(analyzers("words+bigram").is_err());
        let korean = analyzers("words+kodic+bigram").unwrap();
        assert!(matches!(
            korean.as_slice(),
            [AnalyzerChoice::Words(options)] if matches!(options.hangul(), Hangul::Dictionary(_))
        ));
        let thai = analyzers("words+thdic+bigram,words+thdic").unwrap();
        assert!(matches!(
            thai.as_slice(),
            [AnalyzerChoice::Words(with), AnalyzerChoice::Words(without)]
                if with.thai() == Thai::Dictionary(SyllableBigrams::With)
                    && without.thai() == Thai::Dictionary(SyllableBigrams::Without)
                    && with.hangul() == Hangul::Words
        ));
        let chinese = analyzers("words+zhdic+bigram,words+zhdic").unwrap();
        assert!(matches!(
            chinese.as_slice(),
            [AnalyzerChoice::Words(with), AnalyzerChoice::Words(without)]
                if with.han() == Han::Dictionary(SyllableBigrams::With)
                    && without.han() == Han::Dictionary(SyllableBigrams::Without)
                    && with.thai() == Thai::Bigrams
        ));
        assert_eq!(chinese.len(), 2);
        assert!(analyzers("words+hangul+bigram").is_err());
        assert_eq!(language_of(Path::new("data/mldr-de")), "de");
        assert_eq!(language_of(Path::new("data/scifact")), "en");
    }
}
