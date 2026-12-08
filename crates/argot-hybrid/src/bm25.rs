//! BM25F over three fields: title, section and text.
//!
//! Stopwords are dropped from queries only; documents keep every word, so their lengths stay
//! natural. English words are stemmed (Snowball English); words in other scripts are kept whole.

use std::collections::{HashMap, HashSet};

use rust_stemmers::{Algorithm, Stemmer};

/// title, section, text
pub const FIELDS: usize = 3;

/// Words that match most passages and say little about any of them. Removed from queries.
pub const ENGLISH_STOPWORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "doing", "how", "what", "when", "where", "which", "who", "whom", "why", "can", "could",
    "should", "would", "will", "shall", "may", "might", "must", "i", "my", "me", "mine", "we",
    "our", "ours", "you", "your", "yours", "he", "she", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "to", "of", "in", "on", "for", "from", "with", "at", "by",
    "and", "or", "but", "if", "as", "about", "into", "than", "then", "so", "there", "here", "have",
    "has", "had", "having", "get", "got", "am", "any", "some", "also", "just", "very", "please",
    "tell", "know", "want", "need", "s", "t",
];

/// Splits, lower-cases and stems text the same way for documents and queries.
pub struct Analyzer {
    stemmer: Stemmer,
    stopwords: HashSet<String>,
}

fn token_char(c: char) -> bool {
    // letters and digits, plus combining marks and the Indic blocks, whose vowel signs are not
    // "alphanumeric" but belong inside the word
    c.is_alphanumeric()
        || ('\u{0300}'..='\u{036F}').contains(&c)
        || ('\u{0900}'..='\u{0DFF}').contains(&c)
}

impl Analyzer {
    /// `stopwords`: drop [ENGLISH_STOPWORDS] from queries.
    pub fn new(stopwords: bool) -> Self {
        let stopwords = if stopwords {
            ENGLISH_STOPWORDS.iter().map(|w| w.to_string()).collect()
        } else {
            HashSet::new()
        };
        Self {
            stemmer: Stemmer::create(Algorithm::English),
            stopwords,
        }
    }

    fn stem(&self, word: &str) -> String {
        if word.chars().all(|c| c.is_ascii_alphabetic()) {
            self.stemmer.stem(word).into_owned()
        } else {
            word.to_string()
        }
    }

    /// Every token of a document field, stemmed.
    pub fn tokens(&self, text: &str) -> Vec<String> {
        text.split(|c: char| !token_char(c))
            .filter(|w| !w.is_empty())
            .map(|w| self.stem(&w.to_lowercase()))
            .collect()
    }

    /// The distinct terms of a query, stopwords removed (unless that would leave nothing).
    pub fn query_terms(&self, text: &str) -> Vec<String> {
        let words: Vec<String> = text
            .split(|c: char| !token_char(c))
            .filter(|w| !w.is_empty())
            .map(str::to_lowercase)
            .collect();
        let kept: Vec<&String> = words
            .iter()
            .filter(|w| !self.stopwords.contains(w.as_str()))
            .collect();
        let chosen: Vec<&String> = if kept.is_empty() {
            words.iter().collect()
        } else {
            kept
        };
        let mut seen = HashSet::new();
        chosen
            .into_iter()
            .map(|w| self.stem(w))
            .filter(|t| seen.insert(t.clone()))
            .collect()
    }
}

/// BM25 settings. `weights` are for title, section and text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub k1: f32,
    pub b: f32,
    pub weights: [f32; FIELDS],
}

impl Default for Params {
    fn default() -> Self {
        Self {
            k1: 1.2,
            b: 0.75,
            weights: [1.0, 1.0, 1.0],
        }
    }
}

struct Posting {
    doc: u32,
    tf: [u16; FIELDS],
}

/// An in-memory inverted index.
pub struct Index {
    postings: HashMap<String, Vec<Posting>>,
    lengths: Vec<[u32; FIELDS]>,
    average: [f32; FIELDS],
}

impl Index {
    /// Index documents given as `[title, section, text]`; missing fields are empty strings.
    pub fn build<'a>(
        docs: impl IntoIterator<Item = [&'a str; FIELDS]>,
        analyzer: &Analyzer,
    ) -> Self {
        let mut postings: HashMap<String, Vec<Posting>> = HashMap::new();
        let mut lengths = Vec::new();
        for (doc, fields) in docs.into_iter().enumerate() {
            let mut counts: HashMap<String, [u16; FIELDS]> = HashMap::new();
            let mut length = [0u32; FIELDS];
            for (f, text) in fields.iter().enumerate() {
                for token in analyzer.tokens(text) {
                    length[f] += 1;
                    let tf = counts.entry(token).or_insert([0; FIELDS]);
                    tf[f] = tf[f].saturating_add(1);
                }
            }
            for (term, tf) in counts {
                postings.entry(term).or_default().push(Posting {
                    doc: doc as u32,
                    tf,
                });
            }
            lengths.push(length);
        }
        let n = lengths.len().max(1) as f32;
        let mut average = [0f32; FIELDS];
        for (f, avg) in average.iter_mut().enumerate() {
            *avg = lengths.iter().map(|l| l[f] as f32).sum::<f32>() / n;
        }
        Self {
            postings,
            lengths,
            average,
        }
    }

    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// The best `k` documents for the query terms, best first, as (row, score).
    pub fn search(&self, terms: &[String], params: &Params, k: usize) -> Vec<(u32, f32)> {
        let n = self.len() as f32;
        let mut scores: HashMap<u32, f32> = HashMap::new();
        for term in terms {
            let Some(list) = self.postings.get(term) else {
                continue;
            };
            let df = list.len() as f32;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for p in list {
                let length = &self.lengths[p.doc as usize];
                let mut tf = 0f32;
                for f in 0..FIELDS {
                    if p.tf[f] == 0 || params.weights[f] == 0.0 {
                        continue;
                    }
                    let norm = if self.average[f] > 0.0 {
                        1.0 - params.b + params.b * length[f] as f32 / self.average[f]
                    } else {
                        1.0
                    };
                    tf += params.weights[f] * p.tf[f] as f32 / norm;
                }
                if tf > 0.0 {
                    *scores.entry(p.doc).or_insert(0.0) +=
                        idf * tf * (params.k1 + 1.0) / (tf + params.k1);
                }
            }
        }
        let mut hits: Vec<(u32, f32)> = scores.into_iter().collect();
        top(&mut hits, k);
        hits
    }
}

/// Keep the best `k` (score descending, then row ascending), sorted.
pub fn top(hits: &mut Vec<(u32, f32)>, k: usize) {
    let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if hits.len() > k && k > 0 {
        hits.select_nth_unstable_by(k - 1, order);
        hits.truncate(k);
    }
    hits.sort_by(order);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queries_drop_stopwords_and_stem() {
        let a = Analyzer::new(true);
        assert_eq!(
            a.query_terms("How do I block my lost cards?"),
            ["block", "lost", "card"]
        );
        // nothing but stopwords: keep them rather than search for nothing
        assert_eq!(a.query_terms("what is it"), ["what", "is", "it"]);
        assert_eq!(Analyzer::new(false).query_terms("the fee"), ["the", "fee"]);
    }

    #[test]
    fn devanagari_words_stay_whole() {
        let a = Analyzer::new(true);
        assert_eq!(a.tokens("क्रेडिट कार्ड fees"), ["क्रेडिट", "कार्ड", "fee"]);
    }

    #[test]
    fn field_weights_change_the_order() {
        let a = Analyzer::new(true);
        let docs = [
            ["Annual fee", "Cards", "charged once a year"],
            [
                "Cards",
                "Overview",
                "the annual fee and other fees are listed below",
            ],
        ];
        let index = Index::build(docs, &a);
        let q = a.query_terms("annual fee");
        let title_heavy = Params {
            weights: [3.0, 1.0, 1.0],
            ..Params::default()
        };
        let text_only = Params {
            weights: [0.0, 0.0, 1.0],
            ..Params::default()
        };
        assert_eq!(index.search(&q, &title_heavy, 2)[0].0, 0);
        assert_eq!(index.search(&q, &text_only, 2)[0].0, 1);
        assert!(index
            .search(&a.query_terms("mortgage"), &Params::default(), 5)
            .is_empty());
    }
}
