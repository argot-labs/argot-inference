//! Retrieval accuracy on your own data: recall@k and MRR@10 with exact search.
//!
//! Both files are JSON lines. Documents: `{"id": "d1", "text": "..."}`.
//! Queries: `{"text": "...", "relevant": ["d1"]}`.
//!
//! Queries get the query prompt; documents are encoded as given, which is how the published
//! model was trained and scored.

use std::collections::HashMap;
use std::time::Instant;

use argot_embed::{Embedder, InputType};
use serde::de::DeserializeOwned;
use serde::Deserialize;

#[derive(Deserialize)]
struct Document {
    id: String,
    text: String,
}

#[derive(Deserialize)]
struct Query {
    text: String,
    relevant: Vec<String>,
}

const KS: [usize; 4] = [1, 5, 10, 30];
const CHUNK: usize = 500;

fn read_lines<T: DeserializeOwned>(path: &str) -> Result<Vec<T>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line).map_err(|e| format!("{path} line {}: {e}", n + 1))
        })
        .collect()
}

fn encode(
    embedder: &Embedder,
    texts: &[&str],
    input_type: InputType,
    label: &str,
) -> Result<Vec<f32>, String> {
    let started = Instant::now();
    let mut out = Vec::with_capacity(texts.len() * embedder.dim());
    for (n, chunk) in texts.chunks(CHUNK).enumerate() {
        for e in embedder
            .embed(chunk, input_type, None)
            .map_err(|e| e.to_string())?
        {
            out.extend(e.vector);
        }
        let done = n * CHUNK + chunk.len();
        eprintln!(
            "  {label}: {done}/{} ({:.1}/s)",
            texts.len(),
            done as f64 / started.elapsed().as_secs_f64()
        );
    }
    Ok(out)
}

/// 1-based position of the best relevant row: one more than the number of rows that beat it.
fn best_rank(scores: &[f32], relevant: &[usize]) -> Option<usize> {
    relevant
        .iter()
        .map(|&r| {
            let ahead = scores
                .iter()
                .enumerate()
                .filter(|&(i, &s)| s > scores[r] || (s == scores[r] && i < r))
                .count();
            ahead + 1
        })
        .min()
}

pub fn run(embedder: &Embedder, docs_path: &str, queries_path: &str) -> Result<(), String> {
    let docs: Vec<Document> = read_lines(docs_path)?;
    let queries: Vec<Query> = read_lines(queries_path)?;
    if docs.is_empty() || queries.is_empty() {
        return Err("need at least one document and one query".into());
    }
    let row: HashMap<&str, usize> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.as_str(), i))
        .collect();
    let relevant = queries
        .iter()
        .map(|q| {
            let rows: Vec<usize> = q
                .relevant
                .iter()
                .filter_map(|id| row.get(id.as_str()).copied())
                .collect();
            if rows.is_empty() {
                Err("a query has no relevant document in the document file".to_string())
            } else {
                Ok(rows)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;

    let doc_texts: Vec<&str> = docs.iter().map(|d| d.text.as_str()).collect();
    let doc_vectors = encode(embedder, &doc_texts, InputType::Raw, "documents")?;
    let query_texts: Vec<&str> = queries.iter().map(|q| q.text.as_str()).collect();
    let query_vectors = encode(embedder, &query_texts, InputType::Query, "queries")?;

    let dim = embedder.dim();
    let mut hits = [0usize; KS.len()];
    let mut reciprocal = 0.0f64;
    let mut scores = vec![0.0f32; docs.len()];
    for (q, rows) in query_vectors.chunks_exact(dim).zip(&relevant) {
        for (score, d) in scores.iter_mut().zip(doc_vectors.chunks_exact(dim)) {
            *score = q.iter().zip(d).map(|(a, b)| a * b).sum();
        }
        let rank = best_rank(&scores, rows).expect("rows is not empty");
        for (hit, k) in hits.iter_mut().zip(KS) {
            *hit += usize::from(rank <= k);
        }
        if rank <= 10 {
            reciprocal += 1.0 / rank as f64;
        }
    }
    let n = queries.len() as f64;
    let recall: Vec<String> = KS
        .iter()
        .zip(hits)
        .map(|(k, h)| format!("recall@{k} {:.4}", h as f64 / n))
        .collect();
    println!(
        "{} queries over {} documents: {}, mrr@10 {:.4}",
        queries.len(),
        docs.len(),
        recall.join(", "),
        reciprocal / n
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_counts_only_rows_that_beat_the_relevant_one() {
        let scores = [0.9, 0.5, 0.7, 0.5];
        assert_eq!(best_rank(&scores, &[0]), Some(1));
        assert_eq!(best_rank(&scores, &[2]), Some(2));
        // equal scores keep file order
        assert_eq!(best_rank(&scores, &[1]), Some(3));
        assert_eq!(best_rank(&scores, &[3]), Some(4));
        assert_eq!(best_rank(&scores, &[3, 2]), Some(2));
        assert_eq!(best_rank(&scores, &[]), None);
    }
}
