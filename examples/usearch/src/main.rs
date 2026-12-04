//! Embed documents with `argot-embed`, index them with USearch, answer queries.
//!
//!   argot-usearch-example <model dir> <docs.jsonl> <queries.jsonl>
//!
//! Documents: `{"id": "...", "text": "..."}`. Queries: `{"text": "...", "relevant": ["id"]}`.
//! `relevant` is optional. With it, recall@10 is reported for the approximate index and for an
//! exact scan of the same vectors, which shows what the approximation costs on your data.
//!
//! Settings: `ARGOT_THREADS`, `ARGOT_SESSIONS`, and `EXPANSION_SEARCH` (higher finds more of the
//! true neighbours and takes longer; default 256).

use std::process::ExitCode;

use argot_embed::{Config, Embedder, InputType};
use serde::de::DeserializeOwned;
use serde::Deserialize;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

#[derive(Deserialize)]
struct Document {
    id: String,
    text: String,
}

#[derive(Deserialize)]
struct Query {
    text: String,
    #[serde(default)]
    relevant: Vec<String>,
}

const K: usize = 10;
/// USearch's own default is 64, which cost 1.2 points of recall@10 on this model's benchmark.
const EXPANSION_SEARCH: usize = 256;
/// Documents embedded between progress lines.
const CHUNK: usize = 256;

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn read<T: DeserializeOwned>(path: &str) -> Result<Vec<T>, String> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("{path}: {e}"))?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).map_err(|e| format!("{path}: {e}")))
        .collect()
}

fn setting(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, docs_path, queries_path] = args.as_slice() else {
        return Err("usage: argot-usearch-example <model dir> <docs.jsonl> <queries.jsonl>".into());
    };
    let docs: Vec<Document> = read(docs_path)?;
    let queries: Vec<Query> = read(queries_path)?;

    let mut config = Config::new(model);
    if let Some(n) = setting("ARGOT_THREADS") {
        config.threads = n;
    }
    if let Some(n) = setting("ARGOT_SESSIONS") {
        config.sessions = n;
    }
    let embedder = Embedder::load(&config).map_err(text)?;

    let index = Index::new(&IndexOptions {
        dimensions: embedder.dim(),
        metric: MetricKind::Cos,
        // I8 halves the index but costs recall; see this example's README
        quantization: ScalarKind::F32,
        ..Default::default()
    })
    .map_err(text)?;
    index.reserve(docs.len()).map_err(text)?;
    index.change_expansion_search(setting("EXPANSION_SEARCH").unwrap_or(EXPANSION_SEARCH));

    // documents are encoded as they are
    for (c, chunk) in docs.chunks(CHUNK).enumerate() {
        let texts: Vec<&str> = chunk.iter().map(|d| d.text.as_str()).collect();
        let vectors = embedder
            .embed(&texts, InputType::Document, None)
            .map_err(text)?;
        for (i, e) in vectors.iter().enumerate() {
            index.add((c * CHUNK + i) as u64, &e.vector).map_err(text)?;
        }
        eprintln!("indexed {}/{}", c * CHUNK + chunk.len(), docs.len());
    }

    // queries take the query prompt
    let (mut judged, mut found_by_index, mut found_by_scan) = (0usize, 0usize, 0usize);
    for query in &queries {
        let vector = embedder
            .embed(&[query.text.as_str()], InputType::Query, None)
            .map_err(text)?
            .remove(0)
            .vector;
        let matches = index.search(&vector, K).map_err(text)?;
        if queries.len() <= 20 {
            println!("{}", query.text);
            for (&key, distance) in matches.keys.iter().zip(&matches.distances).take(3) {
                println!("    {:.3}  {}", 1.0 - distance, docs[key as usize].id);
            }
        }
        if !query.relevant.is_empty() {
            let hit = |keys: &[u64]| {
                keys.iter()
                    .any(|&k| query.relevant.contains(&docs[k as usize].id))
            };
            judged += 1;
            found_by_index += usize::from(hit(&matches.keys));
            let scan = index.exact_search(&vector, K).map_err(text)?;
            found_by_scan += usize::from(hit(&scan.keys));
        }
    }
    if judged > 0 {
        println!(
            "recall@{K} over {judged} queries and {} documents: index {:.4}, exact scan {:.4}",
            docs.len(),
            found_by_index as f64 / judged as f64,
            found_by_scan as f64 / judged as f64
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
