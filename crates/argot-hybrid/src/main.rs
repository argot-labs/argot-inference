//! argot-hybrid: measure, tune and try hybrid search (BM25 + dense) on your own documents.

use std::collections::HashMap;
use std::io::BufRead;
use std::process::ExitCode;
use std::time::Instant;

use argot_embed::{Config, Embedder, InputType};
use argot_hybrid::bm25::{Analyzer, Index, Params};
use argot_hybrid::data::{read_lines, Doc, Query};
use argot_hybrid::dense::{self, Vectors};
use argot_hybrid::fusion::{fuse, Fusion, Method, Norm};
use argot_hybrid::metrics::{paired_interval, rank_all, rank_in, summarise, MISS};
use argot_hybrid::tune::{cross_validate, folds, grid, rank_matrix, Objective, Setting};

const USAGE: &str = "\
argot-hybrid <command> [options]

commands
  eval     recall@k of dense, BM25 and hybrid search with fixed settings
  tune     choose BM25 and fusion settings on your labelled queries (grouped cross-validation)
  search   read queries from stdin, one per line; write the best documents as JSON lines

files (JSON lines)
  --docs FILE           {\"id\", \"text\", \"title\"?, \"section\"?}; the model reads
                        \"title — section | text\", BM25 reads the three fields
  --queries FILE        eval, tune: {\"text\", \"relevant\": [ids], \"group\"?, \"tags\"?}
  --doc-vectors FILE    raw little-endian f32 vectors for --docs, in file order: read if the file
                        exists, otherwise encoded with the model and written there
  --query-vectors FILE  the same for --queries

model (only needed to encode)
  --model-dir DIR [ARGOT_MODEL_DIR]   --threads N [ARGOT_THREADS]   --sessions N [ARGOT_SESSIONS]

search settings (defaults measured on the artha-embed benchmark)
  --fusion score|rrf    default score
  --dense-weight X      score fusion: weight of the dense score, default 0.6
  --norm z|minmax       score fusion: default z
  --rrf-k K             rrf: default 60
  --lexical-weight X    rrf: weight of the BM25 list, default 1
  --dense-depth N       dense hits fused, default 200
  --lexical-depth N     BM25 hits fused, default 200
  --field-weights T,S,X BM25 weights of title, section and text, default 1,1,1
  --no-stopwords        keep English stopwords in BM25 queries

tune
  --folds N             default 5
  --objective M         r@K or mrr@10, default r@10
  --seed N              default 7
  --ranks-out FILE      write each query's rank (dense, hybrid out-of-fold) as JSON lines

search
  --k N                 results per query, default 10

ONNX Runtime is loaded from ORT_DYLIB_PATH.";

struct Args(Vec<String>);

impl Args {
    fn flag(&mut self, name: &str) -> bool {
        let before = self.0.len();
        self.0.retain(|a| a != name);
        self.0.len() != before
    }

    fn value(&mut self, name: &str, env: Option<&str>) -> Result<Option<String>, String> {
        if let Some(i) = self.0.iter().position(|a| a == name) {
            if i + 1 >= self.0.len() {
                return Err(format!("{name} needs a value"));
            }
            let v = self.0.remove(i + 1);
            self.0.remove(i);
            return Ok(Some(v));
        }
        Ok(env
            .and_then(|e| std::env::var(e).ok())
            .filter(|v| !v.is_empty()))
    }

    fn number<T: std::str::FromStr>(
        &mut self,
        name: &str,
        env: Option<&str>,
    ) -> Result<Option<T>, String> {
        self.value(name, env)?
            .map(|v| v.parse().map_err(|_| format!("{name}: not a number: {v}")))
            .transpose()
    }
}

/// The model, loaded the first time something has to be encoded.
struct Model {
    config: Option<Config>,
    embedder: Option<Embedder>,
}

impl Model {
    fn get(&mut self) -> Result<&Embedder, String> {
        if self.embedder.is_none() {
            let config = self
                .config
                .as_ref()
                .ok_or("vectors have to be encoded: set --model-dir or ARGOT_MODEL_DIR")?;
            let started = Instant::now();
            let e = Embedder::load(config).map_err(|e| e.to_string())?;
            eprintln!(
                "[argot-hybrid] model loaded in {:.1} s",
                started.elapsed().as_secs_f64()
            );
            self.embedder = Some(e);
        }
        Ok(self.embedder.as_ref().expect("loaded"))
    }
}

fn encode(
    model: &mut Model,
    texts: &[String],
    input_type: InputType,
    label: &str,
) -> Result<Vectors, String> {
    let embedder = model.get()?;
    let started = Instant::now();
    let mut data = Vec::with_capacity(texts.len() * embedder.dim());
    for (n, chunk) in texts.chunks(256).enumerate() {
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        for e in embedder
            .embed(&refs, input_type, None)
            .map_err(|e| e.to_string())?
        {
            data.extend(e.vector);
        }
        let done = n * 256 + chunk.len();
        eprintln!(
            "  {label}: {done}/{} ({:.1}/s)",
            texts.len(),
            done as f64 / started.elapsed().as_secs_f64()
        );
    }
    Ok(Vectors::new(embedder.dim(), data))
}

fn vectors(
    model: &mut Model,
    path: Option<&str>,
    texts: &[String],
    input_type: InputType,
    label: &str,
) -> Result<Vectors, String> {
    if let Some(p) = path {
        if std::path::Path::new(p).exists() {
            let v = Vectors::read(p, texts.len())?;
            eprintln!(
                "[argot-hybrid] {label}: {} vectors of {} from {p}",
                v.rows(),
                v.dim
            );
            return Ok(v);
        }
    }
    let v = encode(model, texts, input_type, label)?;
    if let Some(p) = path {
        v.write(p)?;
        eprintln!("[argot-hybrid] {label}: wrote {p}");
    }
    Ok(v)
}

fn parse_weights(s: &str) -> Result<[f32; 3], String> {
    let parts: Vec<f32> = s
        .split(',')
        .map(|x| {
            x.trim()
                .parse::<f32>()
                .map_err(|_| format!("--field-weights: not a number: {x}"))
        })
        .collect::<Result<_, _>>()?;
    match parts.as_slice() {
        [t, s, x] if parts.iter().all(|w| *w >= 0.0) => Ok([*t, *s, *x]),
        _ => Err("--field-weights: three non-negative numbers, title,section,text".into()),
    }
}

struct Labelled {
    queries: Vec<Query>,
    relevant: Vec<Vec<u32>>,
}

fn labelled(docs: &[Doc], path: &str) -> Result<Labelled, String> {
    let queries: Vec<Query> = read_lines(path)?;
    let row: HashMap<&str, u32> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (d.id.as_str(), i as u32))
        .collect();
    let relevant = queries
        .iter()
        .map(|q| {
            let rows: Vec<u32> = q
                .relevant
                .iter()
                .filter_map(|id| row.get(id.as_str()).copied())
                .collect();
            if rows.is_empty() {
                Err(format!(
                    "query {:?} has no relevant document in --docs",
                    q.text
                ))
            } else {
                Ok(rows)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    if queries.is_empty() {
        return Err(format!("{path}: no queries"));
    }
    Ok(Labelled { queries, relevant })
}

fn by_tag(queries: &[Query], columns: &[(&str, &[usize])]) {
    let mut tags: Vec<&str> = queries
        .iter()
        .flat_map(|q| q.tags.iter().map(String::as_str))
        .collect();
    tags.sort_unstable();
    tags.dedup();
    if tags.is_empty() {
        return;
    }
    println!("\nrecall@10 by tag");
    print!("  {:<16}{:>6}", "tag", "n");
    for (name, _) in columns {
        print!("{name:>16}");
    }
    println!();
    for tag in tags {
        let rows: Vec<usize> = (0..queries.len())
            .filter(|&i| queries[i].tags.iter().any(|t| t == tag))
            .collect();
        print!("  {tag:<16}{:>6}", rows.len());
        for (_, ranks) in columns {
            let hit = rows.iter().filter(|&&i| ranks[i] <= 10).count() as f64 / rows.len() as f64;
            print!("{hit:>16.3}");
        }
        println!();
    }
}

fn groups_of(queries: &[Query]) -> (Vec<String>, Vec<Vec<usize>>) {
    let names: Vec<String> = queries
        .iter()
        .enumerate()
        .map(|(i, q)| q.group.clone().unwrap_or_else(|| format!("#{i}")))
        .collect();
    let mut index: HashMap<&str, usize> = HashMap::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    for (i, g) in names.iter().enumerate() {
        let slot = *index.entry(g.as_str()).or_insert_with(|| {
            members.push(Vec::new());
            members.len() - 1
        });
        members[slot].push(i);
    }
    (names, members)
}

fn interval_line(label: &str, a: &[usize], b: &[usize], groups: &[Vec<usize>]) {
    print!("  {label}:");
    for k in [1usize, 3, 10] {
        let (m, lo, hi) = paired_interval(a, b, groups, |r| f64::from(u8::from(r <= k)), 2000, 11);
        print!(
            "  r@{k} {:+.1} ({:+.1} to {:+.1})",
            100.0 * m,
            100.0 * lo,
            100.0 * hi
        );
    }
    println!("  points, 95 % interval over groups");
}

fn run() -> Result<(), String> {
    let mut args = Args(std::env::args().skip(1).collect());
    if args.0.is_empty() || args.flag("--help") || args.flag("-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let command = args.0.remove(0);
    if !["eval", "tune", "search"].contains(&command.as_str()) {
        return Err(format!("unknown command: {command}\n\n{USAGE}"));
    }

    let config = match args.value("--model-dir", Some("ARGOT_MODEL_DIR"))? {
        Some(dir) => {
            let mut c = Config::new(dir);
            if let Some(n) = args.number("--threads", Some("ARGOT_THREADS"))? {
                c.threads = n;
            }
            if let Some(n) = args.number("--sessions", Some("ARGOT_SESSIONS"))? {
                c.sessions = n;
            }
            Some(c)
        }
        None => None,
    };
    let mut model = Model {
        config,
        embedder: None,
    };

    let docs_path = args.value("--docs", None)?.ok_or("--docs is needed")?;
    let queries_path = args.value("--queries", None)?;
    let doc_vectors = args.value("--doc-vectors", None)?;
    let query_vectors = args.value("--query-vectors", None)?;

    let mut fusion = Fusion::default();
    if let Some(d) = args.number("--dense-depth", None)? {
        fusion.dense_depth = d;
    }
    if let Some(d) = args.number("--lexical-depth", None)? {
        fusion.lexical_depth = d;
    }
    let method = args
        .value("--fusion", None)?
        .unwrap_or_else(|| "score".into());
    let dense_weight = args.number("--dense-weight", None)?.unwrap_or(0.6f32);
    let norm = match args.value("--norm", None)?.as_deref() {
        None | Some("z") => Norm::Z,
        Some("minmax") => Norm::MinMax,
        Some(o) => return Err(format!("--norm: z or minmax, not {o}")),
    };
    let rrf_k = args.number("--rrf-k", None)?.unwrap_or(60f32);
    let lexical_weight = args.number("--lexical-weight", None)?.unwrap_or(1f32);
    fusion.method = match method.as_str() {
        "score" if (0.0..=1.0).contains(&dense_weight) => Method::Score { dense_weight, norm },
        "score" => return Err("--dense-weight: between 0 and 1".into()),
        "rrf" => Method::Rrf {
            k: rrf_k,
            lexical_weight,
        },
        o => return Err(format!("--fusion: score or rrf, not {o}")),
    };
    let weights = match args.value("--field-weights", None)? {
        Some(s) => parse_weights(&s)?,
        None => Params::default().weights,
    };
    let stopwords = !args.flag("--no-stopwords");
    let folds_n = args.number("--folds", None)?.unwrap_or(5usize);
    let objective = Objective::parse(
        &args
            .value("--objective", None)?
            .unwrap_or_else(|| "r@10".into()),
    )?;
    let seed = args.number("--seed", None)?.unwrap_or(7u64);
    let ranks_out = args.value("--ranks-out", None)?;
    let k = args.number("--k", None)?.unwrap_or(10usize);
    if !args.0.is_empty() {
        return Err(format!("unknown arguments: {}", args.0.join(" ")));
    }
    if folds_n < 2 {
        return Err("--folds: at least 2".into());
    }

    let docs: Vec<Doc> = read_lines(&docs_path)?;
    if docs.is_empty() {
        return Err(format!("{docs_path}: no documents"));
    }
    let started = Instant::now();
    let index = Index::build(docs.iter().map(Doc::fields), &Analyzer::new(false));
    eprintln!(
        "[argot-hybrid] BM25 index of {} documents in {:.1} s",
        index.len(),
        started.elapsed().as_secs_f64()
    );
    let dense_texts: Vec<String> = docs.iter().map(Doc::dense_text).collect();
    let doc_vecs = vectors(
        &mut model,
        doc_vectors.as_deref(),
        &dense_texts,
        InputType::Document,
        "documents",
    )?;
    let params = Params {
        weights,
        ..Params::default()
    };
    let analyzer = Analyzer::new(stopwords);

    if command == "search" {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let q = encode(
                &mut model,
                std::slice::from_ref(&line),
                InputType::Query,
                "query",
            )?;
            let d = dense::search(&doc_vecs, q.row(0), fusion.dense_depth);
            let l = index.search(&analyzer.query_terms(&line), &params, fusion.lexical_depth);
            let results: Vec<serde_json::Value> = fuse(&d, &l, &fusion)
                .into_iter()
                .take(k)
                .map(
                    |(row, score)| serde_json::json!({"id": docs[row as usize].id, "score": score}),
                )
                .collect();
            println!("{}", serde_json::json!({"query": line, "results": results}));
        }
        return Ok(());
    }

    let queries_path = queries_path.ok_or_else(|| format!("{command} needs --queries"))?;
    let set = labelled(&docs, &queries_path)?;
    let texts: Vec<String> = set.queries.iter().map(|q| q.text.clone()).collect();
    let q_vecs = vectors(
        &mut model,
        query_vectors.as_deref(),
        &texts,
        InputType::Query,
        "queries",
    )?;
    if q_vecs.dim != doc_vecs.dim {
        return Err(format!(
            "query vectors have {} values, document vectors {}",
            q_vecs.dim, doc_vecs.dim
        ));
    }
    let n = set.queries.len();
    let depth = fusion.dense_depth.max(200);
    let mut dense_rank = Vec::with_capacity(n);
    let mut dense_lists = Vec::with_capacity(n);
    for (q, rel) in set.relevant.iter().enumerate() {
        let scores = doc_vecs.scores(q_vecs.row(q));
        dense_rank.push(rank_all(&scores, rel));
        let mut hits: Vec<(u32, f32)> = scores
            .into_iter()
            .enumerate()
            .map(|(i, s)| (i as u32, s))
            .collect();
        argot_hybrid::bm25::top(&mut hits, depth);
        dense_lists.push(hits);
    }
    let (group_names, groups) = groups_of(&set.queries);
    println!(
        "{} queries ({} groups) over {} documents",
        n,
        groups.len(),
        docs.len()
    );
    println!("  {:<34}{}", "dense", summarise(&dense_rank));

    if command == "eval" {
        let lex_rank: Vec<usize> = (0..n)
            .map(|q| {
                rank_in(
                    &index.search(&analyzer.query_terms(&texts[q]), &params, 1000),
                    &set.relevant[q],
                )
            })
            .collect();
        let started = Instant::now();
        let hybrid_rank: Vec<usize> = (0..n)
            .map(|q| {
                let l = index.search(
                    &analyzer.query_terms(&texts[q]),
                    &params,
                    fusion.lexical_depth,
                );
                rank_in(&fuse(&dense_lists[q], &l, &fusion), &set.relevant[q])
            })
            .collect();
        let ms = started.elapsed().as_secs_f64() * 1000.0 / n as f64;
        println!("  {:<34}{}", "bm25 (top 1000)", summarise(&lex_rank));
        println!("  {:<34}{}", "hybrid", summarise(&hybrid_rank));
        println!(
            "  settings: {}",
            Setting {
                stopwords,
                weights,
                fusion
            }
        );
        println!(
            "  BM25 + fusion: {ms:.2} ms per query on this machine (dense search not included)"
        );
        interval_line("hybrid minus dense", &hybrid_rank, &dense_rank, &groups);
        by_tag(
            &set.queries,
            &[
                ("dense", &dense_rank),
                ("bm25", &lex_rank),
                ("hybrid", &hybrid_rank),
            ],
        );
        return Ok(());
    }

    // tune
    let settings = grid(200, 200);
    let started = Instant::now();
    let ranks = rank_matrix(&settings, &dense_lists, &texts, &set.relevant, &index);
    eprintln!(
        "[argot-hybrid] scored {} settings in {:.1} s",
        settings.len(),
        started.elapsed().as_secs_f64()
    );
    let default_pos = settings
        .iter()
        .position(|s| {
            *s == Setting {
                stopwords: true,
                weights: Params::default().weights,
                fusion: Fusion::default(),
            }
        })
        .expect("the default setting is in the grid");
    let fold = folds(&group_names, folds_n, seed);
    let tuned = cross_validate(&ranks, &fold, folds_n, objective);
    println!(
        "  {:<34}{}",
        "hybrid, default settings",
        summarise(&ranks[default_pos])
    );
    println!(
        "  {:<34}{}",
        "hybrid, tuned (out of fold)",
        summarise(&tuned.out_of_fold)
    );
    interval_line(
        "default minus dense",
        &ranks[default_pos],
        &dense_rank,
        &groups,
    );
    interval_line(
        "tuned minus dense",
        &tuned.out_of_fold,
        &dense_rank,
        &groups,
    );
    println!("\nchosen per fold ({folds_n} folds, groups kept whole, objective {objective:?}):");
    for (f, s) in tuned.per_fold.iter().enumerate() {
        println!("  fold {f}: {}", settings[*s]);
    }
    println!("\nuse (chosen on all queries): {}", settings[tuned.chosen]);
    by_tag(
        &set.queries,
        &[
            ("dense", &dense_rank),
            ("default", &ranks[default_pos]),
            ("tuned", &tuned.out_of_fold),
        ],
    );
    if let Some(path) = ranks_out {
        let mut out = String::new();
        for q in 0..n {
            let r = |x: usize| {
                if x == MISS {
                    serde_json::Value::Null
                } else {
                    x.into()
                }
            };
            out += &serde_json::json!({"query": q, "dense": r(dense_rank[q]), "default": r(ranks[default_pos][q]), "tuned": r(tuned.out_of_fold[q])}).to_string();
            out.push('\n');
        }
        std::fs::write(&path, out).map_err(|e| format!("{path}: {e}"))?;
        eprintln!("[argot-hybrid] wrote {path}");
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
