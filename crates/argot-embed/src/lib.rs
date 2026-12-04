//! Text embeddings on CPU with ONNX Runtime.
//!
//! ONNX Runtime is loaded at run time from `ORT_DYLIB_PATH` (version 1.32 is the tested one;
//! versions that do not fuse `DequantizeLinear` + `MatMul` are about ten times slower on
//! weight-only int8 models).
//!
//! Each text runs on its own, never in a padded batch: with int8 weights a padded batch changes
//! the vectors slightly and was no faster on two threads. Parallelism comes from running several
//! sessions side by side.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

use ort::execution_providers::CPUExecutionProvider;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::{Tokenizer, TruncationParams};

/// Token limit the published model was trained and evaluated with.
pub const DEFAULT_MAX_TOKENS: usize = 256;

#[derive(Debug, Clone)]
pub struct Config {
    /// Holds `onnx/model.onnx`, `tokenizer.json` and, for queries,
    /// `config_sentence_transformers.json` (the query prompt).
    pub model_dir: PathBuf,
    /// ONNX Runtime threads per session.
    pub threads: usize,
    /// Sessions, which is the number of texts encoded at the same time. Each holds its own copy
    /// of the weights.
    pub sessions: usize,
    pub max_tokens: usize,
    /// ONNX Runtime's memory arena and memory pattern planning.
    pub arena: bool,
}

impl Config {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        // respects container CPU quotas on Linux
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        Config {
            model_dir: model_dir.into(),
            threads: cores.min(8),
            sessions: 1,
            max_tokens: DEFAULT_MAX_TOKENS,
            arena: true,
        }
    }
}

/// What the text is. Only queries get a prompt.
///
/// The published model was trained and scored with a prompt on queries and none on documents.
/// Putting `title: none | text: ` on documents lowers recall@10 from .698 to .679, so no document
/// prompt is applied, whatever the model's config says.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InputType {
    /// The text as given.
    #[default]
    Raw,
    Query,
    /// Encoded as given, like `Raw`.
    Document,
}

#[derive(Debug, Clone)]
pub struct Embedding {
    /// Unit length.
    pub vector: Vec<f32>,
    pub tokens: usize,
}

#[derive(Debug)]
pub enum Error {
    /// The model could not be loaded.
    Load(String),
    /// The caller asked for something that cannot be done.
    Input(String),
    /// Encoding failed.
    Runtime(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Load(m) => write!(f, "cannot load model: {m}"),
            Error::Input(m) => write!(f, "{m}"),
            Error::Runtime(m) => write!(f, "encoding failed: {m}"),
        }
    }
}

impl std::error::Error for Error {}

fn load_err(e: impl fmt::Display) -> Error {
    Error::Load(e.to_string())
}

fn run_err(e: impl fmt::Display) -> Error {
    Error::Runtime(e.to_string())
}

/// A fixed set of sessions; a caller borrows one and it returns on drop, also after a panic.
struct Pool<T> {
    idle: Mutex<Vec<T>>,
    ready: Condvar,
}

struct Lease<'a, T> {
    pool: &'a Pool<T>,
    item: Option<T>,
}

impl<T> Pool<T> {
    fn new(items: Vec<T>) -> Self {
        Pool {
            idle: Mutex::new(items),
            ready: Condvar::new(),
        }
    }

    fn take(&self) -> Lease<'_, T> {
        let mut idle = self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(item) = idle.pop() {
                return Lease {
                    pool: self,
                    item: Some(item),
                };
            }
            idle = self
                .ready
                .wait(idle)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl<T> Drop for Lease<'_, T> {
    fn drop(&mut self) {
        if let Some(item) = self.item.take() {
            self.pool
                .idle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(item);
            self.pool.ready.notify_one();
        }
    }
}

pub struct Embedder {
    sessions: Pool<Session>,
    session_count: usize,
    tokenizer: Tokenizer,
    query_prompt: String,
    dim: usize,
}

impl Embedder {
    pub fn load(config: &Config) -> Result<Self, Error> {
        if config.threads == 0 || config.sessions == 0 || config.max_tokens == 0 {
            return Err(Error::Load(
                "threads, sessions and max_tokens must be at least 1".into(),
            ));
        }
        runtime_present(std::env::var_os("ORT_DYLIB_PATH"))?;
        let model = require(&config.model_dir, "onnx/model.onnx")?;
        let mut tokenizer = Tokenizer::from_file(require(&config.model_dir, "tokenizer.json")?)
            .map_err(load_err)?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: config.max_tokens,
                ..Default::default()
            }))
            .map_err(load_err)?;
        tokenizer.with_padding(None);
        let query_prompt = query_prompt(&config.model_dir)?;

        let mut sessions = Vec::with_capacity(config.sessions);
        for _ in 0..config.sessions {
            let provider = CPUExecutionProvider::default()
                .with_arena_allocator(config.arena)
                .build();
            let session = Session::builder()
                .map_err(load_err)?
                .with_execution_providers([provider])
                .map_err(load_err)?
                .with_memory_pattern(config.arena)
                .map_err(load_err)?
                .with_intra_threads(config.threads)
                .map_err(load_err)?
                .with_inter_threads(1)
                .map_err(load_err)?
                .commit_from_file(&model)
                .map_err(load_err)?;
            sessions.push(session);
        }

        let mut embedder = Embedder {
            sessions: Pool::new(sessions),
            session_count: config.sessions,
            tokenizer,
            query_prompt,
            dim: 0,
        };
        // fails here, not on the first request, if the graph is not what we expect
        embedder.dim = embedder.one("warm up", InputType::Raw, None)?.vector.len();
        Ok(embedder)
    }

    /// Length of a full vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// How many texts can be encoded at the same time.
    pub fn sessions(&self) -> usize {
        self.session_count
    }

    /// Embed each text. `dims` keeps the first values and re-normalises (Matryoshka).
    pub fn embed(
        &self,
        texts: &[&str],
        input_type: InputType,
        dims: Option<usize>,
    ) -> Result<Vec<Embedding>, Error> {
        if let Some(d) = dims {
            if d == 0 || d > self.dim {
                return Err(Error::Input(format!(
                    "dimensions must be between 1 and {}",
                    self.dim
                )));
            }
        }
        let workers = self.session_count.min(texts.len());
        if workers <= 1 {
            return texts
                .iter()
                .map(|t| self.one(t, input_type, dims))
                .collect();
        }
        let next = AtomicUsize::new(0);
        let mut done: Vec<(usize, Result<Embedding, Error>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(text) = texts.get(i) else {
                                return mine;
                            };
                            mine.push((i, self.one(text, input_type, dims)));
                        }
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("embedding worker panicked"))
                .collect()
        });
        done.sort_by_key(|(i, _)| *i);
        done.into_iter().map(|(_, r)| r).collect()
    }

    fn one(
        &self,
        text: &str,
        input_type: InputType,
        dims: Option<usize>,
    ) -> Result<Embedding, Error> {
        let prompt = match input_type {
            InputType::Raw | InputType::Document => "",
            // silently dropping the prompt would only show up as worse search results
            InputType::Query if self.query_prompt.is_empty() => {
                return Err(Error::Input(
                    "no query prompt: config_sentence_transformers.json is missing from the \
                     model directory"
                        .into(),
                ));
            }
            InputType::Query => &self.query_prompt,
        };
        let encoding = self
            .tokenizer
            .encode(format!("{prompt}{text}"), true)
            .map_err(run_err)?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&i| i64::from(i)).collect();
        let tokens = ids.len();
        let mask = vec![1i64; tokens];

        let mut lease = self.sessions.take();
        let session = lease
            .item
            .as_mut()
            .expect("a lease holds its session until drop");
        let outputs = session
            .run(ort::inputs![
                "input_ids" => Tensor::from_array(([1usize, tokens], ids)).map_err(run_err)?,
                "attention_mask" => Tensor::from_array(([1usize, tokens], mask)).map_err(run_err)?,
            ])
            .map_err(run_err)?;
        let (_, data) = outputs
            .get("embeddings")
            .ok_or_else(|| Error::Runtime("the model has no \"embeddings\" output".into()))?
            .try_extract_tensor::<f32>()
            .map_err(run_err)?;
        let mut vector = data.to_vec();
        if let Some(d) = dims {
            truncate_and_normalise(&mut vector, d);
        }
        Ok(Embedding { vector, tokens })
    }
}

/// ONNX Runtime panics deep inside if it cannot be loaded, and a system copy found by name may be
/// too old to be fast, so the path has to be given.
fn runtime_present(path: Option<std::ffi::OsString>) -> Result<(), Error> {
    match path {
        Some(p) if Path::new(&p).is_file() => Ok(()),
        _ => Err(Error::Load(
            "set ORT_DYLIB_PATH to the ONNX Runtime library (scripts/fetch_onnxruntime.sh)".into(),
        )),
    }
}

fn require(dir: &Path, file: &str) -> Result<PathBuf, Error> {
    let path = dir.join(file);
    if path.is_file() {
        Ok(path)
    } else {
        Err(Error::Load(format!("missing {}", path.display())))
    }
}

fn query_prompt(dir: &Path) -> Result<String, Error> {
    let path = dir.join("config_sentence_transformers.json");
    if !path.is_file() {
        return Ok(String::new());
    }
    let json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).map_err(load_err)?).map_err(load_err)?;
    Ok(json["prompts"]["query"].as_str().unwrap_or("").to_string())
}

/// Keep the first `dims` values and scale back to unit length.
pub fn truncate_and_normalise(vector: &mut Vec<f32>, dims: usize) {
    vector.truncate(dims);
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    vector.iter_mut().for_each(|x| *x /= norm);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_keeps_unit_length() {
        let mut v = vec![3.0, 4.0, 12.0];
        truncate_and_normalise(&mut v, 2);
        assert_eq!(v, vec![0.6, 0.8]);
    }

    #[test]
    fn pool_returns_items_even_after_a_panic() {
        let pool = Pool::new(vec![7]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _lease = pool.take();
            panic!("boom");
        }));
        assert!(result.is_err());
        assert_eq!(pool.take().item, Some(7));
    }

    #[test]
    fn missing_model_is_a_load_error() {
        let err = Embedder::load(&Config::new("/no/such/model")).err();
        assert!(matches!(err, Some(Error::Load(_))));
    }

    #[test]
    fn missing_runtime_is_an_error_not_a_panic() {
        assert!(runtime_present(None).is_err());
        assert!(runtime_present(Some("/no/such/library".into())).is_err());
        assert!(runtime_present(Some(env!("CARGO_MANIFEST_DIR").to_string().into())).is_err());
    }
}
