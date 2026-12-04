//! argot-inference: serve, embed, bench, verify and eval.

mod bench;
mod eval;
mod http;
mod metrics;
mod server;
mod verify;

use std::io::BufRead;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use argot_embed::{Config, Embedder, InputType};

const USAGE: &str = "\
argot-inference <command> [options]

commands
  serve    HTTP server with an OpenAI-compatible /v1/embeddings
  embed    one text per line on stdin, one JSON vector per line on stdout
  bench    latency, throughput and peak memory on built-in sample sentences
  verify   compare vectors with the fp32 reference fixtures
  eval     recall@k on your own documents and queries

options (environment variable in brackets)
  --model-dir DIR     model files [ARGOT_MODEL_DIR]
  --threads N         ONNX Runtime threads per session [ARGOT_THREADS]
  --sessions N        texts encoded at the same time [ARGOT_SESSIONS]
  --no-arena          turn off ONNX Runtime's memory arena [ARGOT_ARENA=0]
  --listen ADDR       serve: default 127.0.0.1:8080 [ARGOT_LISTEN]
  --model-name NAME   serve: name reported to clients [ARGOT_MODEL_NAME]
  --read-timeout S    serve: seconds to send headers, and a body; default 10 [ARGOT_READ_TIMEOUT]
  --request-timeout S serve: seconds to answer a request; default 120 [ARGOT_REQUEST_TIMEOUT]
  --shutdown-timeout S
                      serve: seconds to finish requests when stopping; default 25
                      [ARGOT_SHUTDOWN_TIMEOUT]
  --input-type T      embed: query or document
  --dims N            embed: keep the first N values
  --requests N        bench: requests per measurement (default 200)
  --fixtures FILE     verify: default tests/fixtures/golden.json
  --min-cosine X      verify: fail below this (default 0.997)
  --docs FILE         eval: JSON lines of {\"id\", \"text\"}
  --queries FILE      eval: JSON lines of {\"text\", \"relevant\": [ids]}

ONNX Runtime is loaded from ORT_DYLIB_PATH.";

struct Args(Vec<String>);

impl Args {
    fn flag(&mut self, name: &str) -> bool {
        let before = self.0.len();
        self.0.retain(|a| a != name);
        self.0.len() != before
    }

    /// `--name value`, falling back to an environment variable.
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

fn run() -> Result<(), String> {
    let mut args = Args(std::env::args().skip(1).collect());
    if args.0.is_empty() || args.flag("--help") || args.flag("-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let command = args.0.remove(0);

    let model_dir = args
        .value("--model-dir", Some("ARGOT_MODEL_DIR"))?
        .ok_or("set --model-dir or ARGOT_MODEL_DIR (see scripts/fetch_model.sh)")?;
    let mut config = Config::new(model_dir);
    if let Some(n) = args.number("--threads", Some("ARGOT_THREADS"))? {
        config.threads = n;
    }
    if let Some(n) = args.number("--sessions", Some("ARGOT_SESSIONS"))? {
        config.sessions = n;
    }
    if args.flag("--no-arena") || std::env::var("ARGOT_ARENA").is_ok_and(|v| v == "0") {
        config.arena = false;
    }

    let listen = args
        .value("--listen", Some("ARGOT_LISTEN"))?
        .unwrap_or_else(|| "127.0.0.1:8080".into());
    let model_name = args
        .value("--model-name", Some("ARGOT_MODEL_NAME"))?
        .unwrap_or_else(|| "artha-embed-indianfs-v1".into());
    let mut options = server::Options::default();
    for (name, env, setting) in [
        (
            "--read-timeout",
            "ARGOT_READ_TIMEOUT",
            &mut options.read_timeout,
        ),
        (
            "--request-timeout",
            "ARGOT_REQUEST_TIMEOUT",
            &mut options.request_timeout,
        ),
        (
            "--shutdown-timeout",
            "ARGOT_SHUTDOWN_TIMEOUT",
            &mut options.shutdown_timeout,
        ),
    ] {
        if let Some(seconds) = args.number::<u64>(name, Some(env))? {
            if seconds == 0 || seconds > 86_400 {
                return Err(format!("{name}: between 1 and 86400 seconds"));
            }
            *setting = Duration::from_secs(seconds);
        }
    }
    let input_type = match args.value("--input-type", None)?.as_deref() {
        None => InputType::Raw,
        Some("query") => InputType::Query,
        Some("document") => InputType::Document,
        Some(other) => return Err(format!("--input-type: query or document, not {other}")),
    };
    let dims = args.number("--dims", None)?;
    let requests = args.number("--requests", None)?.unwrap_or(200usize);
    let fixtures = args
        .value("--fixtures", None)?
        .unwrap_or_else(|| "tests/fixtures/golden.json".into());
    let min_cosine = args.number("--min-cosine", None)?.unwrap_or(0.997f64);
    let docs = args.value("--docs", None)?;
    let queries = args.value("--queries", None)?;
    if !args.0.is_empty() {
        return Err(format!("unknown arguments: {}", args.0.join(" ")));
    }

    if !["serve", "embed", "bench", "verify", "eval"].contains(&command.as_str()) {
        return Err(format!("unknown command: {command}\n\n{USAGE}"));
    }
    let started = std::time::Instant::now();
    let embedder = Embedder::load(&config).map_err(|e| e.to_string())?;
    eprintln!(
        "[argot-inference] model loaded in {:.1} s: {} dimensions, {} session(s) x {} thread(s), arena {}",
        started.elapsed().as_secs_f64(),
        embedder.dim(),
        config.sessions,
        config.threads,
        if config.arena { "on" } else { "off" },
    );

    match command.as_str() {
        "serve" => server::serve(Arc::new(embedder), model_name, &listen, options),
        "embed" => {
            for line in std::io::stdin().lock().lines() {
                let line = line.map_err(|e| e.to_string())?;
                let out = embedder
                    .embed(&[line.as_str()], input_type, dims)
                    .map_err(|e| e.to_string())?;
                println!(
                    "{}",
                    serde_json::to_string(&out[0].vector).map_err(|e| e.to_string())?
                );
            }
            Ok(())
        }
        "bench" => bench::run(&embedder, config.sessions, requests),
        "eval" => eval::run(
            &embedder,
            &docs.ok_or("eval needs --docs")?,
            &queries.ok_or("eval needs --queries")?,
        ),
        _ => verify::run(&embedder, &fixtures, min_cosine),
    }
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
