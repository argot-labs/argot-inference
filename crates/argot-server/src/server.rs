//! The HTTP server. No authentication and no CORS headers: it listens on 127.0.0.1 unless told
//! otherwise, and belongs behind a reverse proxy if it is exposed.
//!
//! What protects it from slow or greedy callers:
//! - a caller has `read_timeout` to send the headers, and again to send the body;
//! - a caller who stops reading the answer for that long is dropped;
//! - at most `max_connections` connections and `max_pending` embedding requests are held at once;
//! - a request not answered within `request_timeout` gets a 503, and its remaining texts are not
//!   encoded.

use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;
use std::time::{Duration, Instant};

use argot_embed::{Embedder, Embedding, Error, InputType};
use bytes::Bytes;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited};
use hyper::body::{Body, Incoming};
use hyper::header::{HeaderValue, CONNECTION, CONTENT_TYPE, RETRY_AFTER};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio::time::{sleep, timeout};
use tokio_io_timeout::TimeoutStream;

use crate::http::{self, EmbeddingsRequest, MAX_BODY_BYTES};
use crate::metrics::{Held, Metrics};

/// What the server needs from a model. A trait so the server can be tested without one.
pub trait Encoder: Send + Sync + 'static {
    fn dim(&self) -> usize;
    /// How many texts can be encoded at the same time.
    fn parallelism(&self) -> usize;
    fn embed(
        &self,
        texts: &[&str],
        input_type: InputType,
        dims: Option<usize>,
    ) -> Result<Vec<Embedding>, Error>;
}

impl Encoder for Embedder {
    fn dim(&self) -> usize {
        Embedder::dim(self)
    }

    fn parallelism(&self) -> usize {
        self.sessions()
    }

    fn embed(
        &self,
        texts: &[&str],
        input_type: InputType,
        dims: Option<usize>,
    ) -> Result<Vec<Embedding>, Error> {
        Embedder::embed(self, texts, input_type, dims)
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    /// For the headers, for the body, and for a stalled write.
    pub read_timeout: Duration,
    /// Waiting for a session plus encoding.
    pub request_timeout: Duration,
    /// How long to wait for requests in progress after being told to stop.
    pub shutdown_timeout: Duration,
    pub max_connections: usize,
    /// Embedding requests waiting or being encoded. More get a 503.
    pub max_pending: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            read_timeout: Duration::from_secs(10),
            request_timeout: Duration::from_secs(120),
            shutdown_timeout: Duration::from_secs(25),
            max_connections: 256,
            max_pending: 64,
        }
    }
}

struct App {
    encoder: Arc<dyn Encoder>,
    model_name: String,
    options: Options,
    metrics: Metrics,
    pending: Arc<Semaphore>,
    encoding: Arc<Semaphore>,
    /// Set when shutdown gives up on requests still in progress.
    abandon: AtomicBool,
}

/// Tells the encoding thread to stop once nobody is waiting for its answer.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Relaxed);
    }
}

type Answer = Response<Full<Bytes>>;

fn answer(status: StatusCode, content_type: &'static str, body: String) -> Answer {
    let mut response = Response::new(Full::new(Bytes::from(body)));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static(content_type));
    response
}

fn json(status: StatusCode, body: &serde_json::Value) -> Answer {
    answer(status, "application/json", body.to_string())
}

fn error(status: StatusCode, message: &str) -> Answer {
    json(status, &serde_json::json!({"error": {"message": message}}))
}

/// For answers sent before the body was read to the end: the connection cannot be reused.
fn closing(mut response: Answer) -> Answer {
    response
        .headers_mut()
        .insert(CONNECTION, HeaderValue::from_static("close"));
    response
}

fn busy(message: &str) -> Answer {
    let mut response = error(StatusCode::SERVICE_UNAVAILABLE, message);
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

async fn read_body(app: &App, body: Incoming) -> Result<Bytes, Answer> {
    let too_large = || {
        closing(error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "request body is too large",
        ))
    };
    if body.size_hint().lower() > MAX_BODY_BYTES {
        return Err(too_large());
    }
    let collect = Limited::new(body, MAX_BODY_BYTES as usize).collect();
    match timeout(app.options.read_timeout, collect).await {
        Err(_) => Err(closing(error(
            StatusCode::REQUEST_TIMEOUT,
            "the request body did not arrive in time",
        ))),
        Ok(Err(e)) if e.is::<LengthLimitError>() => Err(too_large()),
        Ok(Err(_)) => Err(closing(error(
            StatusCode::BAD_REQUEST,
            "could not read the request body",
        ))),
        Ok(Ok(collected)) => Ok(collected.to_bytes()),
    }
}

/// Encode a few texts at a time, so that an abandoned request stops early.
fn encode(
    app: &App,
    request: &EmbeddingsRequest,
    cancelled: &AtomicBool,
) -> Option<Result<Vec<Embedding>, Error>> {
    let texts: Vec<&str> = request.texts.iter().map(String::as_str).collect();
    let mut done = Vec::with_capacity(texts.len());
    for chunk in texts.chunks(app.encoder.parallelism().max(1)) {
        if cancelled.load(Relaxed) || app.abandon.load(Relaxed) {
            return None;
        }
        match app.encoder.embed(chunk, request.input_type, request.dims) {
            Ok(more) => done.extend(more),
            Err(e) => return Some(Err(e)),
        }
    }
    Some(Ok(done))
}

async fn embeddings(app: Arc<App>, body: Incoming) -> Answer {
    let body = match read_body(&app, body).await {
        Ok(b) => b,
        Err(response) => return response,
    };
    let request = match http::parse(&body) {
        Ok(r) => r,
        Err(r) => {
            let status = StatusCode::from_u16(r.status).unwrap_or(StatusCode::BAD_REQUEST);
            return error(status, &r.message);
        }
    };
    let Ok(pending) = Arc::clone(&app.pending).try_acquire_owned() else {
        return busy("too many requests are waiting; try again");
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    // dropped when this future is: on timeout, or when the caller hangs up
    let _cancel = CancelOnDrop(Arc::clone(&cancelled));
    let base64 = request.base64;
    let worker = Arc::clone(&app);
    let work = async move {
        let Ok(session) = Arc::clone(&worker.encoding).acquire_owned().await else {
            return Ok(None);
        };
        tokio::task::spawn_blocking(move || {
            // held until the thread is really finished, not until the caller stops waiting
            let _held = (session, pending);
            encode(&worker, &request, &cancelled)
        })
        .await
    };
    match timeout(app.options.request_timeout, work).await {
        Err(_) => busy("the request took too long; send fewer inputs at once"),
        Ok(Ok(Some(Ok(embeddings)))) => {
            app.metrics
                .inputs
                .fetch_add(embeddings.len() as u64, Relaxed);
            let (body, tokens) = http::response(embeddings, &app.model_name, base64);
            app.metrics.tokens.fetch_add(tokens as u64, Relaxed);
            answer(StatusCode::OK, "application/json", body)
        }
        Ok(Ok(Some(Err(Error::Input(m))))) => error(StatusCode::BAD_REQUEST, &m),
        Ok(Ok(Some(Err(e)))) => {
            // details go to the log, not to the caller
            eprintln!("[error] {e}");
            error(StatusCode::INTERNAL_SERVER_ERROR, "encoding failed")
        }
        Ok(Ok(None)) => busy("the server is stopping"),
        Ok(Err(_)) => {
            eprintln!("[error] a request handler panicked");
            error(StatusCode::INTERNAL_SERVER_ERROR, "encoding failed")
        }
    }
}

async fn handle(app: Arc<App>, request: Request<Incoming>) -> Result<Answer, Infallible> {
    let _held = Held::new(&app.metrics.in_progress);
    let (route, response) = match (request.method(), request.uri().path()) {
        (&Method::GET, "/health") => (
            "/health",
            json(StatusCode::OK, &serde_json::json!({"status": "ok"})),
        ),
        (&Method::GET, "/metrics") => (
            "/metrics",
            answer(
                StatusCode::OK,
                "text/plain; version=0.0.4",
                app.metrics.render(),
            ),
        ),
        (&Method::GET, "/v1/models") => {
            let body = serde_json::json!({
                "object": "list",
                "data": [{"id": app.model_name, "object": "model", "owned_by": "argot-labs",
                          "meta": {"dimensions": app.encoder.dim()}}],
            });
            ("/v1/models", json(StatusCode::OK, &body))
        }
        (&Method::POST, "/v1/embeddings") => {
            let started = Instant::now();
            let response = embeddings(Arc::clone(&app), request.into_body()).await;
            app.metrics.took(started.elapsed());
            ("/v1/embeddings", response)
        }
        _ => ("other", error(StatusCode::NOT_FOUND, "not found")),
    };
    app.metrics.answered(route, response.status().as_u16());
    Ok(response)
}

/// Serve until `stop` finishes, then let requests in progress finish.
pub async fn run(
    listener: TcpListener,
    encoder: Arc<dyn Encoder>,
    model_name: String,
    options: Options,
    stop: impl Future<Output = ()>,
) {
    let app = Arc::new(App {
        pending: Arc::new(Semaphore::new(options.max_pending)),
        encoding: Arc::new(Semaphore::new(encoder.parallelism().max(1))),
        metrics: Metrics::default(),
        abandon: AtomicBool::new(false),
        encoder,
        model_name,
        options,
    });
    let connections = Arc::new(Semaphore::new(app.options.max_connections));
    let mut server = http1::Builder::new();
    server
        .timer(TokioTimer::new())
        .header_read_timeout(app.options.read_timeout);
    let graceful = GracefulShutdown::new();
    let mut stop = std::pin::pin!(stop);

    loop {
        // at the limit, new callers wait in the operating system's queue
        let slot = tokio::select! {
            slot = Arc::clone(&connections).acquire_owned() => slot,
            () = &mut stop => break,
        };
        let accepted = tokio::select! {
            accepted = listener.accept() => accepted,
            () = &mut stop => break,
        };
        let stream = match accepted {
            Ok((stream, _)) => stream,
            Err(e) => {
                eprintln!("[error] cannot accept a connection: {e}");
                sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let mut stream = TimeoutStream::new(stream);
        stream.set_write_timeout(Some(app.options.read_timeout));
        let io: TokioIo<Pin<Box<_>>> = TokioIo::new(Box::pin(stream));
        let handler = Arc::clone(&app);
        let connection = graceful.watch(server.serve_connection(
            io,
            service_fn(move |request| handle(Arc::clone(&handler), request)),
        ));
        let app = Arc::clone(&app);
        tokio::spawn(async move {
            let _open = Held::new(&app.metrics.connections);
            // a failed connection is the caller's business: timeouts, resets, bad HTTP
            let _ = connection.await;
            drop(slot);
        });
    }

    drop(listener);
    eprintln!("[argot-inference] stopping: finishing requests in progress");
    tokio::select! {
        () = graceful.shutdown() => eprintln!("[argot-inference] stopped"),
        () = sleep(app.options.shutdown_timeout) => {
            app.abandon.store(true, Relaxed);
            eprintln!("[argot-inference] stopped with requests still unfinished");
        }
    }
}

/// Finishes when the process is asked to stop.
async fn asked_to_stop() {
    use tokio::signal::unix::{signal, SignalKind};
    match (
        signal(SignalKind::terminate()),
        signal(SignalKind::interrupt()),
    ) {
        (Ok(mut terminate), Ok(mut interrupt)) => {
            tokio::select! {
                _ = terminate.recv() => {}
                _ = interrupt.recv() => {}
            }
        }
        _ => {
            eprintln!("[error] cannot listen for signals; stop the process to stop the server");
            std::future::pending::<()>().await;
        }
    }
}

/// Serve until SIGTERM or SIGINT.
pub fn serve(
    encoder: Arc<dyn Encoder>,
    model_name: String,
    listen: &str,
    options: Options,
) -> Result<(), String> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        // only moves bytes; encoding runs on blocking threads
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start the server: {e}"))?;
    let result = runtime.block_on(async {
        let listener = TcpListener::bind(listen)
            .await
            .map_err(|e| format!("cannot listen on {listen}: {e}"))?;
        eprintln!("[argot-inference] listening on http://{listen}");
        run(listener, encoder, model_name, options, asked_to_stop()).await;
        Ok(())
    });
    // gives an encoding thread time to leave ONNX Runtime before the process exits
    runtime.shutdown_timeout(Duration::from_secs(5));
    result
}

#[cfg(test)]
mod tests;
