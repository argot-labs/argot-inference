//! The server against a made-up model, over real sockets.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::thread;

use tokio::sync::oneshot;

use super::*;

/// Takes `delay` per text; the text "panic" panics and "big" gives a very long vector.
#[derive(Default)]
struct Fake {
    delay: Duration,
    encoded: AtomicUsize,
}

impl Encoder for Fake {
    fn dim(&self) -> usize {
        2
    }

    fn parallelism(&self) -> usize {
        1
    }

    fn embed(
        &self,
        texts: &[&str],
        _: InputType,
        dims: Option<usize>,
    ) -> Result<Vec<Embedding>, Error> {
        if dims.is_some_and(|d| d > 2) {
            return Err(Error::Input("dimensions must be between 1 and 2".into()));
        }
        texts
            .iter()
            .map(|t| {
                assert_ne!(*t, "panic");
                thread::sleep(self.delay);
                self.encoded.fetch_add(1, SeqCst);
                let vector = if *t == "big" {
                    vec![0.5; BIG]
                } else {
                    vec![0.6, 0.8]
                };
                Ok(Embedding { vector, tokens: 3 })
            })
            .collect()
    }
}

/// Enough values that the answer cannot sit in the operating system's socket buffers.
const BIG: usize = 5_000_000;

struct Running {
    address: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Running {
    fn start(fake: Arc<Fake>, options: Options) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = oneshot::channel::<()>();
        let thread = thread::spawn(move || {
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap();
            runtime.block_on(async move {
                let listener = TcpListener::from_std(listener).unwrap();
                let stop = async {
                    let _ = stopped.await;
                };
                run(listener, fake, "fake".into(), options, stop).await;
            });
            runtime.shutdown_timeout(Duration::from_secs(5));
        });
        Running {
            address,
            stop: Some(stop),
            thread: Some(thread),
        }
    }

    fn connect(&self) -> TcpStream {
        let stream = TcpStream::connect(self.address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(20)))
            .unwrap();
        stream
    }

    /// Send, then read until the server closes the connection.
    fn exchange(&self, bytes: &str) -> String {
        let mut stream = self.connect();
        stream.write_all(bytes.as_bytes()).unwrap();
        let mut answer = String::new();
        stream.read_to_string(&mut answer).unwrap();
        answer
    }

    fn get(&self, path: &str) -> String {
        self.exchange(&format!(
            "GET {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n"
        ))
    }

    fn post(&self, body: &str) -> String {
        self.exchange(&post(body))
    }

    fn stop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
    }

    fn join(&mut self) {
        self.stop();
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.join();
    }
}

fn post(body: &str) -> String {
    format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

fn status(answer: &str) -> u16 {
    answer
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

fn quick() -> Options {
    Options {
        read_timeout: Duration::from_millis(300),
        ..Options::default()
    }
}

fn slow(delay_ms: u64) -> Arc<Fake> {
    Arc::new(Fake {
        delay: Duration::from_millis(delay_ms),
        ..Fake::default()
    })
}

#[test]
fn answers_the_routes() {
    let server = Running::start(slow(0), quick());
    assert!(server.get("/health").contains(r#"{"status":"ok"}"#));
    assert!(server.get("/v1/models").contains(r#""dimensions":2"#));
    assert_eq!(status(&server.get("/nothing")), 404);
    let ok = server.post(r#"{"input":["a","b"]}"#);
    assert_eq!(status(&ok), 200);
    assert!(ok.contains(r#""embedding":[0.6,0.8]"#));
    assert!(ok.contains(r#""total_tokens":6"#));
    assert_eq!(status(&server.post(r#"{"input":"a","dimensions":9}"#)), 400);
    assert_eq!(status(&server.post("not json")), 400);
}

#[test]
fn a_caller_slow_with_headers_is_dropped() {
    let server = Running::start(slow(0), quick());
    let started = Instant::now();
    // never finishes the headers; the read returns when the server gives up
    server.exchange("GET /health HTTP/1.1\r\nHost: te");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn an_idle_connection_is_closed() {
    let server = Running::start(slow(0), quick());
    let started = Instant::now();
    // keep-alive: the answer arrives, then nothing more is sent
    let answer = server.exchange("GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
    assert_eq!(status(&answer), 200);
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[test]
fn a_caller_slow_with_the_body_gets_408() {
    let server = Running::start(slow(0), quick());
    let answer = server.exchange(
        "POST /v1/embeddings HTTP/1.1\r\nHost: test\r\nContent-Length: 100\r\n\r\n{\"inp",
    );
    assert_eq!(status(&answer), 408, "{answer}");
}

#[test]
fn an_oversized_body_gets_413() {
    let server = Running::start(slow(0), quick());
    let declared = server.exchange(&format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: test\r\nContent-Length: {}\r\n\r\n",
        MAX_BODY_BYTES + 1
    ));
    assert_eq!(status(&declared), 413);
    // no declared length: the limit still applies while reading
    let size = MAX_BODY_BYTES as usize + 1;
    let chunked = server.exchange(&format!(
        "POST /v1/embeddings HTTP/1.1\r\nHost: test\r\nTransfer-Encoding: chunked\r\n\r\n\
         {size:x}\r\n{}\r\n0\r\n\r\n",
        " ".repeat(size)
    ));
    assert_eq!(status(&chunked), 413);
}

#[test]
fn slow_encoding_is_not_cut_by_the_read_timeout() {
    // longer than the read timeout, shorter than the request timeout
    let server = Running::start(slow(900), quick());
    assert_eq!(status(&server.post(r#"{"input":"a"}"#)), 200);
}

#[test]
fn a_request_over_time_gets_503_and_stops_encoding() {
    let fake = slow(200);
    let options = Options {
        request_timeout: Duration::from_millis(500),
        ..quick()
    };
    let server = Running::start(Arc::clone(&fake), options);
    let started = Instant::now();
    let answer = server.post(r#"{"input":["a","b","c","d","e","f","g","h","i","j"]}"#);
    assert_eq!(status(&answer), 503, "{answer}");
    assert!(started.elapsed() < Duration::from_millis(1500));
    thread::sleep(Duration::from_millis(800));
    let encoded = fake.encoded.load(SeqCst);
    assert!(encoded <= 4, "went on encoding: {encoded}");
}

#[test]
fn a_caller_who_hangs_up_stops_the_encoding() {
    let fake = slow(100);
    let server = Running::start(Arc::clone(&fake), quick());
    let mut stream = server.connect();
    let body = r#"{"input":["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o"]}"#;
    stream.write_all(post(body).as_bytes()).unwrap();
    thread::sleep(Duration::from_millis(250));
    drop(stream);
    thread::sleep(Duration::from_millis(1800));
    let encoded = fake.encoded.load(SeqCst);
    assert!(encoded < 15, "went on encoding: {encoded}");
}

#[test]
fn too_many_waiting_requests_get_503() {
    let options = Options {
        max_pending: 1,
        ..quick()
    };
    let server = Running::start(slow(600), options);
    let mut first = server.connect();
    first
        .write_all(post(r#"{"input":"a"}"#).as_bytes())
        .unwrap();
    thread::sleep(Duration::from_millis(200));
    let second = server.post(r#"{"input":"b"}"#);
    assert_eq!(status(&second), 503, "{second}");
    assert!(second.to_lowercase().contains("retry-after: 1"));
    let mut answer = String::new();
    first.read_to_string(&mut answer).unwrap();
    assert_eq!(status(&answer), 200);
}

#[test]
fn a_panic_is_a_500_and_the_server_stays_up() {
    let server = Running::start(slow(0), quick());
    assert_eq!(status(&server.post(r#"{"input":"panic"}"#)), 500);
    assert_eq!(status(&server.post(r#"{"input":"a"}"#)), 200);
}

#[test]
fn stopping_finishes_the_request_in_progress() {
    let mut server = Running::start(slow(700), quick());
    let mut stream = server.connect();
    stream
        .write_all(post(r#"{"input":"a"}"#).as_bytes())
        .unwrap();
    thread::sleep(Duration::from_millis(200));
    server.stop();
    thread::sleep(Duration::from_millis(100));
    assert!(
        TcpStream::connect(server.address).is_err(),
        "still accepting"
    );
    let mut answer = String::new();
    stream.read_to_string(&mut answer).unwrap();
    assert_eq!(status(&answer), 200, "{answer}");
    server.join();
}

#[test]
fn stopping_gives_up_after_the_shutdown_timeout() {
    let options = Options {
        shutdown_timeout: Duration::from_millis(300),
        ..quick()
    };
    let fake = slow(200);
    let mut server = Running::start(Arc::clone(&fake), options);
    let mut stream = server.connect();
    let body = r#"{"input":["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o"]}"#;
    stream.write_all(post(body).as_bytes()).unwrap();
    thread::sleep(Duration::from_millis(200));
    let started = Instant::now();
    server.join();
    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(fake.encoded.load(SeqCst) < 15);
}

#[test]
fn metrics_count_what_happened() {
    let server = Running::start(slow(0), quick());
    server.post(r#"{"input":["a","b"]}"#);
    server.post("not json");
    let text = server.get("/metrics");
    for line in [
        "argot_http_requests_total{route=\"/v1/embeddings\",status=\"200\"} 1",
        "argot_http_requests_total{route=\"/v1/embeddings\",status=\"400\"} 1",
        "argot_inputs_total 2",
        "argot_tokens_total 6",
        "argot_embeddings_duration_seconds_count 2",
    ] {
        assert!(text.contains(line), "missing {line} in\n{text}");
    }
}

#[test]
fn a_caller_who_stops_reading_is_dropped() {
    let server = Running::start(slow(0), quick());
    let mut stream = server.connect();
    stream
        .write_all(post(r#"{"input":"big"}"#).as_bytes())
        .unwrap();
    // wait for the answer to start, then read nothing for much longer than the timeout
    let mut answer = vec![0; 16];
    stream.read_exact(&mut answer).unwrap();
    thread::sleep(Duration::from_secs(2));
    let _ = stream.read_to_end(&mut answer);
    assert!(
        answer.len() < BIG * 4,
        "the whole answer arrived: {} bytes",
        answer.len()
    );
}

#[test]
fn connections_over_the_limit_wait_their_turn() {
    let options = Options {
        max_connections: 1,
        read_timeout: Duration::from_millis(600),
        ..Options::default()
    };
    let server = Running::start(slow(0), options);
    // says nothing, and holds the only slot until the server drops it
    let _idle = server.connect();
    thread::sleep(Duration::from_millis(100));
    let started = Instant::now();
    assert_eq!(status(&server.get("/health")), 200);
    assert!(started.elapsed() >= Duration::from_millis(300));
}
