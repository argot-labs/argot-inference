# argot-inference

[Argot Labs](https://argot-labs.github.io/) · [Blog: latency, memory and accuracy](https://argot-labs.github.io/blog/argot-inference/) · [Blog: how the model was built](https://argot-labs.github.io/blog/artha-embed-indianfs-v1/)

Text embeddings on small CPU-only machines, in Rust. One binary and ONNX Runtime; no Python and no
GPU at run time.

Built for [`artha-embed-indianfs-v1`](https://huggingface.co/argot-labs/artha-embed-indianfs-v1)
(int8 ONNX build), targeting a **2 vCPU / 4 GB** VM. It speaks the OpenAI embeddings API, so any
vector database can sit behind it; it does not store or search vectors itself. For search, there is a
[USearch example](examples/usearch/).

**Status: early.** Inside a 2 CPU / 4 GB container on shared x86 and ARM runners: about 50 to 60 ms
for a short query and 0.8 GB of memory with one session. Recall@10 on the 1,490-question benchmark,
with every vector from this engine: .697 (fp32 model .698), measured on an Apple M1 Pro CPU, both
natively and in a 2 CPU / 4 GB container, not on those runners. Not yet measured on a dedicated small
VM. The benchmark is not published, and its questions were written by a language model, so you cannot
reproduce the recall figures. See [PLAN.md](PLAN.md).

## Run it

With Docker:

```bash
scripts/fetch_model.sh          # public download, about 410 MB, checksums pinned
docker compose up --build
```

Without Docker (Linux x86_64 and arm64, macOS arm64; needs Rust, `curl` and `unzip`):

```bash
scripts/fetch_model.sh
export ORT_DYLIB_PATH=$(scripts/fetch_onnxruntime.sh)
cargo run --release -- serve --model-dir model --threads 2
```

## Use it

```bash
curl -s http://127.0.0.1:8080/v1/embeddings \
  -d '{"input": "annual fee for a credit card", "input_type": "query"}'
```

**Send `"input_type": "query"` for search queries, and send documents without it.** The model was
trained that way. On its 1,490-question benchmark, leaving the query prompt out costs about 7
points of recall@10 (.699 with it, .631 without).

Documents get no prompt: putting `title: none | text: ` on them drops recall@10 from .698 to .679.

Documents were encoded as `Page title — Section | text` in training and evaluation.

| field | meaning |
|---|---|
| `input` | a string, or up to 128 strings |
| `input_type` | `query` adds the query prompt. `document`, or nothing, encodes the text as given |
| `dimensions` | keep the first N values and re-normalise (768, 512, 256, 128 were evaluated) |
| `encoding_format` | `float` (default) or `base64`, which OpenAI client libraries ask for |

With the OpenAI Python client, pass it as `extra_body={"input_type": "query"}`.

Also: `GET /v1/models`, `GET /health`, `GET /metrics`.

## Running it as a service

**Limits and timeouts**

| | default | setting |
|---|---|---|
| time to send the headers, and again the body; also a stalled download | 10 s | `--read-timeout` |
| time to answer a request, queueing included | 120 s | `--request-timeout` |
| time to finish requests after SIGTERM or SIGINT | 25 s | `--shutdown-timeout` |
| request body; inputs per request; bytes per input | 1 MiB; 128; 32 KiB | fixed |
| connections; embedding requests waiting or being encoded | 256; 64 | fixed |

Each setting also has an environment variable (`ARGOT_READ_TIMEOUT` and so on). A request that runs
out of time, or finds the queue full, gets a 503. When a request times out or its caller hangs up,
the texts not yet encoded are skipped.

A 256-token passage takes about half a second on two CPUs, so 128 long passages in one request take
about a minute. Send smaller batches, or raise `--request-timeout`.

**Stopping.** On SIGTERM the server stops accepting connections, finishes what it has, and exits 0.
Give your process manager a few seconds more than `--shutdown-timeout` (compose is set to 30 s).

**Metrics.** `GET /metrics` is in the Prometheus text format: requests by route and status, a
duration histogram for embeddings, inputs and tokens encoded, requests in progress and open
connections. It contains no request text. It is on the same port as the API, with no authentication.

## Commands

| command | does |
|---|---|
| `serve` | the HTTP server |
| `embed` | one text per line on stdin, one JSON vector per line out |
| `bench` | p50 and p90 latency, requests per second, peak memory (Linux) |
| `verify` | compares vectors on this CPU with fp32 reference vectors; fails below cosine 0.997 |
| `eval` | recall@k and MRR@10 on your own documents and queries |

`argot-inference --help` lists the options. The two that matter on a small machine:

- `--threads` ONNX Runtime threads per text. More threads answer one request sooner, if they are
  separate cores. On the x86 runner we tested, the two vCPUs were one core with two hyperthreads:
  `--threads 1 --sessions 2` was as fast per request and served about a quarter more. Check with
  `lscpu` ("Thread(s) per core").
- `--sessions` texts encoded at the same time. More sessions give more requests per second and use
  about 0.45 GB more each.

## Security

- No authentication. It listens on `127.0.0.1` by default, and compose publishes only there. Put a
  proxy with authentication in front before exposing it.
- No CORS headers. The binary has no HTTP client, so it makes no outbound requests and cannot send
  anything anywhere. It needs no keys or tokens.
- `scripts/check_secrets.sh` fails CI if anything shaped like a key is in a file or in history.
- Size limits, timeouts and connection limits are listed [above](#running-it-as-a-service). There is
  no per-caller rate limit: that belongs in the proxy.
- Request text is not logged.

## Layout

| path | what |
|---|---|
| `crates/argot-embed` | load the model, tokenise, encode |
| `crates/argot-server` | HTTP API and the command line |
| `crates/argot-mips` | optional in-process vector search, not used by the server |
| `examples/usearch` | embed, index and search with USearch (needs a C++ compiler) |
| `scripts/` | pinned downloads, container benchmark and smoke test, key check, fixture generator |
| `tests/fixtures/` | made-up sentences with their fp32 reference vectors |

## Development

```bash
cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings && cargo test
scripts/check_secrets.sh
```

CI also runs `verify` on x86_64 and arm64 Linux. The `bench` workflow, started by hand, measures
both inside a 2 CPU / 4 GB container. The `release` workflow publishes the container image when a
version tag is pushed.

## Licence

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
