# argot-inference: plan

Updated 2026-12-08.

## 1. Goal

Embedding inference **on CPU, on small machines: 2 vCPU / 4 GB**, in Rust with ONNX Runtime.

- Quality is part of the target: recall@10 within 0.5 points of the fp32 model (.698), measured on CPU.
- Speed of inference is the job. Vectors live in whatever vector database the user already has; we do
  not build one.
- LLM and diffusion inference come later, in this repo. Nothing is built for them yet.

## 2. Where we are

Built and in this repo: the `argot-inference` binary (`serve`, `embed`, `bench`, `verify`, `eval`),
a server with timeouts, connection limits, clean shutdown and metrics, pinned model and runtime
downloads, a CPU-only container, CI on x86_64 and arm64 Linux, a hand-started `bench` workflow that
runs inside a 2 CPU / 4 GB limit, a release workflow for container images, a USearch search example
and a key check that CI runs over files and history.

Use ONNX Runtime 1.32. In early tests 1.20 was about ten times slower on this model.

**Not done: no measurement yet on a dedicated small VM, or on x86 without VNNI.**

## 3. Accuracy on CPU

1,490 questions over 35,110 chunks, exact search, 2026-12-04, Apple M1 Pro.

| query vectors | document vectors | r@1 | r@5 | r@10 | MRR@10 |
|---|---|---|---|---|---|
| fp32, PyTorch CPU | fp32 | .377 | .619 | .698 | .479 |
| **this engine, int8** | **this engine, int8** | .382 | .619 | **.697** | .482 |
| this engine, int8, inside 2 CPU / 4 GB | the same | .380 | .617 | **.697** | .481 |
| this engine, int8 | int8, built with Python ONNX Runtime | .381 | .617 | .699 | .482 |
| this engine, int8 | fp32 | .378 | .619 | .698 | .480 |
| fp32, no query prompt | fp32 | .326 | .548 | .630 | .417 |
| fp32, PyTorch GPU | fp32, with a document prompt | .362 | .595 | .679 | .462 |
| this engine, no query prompt | int8 | .325 | .548 | .631 | .418 |

- **The query prompt is worth about 7 points.** Training and every score used
  `task: search result | query: ` on queries and no prompt on documents.
- **A document prompt costs about 2 points** (`title: none | text: `). The published model config set
  it, so sentence-transformers' `encode_document` applied it, until 2026-12-04. It is now empty and
  the engine applies none.
- Engine against fp32 reference on 20 made-up texts: cosine mean .9995, lowest .9992, on macOS
  arm64 and on x86 and ARM Linux.
- Engine against the Python-built int8 index on 200 documents: cosine mean .99987, lowest .99964.
- The two rows with every vector from this engine are full runs: `eval` encoded all 35,110 chunks and
  1,490 questions. Natively: M1 Pro, 2 threads x 4 sessions, about 22 documents/s.
- **Under the target limit** (measured on the first version of the engine; the encoding code has not
  changed since):
  Docker on the same Mac with `--cpus=2 --memory=4g --memory-swap=4g --network=none --read-only`,
  2 threads x 1 session. recall@10 .6973 against the .693 gate; the other figures are within .002 of
  the native run. It was not killed for memory with 4 GB and no swap (peak not sampled). It took 94
  minutes, 6.3 documents/s, with the Mac also doing other work, so do not compare that rate with the
  native one. This is still an Apple core: not a small VM, and not x86.
- **Train and benchmark overlap** (found 2026-12-04): answer pages were held out of training, but 178
  of the 1,490 questions occur word for word in the training pairs, paired with a passage on another
  page. Without them recall@10 is .727 (fp32), level with the hosted model (.729) and 11.7 points over
  the base model: the conclusions hold. The next model should exclude question strings too.
- **The tie with the hosted model is two different results** (2026-12-04). English (1,223 questions):
  .663 against .674. Hindi (267 questions, from only 39 passages): .858 against .790. The 1,490
  questions come from 222 passages, so intervals must group by passage. The 50 Hindi "short"
  questions are copies of the full question. The next benchmark should fix both.
- The benchmark is closed and the engine's CI cannot use it. CI checks vector agreement; recall needs
  `eval` run on a machine that holds the data.

## 3a. Hybrid search (added 2026-12-08, v0.2.0)

BM25 over title, section and text, mixed with the vector scores, in `crates/argot-hybrid`. A separate
binary: the server and its image do not change. Measured with every vector from this engine (int8),
1,490 questions over 35,110 chunks, settings chosen by 5-fold cross-validation with source pages kept
whole, scores out of fold.

| vectors | search | r@1 | r@3 | r@5 | r@10 | r@30 |
|---|---|---|---|---|---|---|
| this engine, int8 | dense | .382 | .554 | .619 | .697 | .796 |
| this engine, int8 | hybrid | .448 | .624 | .685 | .767 | .858 |
| this engine, int8 | hybrid, default settings (chosen on this benchmark) | .449 | .626 | .685 | .771 | .859 |
| gemini-embedding-2, 3072 | dense | .370 | .548 | .617 | .695 | .805 |
| gemini-embedding-2, 3072 | hybrid | .458 | .642 | .701 | .770 | .866 |

- Hybrid minus dense, this engine, r@10: +7.0 points (95 % interval over groups +4.3 to +9.8).
- This engine minus Gemini, both hybrid: r@1 -0.9, r@3 -1.8, r@10 -0.3; every interval crosses zero.
- The default (score fusion, z-score, dense weight 0.6, depths 200/200, field weights 1,1,1,
  stopwords dropped) was chosen on this benchmark, so its row is in-sample.
- Inside 2 CPU / 4 GB (Linux arm64, M1 Pro): BM25 + fusion 0.76 ms a query, index build 1.8 s,
  whole `eval` peak 0.79 GB.
- Found on the way: the earlier prototype's BM25 weighted the section, not the title, three times
  (SQLite FTS5 counts every column, including the id). Hybrid with it gained only about 2 points.
- Not helpful here: boosting passages from the same page.
- Passages with a title and no section must keep the separator (`Title —  | text`), as in training
  and in the published index. Writing `Title | text` for the 252 such passages moved recall@10 to
  .700, away from the published .697; `argot-hybrid` now writes the trained shape.

## 4. Speed and memory

**Shared GitHub runners, inside a 2 CPU / 4 GB container.** Two runs on 2026-12-04, n = 200 short queries each (shorter than the benchmark's median of 28
tokens). The table is the second run; the first was within 3 %. Indicative: these are not dedicated
VMs.

| runner CPU | threads x sessions | p50 / p90 | requests/s | 256-token document | peak memory |
|---|---|---|---|---|---|
| ARM Neoverse N2 (dotprod, i8mm), two cores | 2 x 1 | 49 / 56 ms | 22 | 501 ms | 823 MB |
| ARM Neoverse N2 | 1 x 2 | 74 / 91 ms | 27 | 907 ms | 1275 MB |
| x86 AMD EPYC 9V74 (AVX-512 VNNI), one core, two hyperthreads | 2 x 1 | 58 / 67 ms | 19 | 635 ms | 824 MB |
| x86 AMD EPYC 9V74 | 1 x 2 | 54 / 64 ms | 24 | 632 ms | 1276 MB |

- **Memory is not the problem on Linux:** about 0.8 GB with one session, plus 0.45 GB per extra one.
- **"2 vCPU" is not the same thing everywhere.** The x86 runner's two vCPUs are one core, so a second
  thread does nothing for a request (54 ms with one, 58 with two). On the two-core ARM runner it
  helps (74 to 49 ms). On a one-core x86 machine use 1 thread and 2 sessions: the same latency and
  about a quarter more requests per second, for 0.45 GB more memory.
- Accuracy held on both: cosine against fp32 mean .9995, lowest .9992.
- Not tested: x86 without VNNI, and any dedicated VM.

**M1 Pro, native, for comparison.** 2 threads x 1 session: 26 / 32 ms, 42 requests/s, 270 ms a
document, peak 1.7 GB. 1 thread x 2 sessions: 37 / 44 ms, 55 requests/s, 480 ms, peak 2.2 GB.
Memory reporting differs from Linux, so do not compare the two memory figures directly.

**What this means for indexing.** At 0.5 to 0.6 s per 256-token document, a two-core machine indexes
about 2 long documents a second. Build large indexes on a bigger machine, and use the small VM for
queries and updates.

**Settled earlier (Python ONNX Runtime and prototypes, same Mac)**

| question | answer |
|---|---|
| Padded batches? | No: vectors change slightly (lowest cosine .9997) and 2 threads gained nothing (32 against 30 texts/s) |
| All cores? | No: 10 threads were slower than 6 on a busy 10-core machine |
| Idle spinning off? | No: one request got slower (20 to 28 ms), though it used less CPU |
| Fuse the spelled-out normalisations? | No: about 2 % gain, and vectors shifted |
| int8 against fp32 on CPU | 1.5 to 1.6 times faster |
| llama.cpp for CPU? | Not pursued: its model card measures 150 ms a query (4 vCPUs in a container) against 19 ms for ONNX (native). Not run the same way, so compare like for like in phase 2 before ruling it out |
| UB-tree (Z-order) for vector search | No: examining 20 % of rows found 64 % of true neighbours |
| Cluster partitions (IVF) | Only for large indexes: 19 % of rows gave 96.8 % |

**Approximate search costs recall unless widened** (USearch 2.26.6, vectors from the int8 model, 2026-12-04):
recall@10 .687 at its default search width of 64, .692 at 128, .696 at 256, against .699 exact. The
example uses 256.

A faster sign-bit search kernel was prototyped (NEON, 197 to 82 µs, same results, 768 dimensions
only). It is not needed while vectors live in a database. `argot-mips` is a small portable version of
the search for tests and later work; it is not that prototype and its speed is unmeasured.

## 5. Phases

Each phase ends with a check that can pass or fail.

| phase | work | done when |
|---|---|---|
| **0. Clean repo and Rust engine** (done) | Hand-picked code, no data or keys; engine, tests, downloads, container, CI | Fresh clone builds; CI green on x86_64 and arm64; secret scan of files and history clean |
| **1. Measure on small machines** (shared runners and a capped recall run on the Mac done) | Run the same on one real 2 vCPU / 4 GB VM and on x86 without VNNI; run `eval` there with the benchmark data; pick default `--threads` and `--sessions` from the core layout | For each machine: CPU model, p50/p90, requests/s, peak memory recorded; `verify` passes; r@10 at least .693 |
| **2. Faster and smaller** | Only against phase 1 numbers. Candidates: threads and sessions chosen from the core layout; runtime options (prepacking, graph optimisation, spinning under load); `accuracy_level`; per-CPU int8 behaviour (AVX2, VNNI, dotprod, i8mm); llama.cpp compared like for like. A smaller model is a separate decision | A measured gain on the target with r@10 held |
| **3. Ready to run** (done, except a proxy and authentication guide and release binaries) | Graceful shutdown, request timeouts, metrics, release binaries and images, a proxy and authentication guide | A new user goes from clone to search results using the README only |
| **4. Public** (done) | Security pass, public repository, v0.1.0 | The repository is public and a version is tagged |
| Later | LLM generation (`generate/`), diffusion (`diffusion/`) | Not designed yet |

### Where to benchmark for free

| option | size | catch |
|---|---|---|
| **GitHub Actions on this public repository** | `ubuntu-latest` (x64) and `ubuntu-24.04-arm`: 4 vCPU / 16 GB, capped to 2 CPU / 4 GB by the container | CPU model varies between runs |
| Hugging Face Spaces, CPU Basic | 2 vCPU / 16 GB | Creating a Docker Space now needs a paid plan; meant for hosting |
| Oracle Cloud Always Free | Arm, 2 OCPU / 12 GB | Card sign-up; capacity often unavailable |

Sources: [GitHub runners](https://docs.github.com/en/actions/reference/runners/github-hosted-runners),
[Spaces](https://huggingface.co/docs/hub/main/spaces-overview),
[Oracle Always Free](https://docs.oracle.com/en-us/iaas/Content/FreeTier/resourceref.htm).

The tables in section 4 came from 2 vCPU runners. A 4 vCPU runner capped with `--cpus=2` limits CPU
time but not which cores are used, so new runs are not directly comparable. Pin the cores with
`--cpuset-cpus` to compare.

Shared runners are noisy neighbours. Treat their latency as indicative and compare runs on the same
runner type.

## 6. Decisions

**Decided**

- Rust with ONNX Runtime; CPU first.
- The target is 2 vCPU / 4 GB. No smaller model.
- We do not build a vector database. The example uses USearch (open source).
- The model's published config no longer sets a document prompt.

**Open**

1. **A real small VM** for phase 1, if one is wanted beyond shared runners and a capped container on a
   Mac: which provider and CPU?
