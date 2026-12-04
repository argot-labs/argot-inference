# Search with USearch

Embeds documents with `argot-embed`, indexes them with
[USearch](https://github.com/unum-cloud/USearch) (Apache-2.0) and answers queries. USearch is
compiled from source, so this example needs a C++ compiler; the server does not.

From the repository root:

```bash
scripts/fetch_model.sh
export ORT_DYLIB_PATH=$(scripts/fetch_onnxruntime.sh)
cargo run --release --manifest-path examples/usearch/Cargo.toml -- \
  model examples/usearch/sample/docs.jsonl examples/usearch/sample/queries.jsonl
```

It prints the best three documents for each query and recall@10, once from the index and once from
an exact scan of the same vectors. The sample texts are made up.

## Set the search width

USearch's default search width (`expansion_search` 64) is too narrow for this model. On the
1,490-question benchmark over 35,110 chunks (2026-12-04, vectors from the int8 model stored as `F32`,
same index settings, measured through USearch's Python package):

| search | recall@10 | shared with the exact top 10 | search time, p50 |
|---|---|---|---|
| exact scan | .699 | 100 % | 17 ms |
| approximate, width 64 (USearch default) | .687 | 98.3 % | 0.5 ms |
| approximate, width 128 | .692 | 99.1 % | 0.9 ms |
| **approximate, width 256 (used here)** | **.696** | 99.9 % | 1.5 ms |

Times are from an Apple M1 Pro under load; compare them with each other only. Storing vectors as
`I8` halves the index (68 MB against 135 MB) but caps recall near .692 at width 256.

Using the HTTP server instead of the library works the same way: get vectors from `/v1/embeddings`
(`"input_type": "query"` for queries only) and add them to a USearch index in your own language.
