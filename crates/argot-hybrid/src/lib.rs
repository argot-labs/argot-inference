//! Hybrid search for argot-inference: BM25 over a document's title, section and text, fused with
//! dense (embedding) scores.
//!
//! Nothing here stores vectors or runs a service. It ranks lists: dense hits from any vector
//! database, lexical hits from this BM25 or any other full-text index, and the fusion that merges
//! them. The `argot-hybrid` command uses it to measure and tune the fusion on your own documents.

pub mod bm25;
pub mod data;
pub mod dense;
pub mod fusion;
pub mod metrics;
pub mod tune;
