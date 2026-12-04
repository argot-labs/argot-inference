//! Maximum-inner-product search over unit vectors: a sign-bit first pass, then an exact rescore.
//!
//! Not used by the embedding server; vectors normally live in a vector database. Kept for small
//! in-process indexes and as a building block (picking the best rows of an output layer is the
//! same problem).
//!
//! The first pass keeps the `shortlist` rows closest to the query in Hamming distance over one
//! sign bit per dimension; only those are scored exactly. It is approximate: raise `shortlist`
//! for results closer to a full scan.

pub const DEFAULT_SHORTLIST: usize = 200;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// `dim` is zero, or the data is not a whole number of rows.
    Shape,
    /// The query length differs from the index dimension.
    QueryLength,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Shape => "data is not a whole number of rows",
            Error::QueryLength => "query length differs from the index",
        })
    }
}

impl std::error::Error for Error {}

pub struct Index {
    dim: usize,
    words: usize,
    bits: Vec<u64>,
    docs: Vec<f32>,
}

fn pack(v: &[f32], out: &mut [u64]) {
    for (j, x) in v.iter().enumerate() {
        if *x > 0.0 {
            out[j / 64] |= 1 << (j % 64);
        }
    }
}

/// Eight independent sums let the compiler use SIMD without `unsafe`.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a8, a_tail), (b8, b_tail)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = a_tail.iter().zip(b_tail).map(|(x, y)| x * y).sum();
    let mut sums = [0.0f32; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum::<f32>() + tail
}

/// Rows within the `limit` smallest distances, in row order. A count per distance keeps the cost
/// flat as `limit` grows.
fn shortlist(distances: impl Iterator<Item = (u32, usize)>, max: usize, limit: usize) -> Vec<u32> {
    let mut count = vec![0usize; max + 1];
    let mut threshold = max;
    let mut held = 0;
    let mut seen: Vec<(u32, usize)> = Vec::new();
    for (row, d) in distances {
        if d > threshold {
            continue;
        }
        seen.push((row, d));
        count[d] += 1;
        held += 1;
        while held - count[threshold] >= limit {
            held -= count[threshold];
            threshold -= 1;
        }
    }
    let below = seen.iter().filter(|(_, d)| *d < threshold).count();
    let mut at_threshold = limit.saturating_sub(below);
    seen.into_iter()
        .filter(|&(_, d)| {
            if d == threshold && at_threshold > 0 {
                at_threshold -= 1;
                return true;
            }
            d < threshold
        })
        .map(|(row, _)| row)
        .collect()
}

impl Index {
    /// Takes ownership of `docs`, `dim` values per row.
    pub fn new(docs: Vec<f32>, dim: usize) -> Result<Self, Error> {
        if dim == 0 || !docs.len().is_multiple_of(dim) || docs.len() / dim > u32::MAX as usize {
            return Err(Error::Shape);
        }
        let words = dim.div_ceil(64);
        let mut bits = vec![0u64; docs.len() / dim * words];
        for (row, out) in docs.chunks_exact(dim).zip(bits.chunks_exact_mut(words)) {
            pack(row, out);
        }
        Ok(Index {
            dim,
            words,
            bits,
            docs,
        })
    }

    pub fn len(&self) -> usize {
        self.docs.len() / self.dim
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Up to `k` (row, score) pairs, best first.
    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u32, f32)>, Error> {
        self.search_filtered(query, k, DEFAULT_SHORTLIST, |_| true)
    }

    /// As `search`, over the rows `keep` accepts. The filter applies to the first pass, so a
    /// filtered search still returns `k` results when enough rows qualify.
    pub fn search_filtered(
        &self,
        query: &[f32],
        k: usize,
        shortlist_len: usize,
        keep: impl Fn(usize) -> bool,
    ) -> Result<Vec<(u32, f32)>, Error> {
        if query.len() != self.dim {
            return Err(Error::QueryLength);
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut q = vec![0u64; self.words];
        pack(query, &mut q);
        let distances = self
            .bits
            .chunks_exact(self.words)
            .enumerate()
            .filter(|(row, _)| keep(*row))
            .map(|(row, bits)| {
                let d: u32 = bits.iter().zip(&q).map(|(a, b)| (a ^ b).count_ones()).sum();
                (row as u32, d as usize)
            });
        let candidates = shortlist(distances, self.dim, shortlist_len.max(k));
        let mut hits: Vec<(u32, f32)> = candidates
            .into_iter()
            .map(|row| {
                let start = row as usize * self.dim;
                (row, dot(query, &self.docs[start..start + self.dim]))
            })
            .collect();
        // total_cmp: a NaN in the query orders somewhere instead of panicking
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(k);
        Ok(hits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// splitmix64, mapped to -1..1
    fn random(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn unit(mut v: Vec<f32>) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.iter_mut().for_each(|x| *x /= n);
        v
    }

    #[test]
    fn close_to_exact_on_clustered_data() {
        // real embeddings cluster; uniform noise is the worst case for a sign-bit pass
        let (n, dim, k) = (5_000, 128, 10);
        let mut s = 42u64;
        let centres: Vec<Vec<f32>> = (0..40)
            .map(|_| (0..dim).map(|_| random(&mut s)).collect())
            .collect();
        let near = |c: &[f32], s: &mut u64| unit(c.iter().map(|x| x + 0.6 * random(s)).collect());
        let docs: Vec<f32> = (0..n)
            .flat_map(|i| near(&centres[i % 40], &mut s))
            .collect();
        let index = Index::new(docs.clone(), dim).unwrap();
        let mut overlap = 0;
        for t in 0..50 {
            let q = near(&centres[t % 40], &mut s);
            let mut exact: Vec<(u32, f32)> = (0..n)
                .map(|i| (i as u32, dot(&q, &docs[i * dim..(i + 1) * dim])))
                .collect();
            exact.sort_by(|a, b| b.1.total_cmp(&a.1));
            let got = index.search(&q, k).unwrap();
            overlap += got
                .iter()
                .filter(|(i, _)| exact[..k].iter().any(|(j, _)| j == i))
                .count();
        }
        assert!(overlap >= 450, "found {overlap} of 500 true neighbours");
    }

    #[test]
    fn shortlist_matches_a_full_sort() {
        let mut s = 7u64;
        for limit in [1, 3, 10, 64] {
            let d: Vec<usize> = (0..500)
                .map(|_| ((random(&mut s) + 1.0) * 20.0) as usize)
                .collect();
            let mut want: Vec<(usize, u32)> =
                d.iter().enumerate().map(|(i, &x)| (x, i as u32)).collect();
            want.sort_unstable();
            let mut want: Vec<u32> = want.into_iter().take(limit).map(|(_, i)| i).collect();
            want.sort_unstable();
            let got = shortlist(d.iter().enumerate().map(|(i, &x)| (i as u32, x)), 64, limit);
            assert_eq!(got, want, "limit {limit}");
        }
    }

    #[test]
    fn dimensions_not_divisible_by_eight_are_scored_in_full() {
        let index = Index::new(vec![1.0; 12], 12).unwrap();
        assert_eq!(index.search(&[1.0; 12], 1).unwrap(), vec![(0, 12.0)]);
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        assert_eq!(Index::new(vec![1.0; 10], 4).err(), Some(Error::Shape));
        let index = Index::new(vec![1.0; 16], 4).unwrap();
        assert_eq!(index.search(&[1.0; 3], 1), Err(Error::QueryLength));
        assert_eq!(index.search(&[f32::NAN; 4], 2).unwrap().len(), 2);
        assert!(index.search(&[1.0; 4], 0).unwrap().is_empty());
    }

    #[test]
    fn filter_applies_before_the_shortlist() {
        let docs: Vec<f32> = (0..100).flat_map(|_| [1.0, 0.0]).collect();
        let index = Index::new(docs, 2).unwrap();
        let hits = index
            .search_filtered(&[1.0, 0.0], 3, 3, |row| row >= 97)
            .unwrap();
        assert_eq!(
            hits.iter().map(|h| h.0).collect::<Vec<_>>(),
            vec![97, 98, 99]
        );
    }
}
