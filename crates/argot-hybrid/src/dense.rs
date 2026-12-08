//! Vectors in memory, exact search, and a raw file format so vectors are encoded once.

use std::io::{Read, Write};

/// Row-major `f32` vectors, normalised to unit length so a dot product is the cosine.
pub struct Vectors {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl Vectors {
    pub fn new(dim: usize, mut data: Vec<f32>) -> Self {
        for row in data.chunks_exact_mut(dim) {
            let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|x| *x /= norm);
        }
        Self { dim, data }
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.dim
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    /// A file of little-endian `f32` values, `rows` rows; the width follows from the size.
    pub fn read(path: &str, rows: usize) -> Result<Self, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("{path}: {e}"))?;
        if rows == 0 || bytes.len() % (4 * rows) != 0 {
            return Err(format!(
                "{path}: {} bytes is not {rows} rows of f32",
                bytes.len()
            ));
        }
        let data: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        Ok(Self::new(data.len() / rows, data))
    }

    pub fn write(&self, path: &str) -> Result<(), String> {
        let bytes: Vec<u8> = self.data.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::File::create(path)
            .and_then(|mut f| f.write_all(&bytes))
            .map_err(|e| format!("{path}: {e}"))
    }

    /// Cosine with every row.
    pub fn scores(&self, query: &[f32]) -> Vec<f32> {
        self.data
            .chunks_exact(self.dim)
            .map(|d| d.iter().zip(query).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// The best `k` rows for one query, best first.
pub fn search(docs: &Vectors, query: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut hits: Vec<(u32, f32)> = docs
        .scores(query)
        .into_iter()
        .enumerate()
        .map(|(i, s)| (i as u32, s))
        .collect();
    crate::bm25::top(&mut hits, k);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_search() {
        let v = Vectors::new(2, vec![1.0, 0.0, 0.0, 3.0, 1.0, 1.0]);
        let path =
            std::env::temp_dir().join(format!("argot-hybrid-test-{}.f32", std::process::id()));
        let path = path.to_str().unwrap();
        v.write(path).unwrap();
        let back = Vectors::read(path, 3).unwrap();
        std::fs::remove_file(path).ok();
        assert_eq!(back.dim, 2);
        assert!((back.row(1)[1] - 1.0).abs() < 1e-6);
        let hits = search(&back, &[0.0, 1.0], 2);
        assert_eq!(hits[0].0, 1);
        assert_eq!(hits[1].0, 2);
        assert!(Vectors::read(path, 3).is_err());
    }
}
