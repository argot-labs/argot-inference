//! Merging a dense list and a lexical list into one ranking.
//!
//! Both lists are (row, score), best first. Only the first `dense_depth` and `lexical_depth`
//! entries are used, so the result depends on those depths: keep them when you compare numbers.

/// How scores from the two lists are put on one scale before mixing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Norm {
    /// subtract the mean, divide by the standard deviation
    Z,
    /// map the lowest to 0 and the highest to 1
    MinMax,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// `dense_weight * dense + (1 - dense_weight) * lexical` on normalised scores. A candidate
    /// missing from one list gets that list's lowest score.
    Score { dense_weight: f32, norm: Norm },
    /// reciprocal rank fusion: `1 / (k + rank)` from the dense list plus
    /// `lexical_weight / (k + rank)` from the lexical list, ranks counted from 0.
    Rrf { k: f32, lexical_weight: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fusion {
    pub method: Method,
    pub dense_depth: usize,
    pub lexical_depth: usize,
}

impl Default for Fusion {
    /// Measured on the artha-embed benchmark (2026-12-08); `argot-hybrid tune` finds yours.
    fn default() -> Self {
        Self {
            method: Method::Score {
                dense_weight: 0.6,
                norm: Norm::Z,
            },
            dense_depth: 200,
            lexical_depth: 200,
        }
    }
}

impl std::fmt::Display for Fusion {
    /// The command-line flags that select this fusion.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.method {
            Method::Score { dense_weight, norm } => write!(
                f,
                "--fusion score --dense-weight {dense_weight} --norm {}",
                if norm == Norm::Z { "z" } else { "minmax" }
            )?,
            Method::Rrf { k, lexical_weight } => write!(
                f,
                "--fusion rrf --rrf-k {k} --lexical-weight {lexical_weight}"
            )?,
        }
        write!(
            f,
            " --dense-depth {} --lexical-depth {}",
            self.dense_depth, self.lexical_depth
        )
    }
}

fn normalise(values: &mut [f32], norm: Norm) {
    let n = values.len() as f32;
    match norm {
        Norm::Z => {
            let mean = values.iter().sum::<f32>() / n;
            let sd = (values.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n).sqrt();
            values
                .iter_mut()
                .for_each(|v| *v = (*v - mean) / (sd + 1e-9));
        }
        Norm::MinMax => {
            let lo = values.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            values
                .iter_mut()
                .for_each(|v| *v = (*v - lo) / (hi - lo + 1e-9));
        }
    }
}

/// One ranking from the two lists, best first.
pub fn fuse(dense: &[(u32, f32)], lexical: &[(u32, f32)], fusion: &Fusion) -> Vec<(u32, f32)> {
    let dense = &dense[..dense.len().min(fusion.dense_depth)];
    let lexical = &lexical[..lexical.len().min(fusion.lexical_depth)];
    // candidates in first-seen order: dense first
    let mut rows: Vec<u32> = Vec::with_capacity(dense.len() + lexical.len());
    let mut slot = std::collections::HashMap::with_capacity(dense.len() + lexical.len());
    for &(row, _) in dense.iter().chain(lexical) {
        slot.entry(row).or_insert_with(|| {
            rows.push(row);
            rows.len() - 1
        });
    }
    let mut out: Vec<(u32, f32)> = rows.iter().map(|&r| (r, 0.0)).collect();
    match fusion.method {
        Method::Rrf { k, lexical_weight } => {
            for (rank, &(row, _)) in dense.iter().enumerate() {
                out[slot[&row]].1 += 1.0 / (k + rank as f32);
            }
            for (rank, &(row, _)) in lexical.iter().enumerate() {
                out[slot[&row]].1 += lexical_weight / (k + rank as f32);
            }
        }
        Method::Score { dense_weight, norm } => {
            for (list, weight) in [(dense, dense_weight), (lexical, 1.0 - dense_weight)] {
                if list.is_empty() {
                    continue;
                }
                let lowest = list.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
                let mut values = vec![lowest; rows.len()];
                for &(row, score) in list {
                    values[slot[&row]] = score;
                }
                normalise(&mut values, norm);
                for (o, v) in out.iter_mut().zip(values) {
                    o.1 += weight * v;
                }
            }
        }
    }
    // stable: equal scores keep first-seen order
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_adds_reciprocal_ranks() {
        let f = Fusion {
            method: Method::Rrf {
                k: 1.0,
                lexical_weight: 1.0,
            },
            ..Fusion::default()
        };
        let out = fuse(&[(1, 0.9), (2, 0.8)], &[(2, 5.0), (3, 4.0)], &f);
        // row 2: 1/2 + 1/1; row 1: 1/1; row 3: 1/2
        assert_eq!(out.iter().map(|x| x.0).collect::<Vec<_>>(), [2, 1, 3]);
        assert!((out[0].1 - 1.5).abs() < 1e-6);
    }

    #[test]
    fn score_fusion_fills_missing_with_the_lowest() {
        let f = Fusion {
            method: Method::Score {
                dense_weight: 0.5,
                norm: Norm::MinMax,
            },
            ..Fusion::default()
        };
        // dense: 1 high, 2 low; lexical only knows 2, strongly
        let out = fuse(&[(1, 0.9), (2, 0.5)], &[(2, 10.0), (3, 2.0)], &f);
        let score = |row| out.iter().find(|x| x.0 == row).unwrap().1;
        // row 2: dense 0 (lowest) + lexical 1 -> 0.5; row 1: dense 1 + lexical 0 -> 0.5; row 3: 0
        assert!((score(2) - 0.5).abs() < 1e-4 && (score(1) - 0.5).abs() < 1e-4);
        assert!(score(3).abs() < 1e-4);
        // depth cuts lists before fusing
        let shallow = Fusion {
            lexical_depth: 1,
            ..f
        };
        assert!(fuse(&[(1, 0.9)], &[(2, 1.0), (3, 0.5)], &shallow)
            .iter()
            .all(|x| x.0 != 3));
    }

    #[test]
    fn flags_round_trip_in_text() {
        assert_eq!(
            Fusion::default().to_string(),
            "--fusion score --dense-weight 0.6 --norm z --dense-depth 200 --lexical-depth 200"
        );
    }
}
