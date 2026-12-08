//! Choosing BM25 and fusion settings on your own labelled queries, honestly: settings are picked
//! on some folds and scored on the fold left out, so the reported gain is not fitted to the
//! questions it is measured on.

use crate::bm25::{Analyzer, Index, Params};
use crate::fusion::{fuse, Fusion, Method, Norm};
use crate::metrics::{rank_in, Rng};

/// One combination the tuner tries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Setting {
    pub stopwords: bool,
    pub weights: [f32; 3],
    pub fusion: Fusion,
}

impl std::fmt::Display for Setting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let w = self.weights;
        write!(
            f,
            "{} --field-weights {},{},{}",
            self.fusion, w[0], w[1], w[2]
        )?;
        if !self.stopwords {
            write!(f, " --no-stopwords")?;
        }
        Ok(())
    }
}

/// Field weights (title, section, text) worth trying.
pub const FIELD_WEIGHTS: [[f32; 3]; 6] = [
    [1.0, 1.0, 1.0],
    [3.0, 1.0, 1.0],
    [3.0, 3.0, 1.0],
    [2.0, 0.5, 1.0],
    [3.0, 1.0, 0.6],
    [1.0, 3.0, 0.6],
];

/// Every setting the tuner scores.
pub fn grid(dense_depth: usize, lexical_depth: usize) -> Vec<Setting> {
    let mut methods = Vec::new();
    for norm in [Norm::Z, Norm::MinMax] {
        for dense_weight in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] {
            methods.push(Method::Score { dense_weight, norm });
        }
    }
    for k in [10.0, 20.0, 40.0, 60.0] {
        for lexical_weight in [0.2, 0.3, 0.5, 0.7, 1.0] {
            methods.push(Method::Rrf { k, lexical_weight });
        }
    }
    let mut out = Vec::new();
    for stopwords in [true, false] {
        for weights in FIELD_WEIGHTS {
            for &method in &methods {
                out.push(Setting {
                    stopwords,
                    weights,
                    fusion: Fusion {
                        method,
                        dense_depth,
                        lexical_depth,
                    },
                });
            }
        }
    }
    out
}

/// What tuning optimises.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Objective {
    Recall(usize),
    Mrr10,
}

impl Objective {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "mrr@10" => Ok(Self::Mrr10),
            _ => s
                .strip_prefix("r@")
                .and_then(|k| k.parse().ok())
                .filter(|&k| k > 0)
                .map(Self::Recall)
                .ok_or_else(|| format!("--objective: r@K or mrr@10, not {s}")),
        }
    }

    fn value(self, rank: usize) -> f64 {
        match self {
            Self::Recall(k) => f64::from(u8::from(rank <= k)),
            Self::Mrr10 => {
                if rank <= 10 {
                    1.0 / rank as f64
                } else {
                    0.0
                }
            }
        }
    }
}

/// Ranks of the relevant document for every query under every setting: `ranks[setting][query]`.
pub fn rank_matrix(
    settings: &[Setting],
    dense: &[Vec<(u32, f32)>],
    queries: &[String],
    relevant: &[Vec<u32>],
    index: &Index,
) -> Vec<Vec<usize>> {
    let lexical_depth = settings
        .iter()
        .map(|s| s.fusion.lexical_depth)
        .max()
        .unwrap_or(0);
    let analyzers = [Analyzer::new(true), Analyzer::new(false)];
    let terms: Vec<[Vec<String>; 2]> = queries
        .iter()
        .map(|q| [analyzers[0].query_terms(q), analyzers[1].query_terms(q)])
        .collect();
    let mut ranks = vec![vec![0usize; queries.len()]; settings.len()];
    // lexical lists depend only on (stopwords, weights): compute each once
    let mut variants: Vec<(bool, [f32; 3])> = Vec::new();
    for s in settings {
        if !variants.contains(&(s.stopwords, s.weights)) {
            variants.push((s.stopwords, s.weights));
        }
    }
    let lists: Vec<Vec<Vec<(u32, f32)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = variants
            .iter()
            .map(|&(stopwords, weights)| {
                let terms = &terms;
                scope.spawn(move || {
                    let params = Params {
                        weights,
                        ..Params::default()
                    };
                    let which = usize::from(!stopwords);
                    terms
                        .iter()
                        .map(|t| index.search(&t[which], &params, lexical_depth))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("bm25 thread"))
            .collect()
    });
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = settings.len().div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        for (out, part) in ranks.chunks_mut(per).zip(settings.chunks(per)) {
            let (lists, variants) = (&lists, &variants);
            scope.spawn(move || {
                for (row, s) in out.iter_mut().zip(part) {
                    let v = variants
                        .iter()
                        .position(|&x| x == (s.stopwords, s.weights))
                        .expect("variant");
                    for (q, r) in row.iter_mut().enumerate() {
                        *r = rank_in(&fuse(&dense[q], &lists[v][q], &s.fusion), &relevant[q]);
                    }
                }
            });
        }
    });
    ranks
}

/// Folds that keep each group whole, shuffled with a fixed seed.
pub fn folds(groups: &[String], k: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<&String> = Vec::new();
    for g in groups {
        if !order.contains(&g) {
            order.push(g);
        }
    }
    let mut rng = Rng::new(seed);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i + 1));
    }
    let fold_of: std::collections::HashMap<&String, usize> =
        order.iter().enumerate().map(|(i, g)| (*g, i % k)).collect();
    groups.iter().map(|g| fold_of[g]).collect()
}

fn best_setting(ranks: &[Vec<usize>], rows: &[usize], objective: Objective) -> usize {
    let score = |s: usize| {
        let main: f64 = rows.iter().map(|&q| objective.value(ranks[s][q])).sum();
        let tie: f64 = rows
            .iter()
            .map(|&q| Objective::Mrr10.value(ranks[s][q]))
            .sum();
        main + 1e-3 * tie
    };
    (0..ranks.len())
        .max_by(|&a, &b| score(a).total_cmp(&score(b)).then(b.cmp(&a)))
        .unwrap_or(0)
}

pub struct Tuned {
    /// rank per query, each scored with settings chosen without its fold
    pub out_of_fold: Vec<usize>,
    /// the setting chosen for each fold
    pub per_fold: Vec<usize>,
    /// the setting chosen on all queries: what to use from now on
    pub chosen: usize,
}

pub fn cross_validate(
    ranks: &[Vec<usize>],
    fold: &[usize],
    k: usize,
    objective: Objective,
) -> Tuned {
    let n = fold.len();
    let mut out_of_fold = vec![0usize; n];
    let mut per_fold = Vec::new();
    for f in 0..k {
        let train: Vec<usize> = (0..n).filter(|&q| fold[q] != f).collect();
        let s = best_setting(ranks, &train, objective);
        per_fold.push(s);
        for q in (0..n).filter(|&q| fold[q] == f) {
            out_of_fold[q] = ranks[s][q];
        }
    }
    let all: Vec<usize> = (0..n).collect();
    Tuned {
        out_of_fold,
        per_fold,
        chosen: best_setting(ranks, &all, objective),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_keep_groups_together() {
        let groups: Vec<String> = ["a", "b", "a", "c", "b", "d"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let f = folds(&groups, 2, 7);
        assert_eq!(f[0], f[2]);
        assert_eq!(f[1], f[4]);
        assert!(f.iter().all(|&x| x < 2));
    }

    #[test]
    fn cross_validation_picks_on_other_folds() {
        // setting 1 is better everywhere
        let ranks = vec![vec![20, 20, 20, 20], vec![1, 1, 1, 1]];
        let t = cross_validate(&ranks, &[0, 1, 0, 1], 2, Objective::Recall(10));
        assert_eq!(t.chosen, 1);
        assert_eq!(t.out_of_fold, [1, 1, 1, 1]);
        assert_eq!(Objective::parse("r@3").unwrap(), Objective::Recall(3));
        assert!(Objective::parse("r@0").is_err());
    }

    #[test]
    fn grid_has_every_combination_once() {
        let g = grid(200, 200);
        assert_eq!(g.len(), 2 * FIELD_WEIGHTS.len() * (14 + 20));
        assert!(g.contains(&Setting {
            stopwords: true,
            weights: [1.0, 1.0, 1.0],
            fusion: Fusion::default()
        }));
    }
}
