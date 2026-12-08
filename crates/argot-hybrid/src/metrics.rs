//! recall@k, MRR@10, and a bootstrap that resamples whole groups.

pub const KS: [usize; 5] = [1, 3, 5, 10, 30];
/// The relevant document was not retrieved.
pub const MISS: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
pub struct Summary {
    pub recall: [f64; KS.len()],
    pub mrr10: f64,
}

pub fn summarise(ranks: &[usize]) -> Summary {
    let n = ranks.len().max(1) as f64;
    let mut recall = [0f64; KS.len()];
    for (r, k) in recall.iter_mut().zip(KS) {
        *r = ranks.iter().filter(|&&x| x <= k).count() as f64 / n;
    }
    let mrr10 = ranks
        .iter()
        .filter(|&&x| x <= 10)
        .map(|&x| 1.0 / x as f64)
        .sum::<f64>()
        / n;
    Summary { recall, mrr10 }
}

impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (k, r) in KS.iter().zip(self.recall) {
            write!(f, "r@{k} {r:.3}  ")?;
        }
        write!(f, "mrr@10 {:.3}", self.mrr10)
    }
}

/// Rank of the best relevant row in a ranked list: one plus the rows scored strictly higher.
pub fn rank_in(list: &[(u32, f32)], relevant: &[u32]) -> usize {
    let best = list
        .iter()
        .filter(|x| relevant.contains(&x.0))
        .map(|x| x.1)
        .fold(f32::NEG_INFINITY, f32::max);
    if best == f32::NEG_INFINITY {
        return MISS;
    }
    1 + list.iter().filter(|x| x.1 > best).count()
}

/// Rank of the best relevant row among all scores; ties go to the earlier row.
pub fn rank_all(scores: &[f32], relevant: &[u32]) -> usize {
    relevant
        .iter()
        .map(|&r| {
            let s = scores[r as usize];
            1 + scores
                .iter()
                .enumerate()
                .filter(|&(i, &x)| x > s || (x == s && i < r as usize))
                .count()
        })
        .min()
        .unwrap_or(MISS)
}

/// A small deterministic generator (splitmix64), so results repeat without extra crates.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Mean of `a - b` per query and a 95 % interval from resampling groups. `value` turns a rank
/// into the per-query number (a hit at k, or a reciprocal rank).
pub fn paired_interval(
    a: &[usize],
    b: &[usize],
    groups: &[Vec<usize>],
    value: impl Fn(usize) -> f64,
    reps: usize,
    seed: u64,
) -> (f64, f64, f64) {
    let diff: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| value(x) - value(y))
        .collect();
    let mean = diff.iter().sum::<f64>() / diff.len().max(1) as f64;
    let mut rng = Rng::new(seed);
    let mut means: Vec<f64> = (0..reps)
        .map(|_| {
            let (mut sum, mut n) = (0f64, 0usize);
            for _ in 0..groups.len() {
                for &i in &groups[rng.below(groups.len())] {
                    sum += diff[i];
                    n += 1;
                }
            }
            sum / n.max(1) as f64
        })
        .collect();
    means.sort_by(f64::total_cmp);
    let at = |p: f64| means[((p * (reps - 1) as f64).round() as usize).min(reps - 1)];
    (mean, at(0.025), at(0.975))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_and_summary() {
        let list = [(5, 0.9), (7, 0.8), (9, 0.8)];
        assert_eq!(rank_in(&list, &[9]), 2); // a tie counts in the relevant row's favour
        assert_eq!(rank_in(&list, &[1]), MISS);
        assert_eq!(rank_all(&[0.1, 0.9, 0.9], &[2]), 2); // the tie goes to the earlier row
        let s = summarise(&[1, 4, MISS, 20]);
        assert_eq!(s.recall[0], 0.25);
        assert_eq!(s.recall[3], 0.5);
        assert!((s.mrr10 - (1.0 + 0.25) / 4.0).abs() < 1e-12);
    }

    #[test]
    fn interval_brackets_a_constant_difference() {
        let groups: Vec<Vec<usize>> = (0..10).map(|i| vec![i]).collect();
        let a = vec![1; 10];
        let b = vec![MISS; 10];
        let (m, lo, hi) =
            paired_interval(&a, &b, &groups, |r| f64::from(u8::from(r <= 10)), 200, 1);
        assert_eq!((m, lo, hi), (1.0, 1.0, 1.0));
    }
}
