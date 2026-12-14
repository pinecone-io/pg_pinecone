//! Bottom-k sampling: give every row a seeded uniform random key and keep the `k` rows with the
//! smallest keys. A uniform sample without replacement, drawn in one pass without knowing the row
//! count, and the same rows whatever order they are offered in.
//!
//! - Keeping the `k` extreme random keys: Efraimidis and Spirakis, "Weighted random sampling with a
//!   reservoir", Information Processing Letters 97(5), 2006 (A-Res with every weight 1).
//! - The `k'` smallest keys of a bottom-`k` sample are a bottom-`k'` sample: Cohen and Kaplan,
//!   "Summarizing data using bottom-k sketches", PODC 2007. So any prefix of
//!   [`BottomK::into_sorted`] is itself a uniform sample.
//!
//! A row's key is the `row`-th draw of the [`SplitMix64`] stream of `(seed, domain)`, computed from
//! the counter, so it depends on nothing but those three values.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::rng::SplitMix64;

const GAMMA: u64 = 0x9E3779B97F4A7C15;

pub(crate) fn key(seed: u64, domain: u64, row: u64) -> u64 {
    SplitMix64::new((seed ^ domain).wrapping_add(row.wrapping_mul(GAMMA))).next_u64()
}

struct Entry<T> {
    key: u64,
    row: u64,
    item: T,
}

impl<T> Entry<T> {
    fn rank(&self) -> (u64, u64) {
        (self.key, self.row)
    }
}

impl<T> PartialEq for Entry<T> {
    fn eq(&self, other: &Self) -> bool {
        self.rank() == other.rank()
    }
}

impl<T> Eq for Entry<T> {}

impl<T> PartialOrd for Entry<T> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for Entry<T> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

/// Ties on the key fall to the row, so the sample depends only on the set of rows offered.
pub(crate) struct BottomK<T> {
    k: usize,
    largest_first: BinaryHeap<Entry<T>>,
}

impl<T> BottomK<T> {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            largest_first: BinaryHeap::with_capacity(k),
        }
    }

    /// `item` is built only for a row kept for now.
    pub(crate) fn offer(&mut self, key: u64, row: u64, item: impl FnOnce() -> T) {
        if self.k == 0 {
            return;
        }
        if self.largest_first.len() == self.k {
            let worst = self.largest_first.peek().expect("k > 0 rows held").rank();
            if (key, row) >= worst {
                return;
            }
            self.largest_first.pop();
        }
        self.largest_first.push(Entry {
            key,
            row,
            item: item(),
        });
    }

    /// By ascending key.
    pub(crate) fn into_sorted(self) -> Vec<(u64, T)> {
        self.largest_first
            .into_sorted_vec()
            .into_iter()
            .map(|e| (e.row, e.item))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEED: u64 = 42;
    const DOMAIN: u64 = 0x5445_5354;

    fn sampled(rows: impl IntoIterator<Item = u64>, k: usize, seed: u64) -> Vec<u64> {
        let mut s = BottomK::new(k);
        for row in rows {
            s.offer(key(seed, DOMAIN, row), row, || ());
        }
        s.into_sorted().into_iter().map(|(row, ())| row).collect()
    }

    #[test]
    fn keeps_the_k_smallest_keys_of_a_full_sort() {
        let n = 1_000u64;
        let mut all: Vec<(u64, u64)> = (0..n).map(|r| (key(SEED, DOMAIN, r), r)).collect();
        all.sort_unstable();
        for k in [0, 1, 10, 999, 1_000, 2_000] {
            let want: Vec<u64> = all.iter().take(k).map(|&(_, r)| r).collect();
            assert_eq!(sampled(0..n, k, SEED), want, "k = {k}");
        }
    }

    #[test]
    fn the_order_rows_arrive_in_does_not_change_the_sample() {
        let forward = sampled(0..500, 37, SEED);
        assert_eq!(sampled((0..500).rev(), 37, SEED), forward);
        let interleaved = (0..500).step_by(2).chain((1..500).step_by(2));
        assert_eq!(sampled(interleaved, 37, SEED), forward);
    }

    #[test]
    fn a_prefix_of_the_sample_is_the_smaller_sample() {
        let big = sampled(0..2_000, 200, SEED);
        for k in [1, 50, 199] {
            assert_eq!(&big[..k], sampled(0..2_000, k, SEED).as_slice(), "k = {k}");
        }
    }

    #[test]
    fn rows_not_kept_never_build_their_item() {
        let mut s = BottomK::new(5);
        let mut built = 0;
        for row in 0..1_000u64 {
            s.offer(row, row, || built += 1);
        }
        assert_eq!(built, 5);
        let kept: Vec<u64> = s.into_sorted().into_iter().map(|(r, ())| r).collect();
        assert_eq!(kept, [0, 1, 2, 3, 4]);
    }

    /// A row's count over many seeds is binomial(trials, k / n); five standard deviations leaves no
    /// room for a fluke across 40 rows.
    #[test]
    fn every_row_is_drawn_with_probability_k_over_n() {
        let (n, k, trials) = (40u64, 8usize, 20_000u64);
        let mut counts = vec![0u64; n as usize];
        for seed in 0..trials {
            for row in sampled(0..n, k, seed) {
                counts[row as usize] += 1;
            }
        }
        let p = k as f64 / n as f64;
        let mean = trials as f64 * p;
        let sd = (trials as f64 * p * (1.0 - p)).sqrt();
        for (row, &c) in counts.iter().enumerate() {
            assert!(
                (c as f64 - mean).abs() < 5.0 * sd,
                "row {row}: {c} draws, expected {mean} +- {sd:.1}"
            );
        }
    }

    #[test]
    fn domains_and_seeds_draw_different_samples() {
        let base = sampled(0..1_000, 50, SEED);
        assert_ne!(sampled(0..1_000, 50, SEED + 1), base);
        let mut other = BottomK::new(50);
        for row in 0..1_000u64 {
            other.offer(key(SEED, DOMAIN ^ 1, row), row, || ());
        }
        let other: Vec<u64> = other.into_sorted().into_iter().map(|(r, ())| r).collect();
        assert_ne!(other, base);
    }
}
