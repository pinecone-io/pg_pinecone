//! Per-value partitions (internal issue 160, prototype): a second copy of the records of each small
//! filter value, grouped by value, so a filtered scan of that value reads only its records ("mode P").
//! Built only with the `partition_threshold` reloption (default 0: none).
//!
//! A value is partitioned when its build-time count is at most `threshold x total`. [`partitioned`]
//! decides it from the stats page alone, the same at build and at scan: a top-256 value by its count,
//! any other always, since its count is at most `total / 257` and the reloption's floor is 1/257.
//!
//! **Layout.** `n_buckets` chains of format-4 list pages, bucket `hash(value) mod n_buckets`. Each page
//! holds records of one list, whose number sits at [`LIST_OFFSET`] in the padding before the codes (a
//! code is relative to its list's centroid); a bucket's pages are contiguous and ordered by list, so a
//! scan prepares the query once per run. Then the bucket directory: `n_buckets` little-endian `u32`
//! heads. The stats page records [`Info`].
//!
//! **Prototype limits:** inserts into a partitioned index are refused, so VACUUM can leave partitions
//! as they are: a dead row's TID drops out at the rescore's visibility check and no TID is reused.

use super::{metapage, pages, stats::FilterStats};

pub(crate) const LIST_OFFSET: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Info {
    pub(crate) threshold: f32,
    pub(crate) n_buckets: u32,
    pub(crate) dir_start: u32,
}

pub(crate) fn partitioned(stats: &FilterStats, info: &Info, value: i64) -> bool {
    match stats.entries.iter().find(|&&(v, _)| v == value) {
        // The threshold is an f32: without the tolerance, 2 % of 1,000 rows is 19.99999.
        Some(&(_, count)) => {
            count as f64 <= info.threshold as f64 * stats.total as f64 * (1.0 + 1e-6)
        }
        None => true,
    }
}

pub(crate) fn bucket_of(value: i64, n_buckets: u32) -> u32 {
    let mut x = value as u64;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) % u64::from(n_buckets.max(1))) as u32
}

/// About eight pages a bucket.
pub(crate) fn bucket_count(rows: usize, capacity: usize) -> u32 {
    (rows / (capacity * 8).max(1)).clamp(1, 1 << 16) as u32
}

pub(crate) fn dir_entries_per_page() -> usize {
    metapage::usable_page_bytes() / 4
}

/// The block holding bucket `b`'s head, and the head's offset in it.
pub(crate) fn dir_slot(info: &Info, b: u32) -> (u32, usize) {
    let per = dir_entries_per_page();
    (info.dir_start + b / per as u32, (b as usize % per) * 4)
}

pub(crate) fn page_list(contents: &[u8]) -> u32 {
    pages::read_u32(contents, LIST_OFFSET)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(entries: Vec<(i64, u32)>, total: u32) -> FilterStats {
        FilterStats {
            entries,
            null_count: 0,
            residual_count: 0,
            residual_distinct: 0,
            total,
            partition: None,
        }
    }

    #[test]
    fn a_top_value_is_partitioned_by_its_count_any_other_always() {
        let info = Info {
            threshold: 0.02,
            n_buckets: 4,
            dir_start: 9,
        };
        let s = stats(vec![(1, 500), (2, 20)], 1_000);
        assert!(!partitioned(&s, &info, 1), "50 % is above 2 %");
        assert!(partitioned(&s, &info, 2), "2 % is at it");
        assert!(partitioned(&s, &info, 3), "outside the top values");
    }

    #[test]
    fn buckets_spread_values_and_stay_in_range() {
        let n = 97;
        let mut seen = vec![0u32; n as usize];
        for v in 0..10_000i64 {
            let b = bucket_of(v, n);
            assert!(b < n);
            seen[b as usize] += 1;
        }
        assert!(seen.iter().all(|&c| (50..160).contains(&c)), "{seen:?}");
        assert_eq!(bucket_of(-5, 1), 0);
    }

    #[test]
    fn a_head_sits_in_the_directory_page_its_bucket_number_says() {
        let info = Info {
            threshold: 0.02,
            n_buckets: 5_000,
            dir_start: 100,
        };
        let per = dir_entries_per_page() as u32;
        assert_eq!(dir_slot(&info, 0), (100, 0));
        assert_eq!(dir_slot(&info, per - 1), (100, (per as usize - 1) * 4));
        assert_eq!(dir_slot(&info, per), (101, 0));
        assert_eq!(bucket_count(10, 64), 1);
        assert_eq!(bucket_count(100_000_000, 64), 1 << 16);
    }
}
