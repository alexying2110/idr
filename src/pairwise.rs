//! numpy-compatible summation and the global IDR (prefix means).
//!
//! **Summation order matters for bit-identical output.** numpy sums float64 with a pairwise
//! tree (`pairwise_sum` in numpy/_core/src/umath/loops_utils.h.src). numpy 1.21 (the
//! version the original ran with in production) additionally fed reductions through the
//! iterator in buffers of 8192 elements, accumulating the per-buffer pairwise sums left to
//! right; numpy 2.x sums the whole contiguous array as one pairwise tree. Results differ in
//! the last bits for arrays > 8192 elements, which changed ~17% of IDR output lines in the
//! 6th decimal on a 100k-peak run. `legacy_sum` reproduces numpy 1.21 exactly, so the
//! output no longer depends on the installed numpy.
//!
//! The original computes the global IDR as
//!     IDR[i] = mean(sorted_local_idr[:rank_max(i)])
//! one numpy `.mean()` per peak, which is O(N^2). numpy's float64 `sum`/`mean` uses a
//! specific pairwise summation tree (`pairwise_sum` in numpy/_core/src/umath/loops_utils.h.src),
//! so a running cumulative sum would give different bits. Here every prefix is summed with
//! the *same* tree, but subtrees shared between prefixes are memoised, which makes the whole
//! computation ~O(N log N) and bit-identical to numpy (verified against numpy 1.21 and 2.x).

use std::collections::HashMap;

const PW_BLOCKSIZE: usize = 128;

/// numpy's `pairwise_sum` for a contiguous slice (no memoisation).
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= PW_BLOCKSIZE {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let n2 = split_point(n);
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

#[inline]
fn split_point(n: usize) -> usize {
    let n2 = n / 2;
    n2 - n2 % 8
}

/// Buffer size of numpy 1.21's reduction iterator (NPY_BUFSIZE).
pub const NPY_BUFSIZE: usize = 8192;

/// `arr.sum()` as computed by numpy 1.21 for a contiguous float64 array.
pub fn legacy_sum(a: &[f64]) -> f64 {
    let mut acc = 0.0;
    for chunk in a.chunks(NPY_BUFSIZE) {
        acc += pairwise_sum(chunk);
    }
    acc
}

/// `arr.mean()` as computed by numpy 1.21 (sum / n).
pub fn legacy_mean(a: &[f64]) -> f64 {
    legacy_sum(a) / a.len() as f64
}

/// Pairwise sums of many prefixes of one array, sharing subtrees.
struct PrefixSummer<'a> {
    a: &'a [f64],
    memo: HashMap<(usize, usize), f64>,
}

impl<'a> PrefixSummer<'a> {
    fn sum(&mut self, lo: usize, n: usize) -> f64 {
        if n <= PW_BLOCKSIZE {
            return pairwise_sum(&self.a[lo..lo + n]);
        }
        if let Some(&v) = self.memo.get(&(lo, n)) {
            return v;
        }
        let n2 = split_point(n);
        let v = self.sum(lo, n2) + self.sum(lo + n2, n - n2);
        self.memo.insert((lo, n), v);
        v
    }
}

/// Global IDR for an ascending-sorted local-IDR array.
///
/// For each position `i`, `rank` is the 1-based index of the last element equal to
/// `sorted[i]` (scipy `rankdata(method='max')`), and the result is
/// `legacy_mean(sorted[..rank])`, exactly as numpy 1.21's `sorted[:rank].mean()`.
pub fn global_idr_sorted(sorted: &[f64]) -> Vec<f64> {
    let n = sorted.len();
    let mut out = vec![0.0; n];
    let mut summer = PrefixSummer { a: sorted, memo: HashMap::new() };
    // running sum of the complete 8192-element buffers before the current prefix end
    let mut full_chunks_sum = 0.0;
    let mut full_chunks = 0;
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && sorted[end] == sorted[start] {
            end += 1;
        }
        while (full_chunks + 1) * NPY_BUFSIZE <= end {
            full_chunks_sum += summer.sum(full_chunks * NPY_BUFSIZE, NPY_BUFSIZE);
            full_chunks += 1;
        }
        let tail_start = full_chunks * NPY_BUFSIZE;
        let total = if end > tail_start {
            full_chunks_sum + summer.sum(tail_start, end - tail_start)
        } else {
            full_chunks_sum
        };
        let mean = total / end as f64;
        out[start..end].fill(mean);
        start = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_sums_are_plain_left_to_right() {
        assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
        assert_eq!(pairwise_sum(&[]), 0.0);
    }

    #[test]
    fn prefix_memo_matches_direct() {
        let a: Vec<f64> = (0..3000).map(|i| ((i * 7919) % 1000) as f64 / 997.0 + 1e-6).collect();
        let mut s = PrefixSummer { a: &a, memo: HashMap::new() };
        for n in [1, 7, 8, 127, 128, 129, 1000, 2047, 3000] {
            assert_eq!(s.sum(0, n).to_bits(), pairwise_sum(&a[..n]).to_bits());
        }
    }

    #[test]
    fn global_idr_matches_legacy_mean() {
        let a: Vec<f64> = (0..30000).map(|i| 1e-6 + (i as f64 / 30000.0).powi(3)).collect();
        let g = global_idr_sorted(&a);
        for n in [1, 100, 8191, 8192, 8193, 16384, 20000, 30000] {
            assert_eq!(g[n - 1].to_bits(), legacy_mean(&a[..n]).to_bits(), "n={}", n);
        }
    }

    #[test]
    fn ties_share_value() {
        let v = global_idr_sorted(&[0.1, 0.2, 0.2, 0.5]);
        assert_eq!(v[1], v[2]);
        assert_eq!(v[1], (0.1 + 0.2 + 0.2) / 3.0);
        assert_eq!(v[3], 1.0 / 4.0);
    }
}
