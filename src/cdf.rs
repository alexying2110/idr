//! Inverse CDF of the marginal Gaussian mixture used by the IDR copula model.
//!
//! The marginal of each replicate's latent value is
//!     G(x) = lambda * Phi((x - mu) / sigma) + (1 - lambda) * Phi(x)
//! and the "pseudo values" are G^-1((rank + 1) / (N + 1)).
//!
//! Everything here is a line-by-line port of `idr/inv_cdf.pyx` (v2.0.4.2) **including the
//! floating-point evaluation order of the compiled original**, so results are bit-identical:
//! the arm64 build of the original contracts the mixture into one fused multiply-add
//! (verified with `otool -tv`), which is reproduced with `f64::mul_add` below.

extern "C" {
    /// The platform libm `erf` (the same symbol the original C extension calls).
    fn erf(x: f64) -> f64;
}

#[inline]
fn c_erf(x: f64) -> f64 {
    // SAFETY: `erf` is a pure libm function with no preconditions.
    unsafe { erf(x) }
}

const SQRT_2: f64 = std::f64::consts::SQRT_2;

/// Parameters of the marginal mixture CDF.
#[derive(Clone, Copy, Debug)]
pub struct Mixture {
    pub mu: f64,
    pub sigma: f64,
    pub lambda: f64,
}

impl Mixture {
    /// Mixture CDF `G(x)` (shifted by +0.5 exactly as in the original).
    ///
    /// Original C: `0.5*lamda*erf(norm_x/sqrt(2)) + 0.5*(1-lamda)*erf(x/sqrt(2)) + 0.5`,
    /// compiled as `fma(0.5*lamda, erf(..), (0.5*(1-lamda))*erf(..)) + 0.5`.
    #[inline]
    pub fn cdf(&self, x: f64) -> f64 {
        let norm_x = (x - self.mu) / self.sigma;
        let signal = c_erf(norm_x / SQRT_2);
        let noise = (0.5 * (1.0 - self.lambda)) * c_erf(x / SQRT_2);
        (0.5 * self.lambda).mul_add(signal, noise) + 0.5
    }

    /// Bisection for `G(x) = r` on `[lb, ub]` (port of `c_cdf_i`).
    ///
    /// Returns the first midpoint with `|G(mid) - r| < eps`, or the last midpoint after
    /// 1000 halvings. The exact path matters for bit-identical output, so this must not be
    /// replaced by a "better" root finder.
    #[inline]
    pub fn inverse_bisect(&self, r: f64, mut lb: f64, mut ub: f64, eps: f64) -> f64 {
        let mut mid = lb;
        for _ in 0..1000 {
            mid = lb + (ub - lb) / 2.0;
            let guess = self.cdf(mid);
            if (guess - r).abs() < eps {
                return mid;
            } else if guess < r {
                lb = mid;
            } else {
                ub = mid;
            }
        }
        mid
    }

    /// Pseudo values for ranks 0..n-1, in rank order (port of `c_compute_pseudo_values`
    /// without the final gather). Entry `i` is `G^-1((i + 1) / (n + 1))`.
    ///
    /// The bracket for rank `i` starts at the previous solution, so the loop is inherently
    /// sequential; the caller reuses one call for both replicates (they share `n` and theta).
    pub fn ordered_pseudo_values(&self, n: usize, eps: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        // original: `cdef int N = len(rs); cdef double pseudo_N = N+1`
        let pseudo_n = (n as i32 + 1) as f64;
        let smallest_r = 1.0 / pseudo_n;

        let mut lb = if 0.0 <= self.mu { 0.0 } else { self.mu };
        while self.cdf(lb) > smallest_r {
            lb -= 1.0;
        }
        let mut ub = if 0.0 >= self.mu { 0.0 } else { self.mu };
        while self.cdf(ub) < 1.0 - smallest_r {
            ub += 1.0;
        }
        lb = self.inverse_bisect(smallest_r, lb, ub, eps);
        out.push(lb);

        for i in 1..n {
            let r = (i + 1) as f64 / pseudo_n;
            if self.cdf(ub) < r {
                ub += 10.0;
            }
            let res = self.inverse_bisect(r, lb, ub, eps);
            let prev = out[i - 1];
            out.push(res);
            lb = res;
            ub = lb + 2.0 * (res - prev);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdf_is_monotone_and_bounded() {
        let m = Mixture { mu: 2.5, sigma: 1.1, lambda: 0.4 };
        let mut prev = 0.0;
        for k in -100..100 {
            let v = m.cdf(k as f64 / 10.0);
            assert!(v >= prev && (0.0..=1.0).contains(&v));
            prev = v;
        }
    }

    #[test]
    fn pseudo_values_invert_cdf() {
        let m = Mixture { mu: 1.0, sigma: 1.5, lambda: 0.3 };
        let n = 500;
        let z = m.ordered_pseudo_values(n, 1e-10);
        for (i, &x) in z.iter().enumerate() {
            let r = (i + 1) as f64 / (n + 1) as f64;
            assert!((m.cdf(x) - r).abs() < 1e-10);
        }
        assert!(z.windows(2).all(|w| w[0] < w[1]));
    }
}
