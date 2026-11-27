//! EM for the bivariate Gaussian mixture on fixed pseudo values (z1, z2).
//!
//! Port of `EM_iteration` / `EM_step` / `calc_gaussian_lhd` / `calc_gaussian_mix_log_lhd`
//! from IDR 2.0.4.2 (`idr/optimization.py`, `idr/utility.py`). The numpy expressions are
//! evaluated element by element in exactly the order numpy evaluated them (each numpy
//! operation rounds once, Rust never fuses), `exp`/`ln` are the same libm functions numpy
//! calls, and every reduction uses `legacy_sum` (numpy 1.21 summation order). The result is
//! bit-identical to the original while avoiding ~20 temporary arrays per step.

use crate::pairwise::legacy_sum;

/// Mixture parameters theta = (mu, sigma, rho, p).
pub type Theta = [f64; 4];

/// Lower/upper bounds used by `clip_model_params`.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min_mu: f64,
    pub min_sigma: f64,
    pub min_rho: f64,
    pub max_rho: f64,
    pub min_mix: f64,
    pub max_mix: f64,
}

/// Outcome of one `em_iteration` call.
#[derive(Debug)]
pub enum EmOutcome {
    /// (theta, log likelihood, hit a parameter bound)
    Done(Theta, f64, bool),
    /// The likelihood decreased by more than 1e-6 (the original's `assert` fired).
    LikelihoodDecreased { new_lhd: f64, prev_lhd: f64 },
}

/// Bivariate normal log density of one point, as `calc_gaussian_lhd` with mu_1 = mu_2
/// and sigma_1 = sigma_2. `c` is the theta-only constant part (see `log_density_const`).
#[inline]
fn log_density(z1: f64, z2: f64, mu: f64, sigma: f64, two_rho: f64, c: f64, denom: f64) -> f64 {
    let std_z1 = (z1 - mu) / sigma;
    let std_z2 = (z2 - mu) / sigma;
    // numpy: (std_z1**2 - 2*rho*std_z1*std_z2 + std_z2**2) / (2*(1-rho*rho))
    let quad = (std_z1 * std_z1 - two_rho * std_z1 * std_z2) + std_z2 * std_z2;
    c - quad / denom
}

/// `-1.837877 - log(sigma_1) - log(sigma_2) - 0.5*log(1-rho*rho)`, left to right.
#[inline]
fn log_density_const(sigma: f64, rho: f64) -> f64 {
    -1.837877 - sigma.ln() - sigma.ln() - 0.5 * (1.0 - rho * rho).ln()
}

/// Mixture model on fixed pseudo values; caches the theta-independent noise density.
pub struct Mixture<'a> {
    z1: &'a [f64],
    z2: &'a [f64],
    exp_noise: Vec<f64>,
    /// number of threads for the element-wise E-step work
    pub threads: usize,
    // scratch buffers reused across steps
    tmp: Vec<f64>,
    ez_scratch: Vec<f64>,
}

/// Below this many elements per thread, threading costs more than it saves.
const MIN_ELEMENTS_PER_THREAD: usize = 16384;

impl<'a> Mixture<'a> {
    pub fn new(z1: &'a [f64], z2: &'a [f64]) -> Self {
        assert_eq!(z1.len(), z2.len());
        let c = log_density_const(1.0, 0.0);
        let denom = 2.0 * (1.0 - 0.0 * 0.0);
        let exp_noise = z1
            .iter()
            .zip(z2)
            .map(|(&a, &b)| log_density(a, b, 0.0, 1.0, 0.0, c, denom).exp())
            .collect();
        let n = z1.len();
        Mixture { z1, z2, exp_noise, threads: 1, tmp: vec![0.0; n], ez_scratch: vec![0.0; n] }
    }

    /// E-step at theta: fills `ez` (posterior membership) and returns the log likelihood.
    ///
    /// Element-wise work (exp/ln, the expensive part) is split over `threads` threads;
    /// each element is computed exactly as before, and the reduction is done afterwards
    /// in the fixed numpy-1.21 order, so the result does not depend on `threads`.
    pub fn e_step(&mut self, theta: &Theta, ez: &mut [f64]) -> f64 {
        let [mu, sigma, rho, p] = *theta;
        let c = log_density_const(sigma, rho);
        let denom = 2.0 * (1.0 - rho * rho);
        let two_rho = 2.0 * rho;
        let q = 1.0 - p;
        let kernel = |z1: &[f64], z2: &[f64], noise: &[f64], log_total: &mut [f64], ez: &mut [f64]| {
            for i in 0..z1.len() {
                // original: p*exp(s) / (p*exp(s) + (1-p)*exp(noise)), log(...).sum()
                let signal = p * log_density(z1[i], z2[i], mu, sigma, two_rho, c, denom).exp();
                let total = signal + q * noise[i];
                log_total[i] = total.ln();
                ez[i] = signal / total;
            }
        };
        let n = self.z1.len();
        let threads = self.threads.max(1).min(n / MIN_ELEMENTS_PER_THREAD).max(1);
        if threads == 1 {
            kernel(self.z1, self.z2, &self.exp_noise, &mut self.tmp, ez);
        } else {
            let chunk = n.div_ceil(threads);
            std::thread::scope(|scope| {
                let parts = self
                    .z1
                    .chunks(chunk)
                    .zip(self.z2.chunks(chunk))
                    .zip(self.exp_noise.chunks(chunk))
                    .zip(self.tmp.chunks_mut(chunk))
                    .zip(ez.chunks_mut(chunk));
                for ((((a, b), e), lt), z) in parts {
                    scope.spawn(move || kernel(a, b, e, lt, z));
                }
            });
        }
        legacy_sum(&self.tmp)
    }

    /// Total log likelihood (`calc_gaussian_mix_log_lhd`).
    pub fn log_lhd(&mut self, theta: &Theta) -> f64 {
        let mut ez = std::mem::take(&mut self.ez_scratch);
        let lhd = self.e_step(theta, &mut ez);
        self.ez_scratch = ez;
        lhd
    }

    /// M-step (`EM_step` after the E-step).
    pub fn m_step(&mut self, ez: &[f64]) -> Theta {
        let (z1, z2) = (self.z1, self.z2);
        let n = ez.len();
        let ez_sum = legacy_sum(ez);
        let mut sum_of = |f: &dyn Fn(usize) -> f64, buf: &mut Vec<f64>| {
            for i in 0..n {
                buf[i] = f(i);
            }
            legacy_sum(buf)
        };
        let mut buf = std::mem::take(&mut self.tmp);
        let mu_1 = sum_of(&|i| ez[i] * z1[i], &mut buf) / ez_sum;
        let mu_2 = sum_of(&|i| ez[i] * z2[i], &mut buf) / ez_sum;
        let mu = (mu_1 + mu_2) / 2.0;
        let wss1 = sum_of(&|i| { let d = z1[i] - mu; ez[i] * (d * d) }, &mut buf);
        let wss2 = sum_of(&|i| { let d = z2[i] - mu; ez[i] * (d * d) }, &mut buf);
        let sigma = ((wss1 + wss2) / (2.0 * ez_sum)).sqrt();
        let cross = sum_of(&|i| ez[i] * (z1[i] - mu) * (z2[i] - mu), &mut buf);
        let rho = 2.0 * cross / (wss1 + wss2);
        let p = ez_sum / n as f64;
        self.tmp = buf;
        [mu, sigma, rho, p]
    }
}

/// `clip_model_params`: returns (clipped theta, changed).
pub fn clip(theta: Theta, b: &Bounds) -> (Theta, bool) {
    let mut t = theta;
    let mut changed = false;
    if t[0] < b.min_mu {
        t[0] = b.min_mu;
        changed = true;
    }
    if t[1] < b.min_sigma {
        t[1] = b.min_sigma;
        changed = true;
    }
    if t[2] < b.min_rho {
        t[2] = b.min_rho;
        changed = true;
    } else if t[2] > b.max_rho {
        t[2] = b.max_rho;
        changed = true;
    }
    if t[3] < b.min_mix {
        t[3] = b.min_mix;
        changed = true;
    } else if t[3] > b.max_mix {
        t[3] = b.max_mix;
        changed = true;
    }
    (t, changed)
}

/// `EM_iteration`: up to `max_iter` EM steps with z fixed.
pub fn em_iteration(
    z1: &[f64],
    z2: &[f64],
    theta0: Theta,
    max_iter: usize,
    eps: f64,
    bounds: &Bounds,
    threads: usize,
) -> EmOutcome {
    let mut mix = Mixture::new(z1, z2);
    mix.threads = threads;
    let mut ez = vec![0.0; z1.len()];
    let mut prev_lhd = mix.e_step(&theta0, &mut ez);
    let mut theta = theta0;
    let mut new_lhd = prev_lhd;
    for _ in 0..max_iter {
        let (t, changed) = clip(mix.m_step(&ez), bounds);
        theta = t;
        new_lhd = mix.e_step(&theta, &mut ez);
        if changed {
            return EmOutcome::Done(theta, new_lhd, true);
        }
        if !(new_lhd + 1e-6 >= prev_lhd) {
            return EmOutcome::LikelihoodDecreased { new_lhd, prev_lhd };
        }
        if new_lhd - prev_lhd < eps {
            return EmOutcome::Done(theta, new_lhd, false);
        }
        prev_lhd = new_lhd;
    }
    EmOutcome::Done(theta, new_lhd, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bounds() -> Bounds {
        Bounds { min_mu: 0.0, min_sigma: 0.2, min_rho: 0.1, max_rho: 0.99, min_mix: 0.01, max_mix: 0.99 }
    }

    #[test]
    fn em_increases_likelihood_on_simulated_data() {
        // deterministic pseudo-random correlated data
        let n = 2000;
        let mut s: u64 = 42;
        let mut unif = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 11) as f64) / ((1u64 << 53) as f64) };
        let (mut z1, mut z2) = (Vec::new(), Vec::new());
        for i in 0..n {
            let a = (unif() - 0.5) * 3.0;
            let b = (unif() - 0.5) * 0.5;
            if i % 2 == 0 { z1.push(a + 2.0); z2.push(a + 2.0 + b); } else { z1.push(a); z2.push((unif() - 0.5) * 3.0); }
        }
        let theta0 = [0.1, 1.0, 0.2, 0.5];
        let l0 = Mixture::new(&z1, &z2).log_lhd(&theta0);
        let run = |threads| match em_iteration(&z1, &z2, theta0, 30, 1e-7, &bounds(), threads) {
            EmOutcome::Done(t, l, _) => (t, l),
            other => panic!("{:?}", other),
        };
        let (t, l) = run(1);
        assert!(l > l0);
        assert!(t[0] > 0.5);
        // threading must not change a single bit
        let big: Vec<f64> = z1.iter().cycle().take(50000).cloned().collect();
        let big2: Vec<f64> = z2.iter().cycle().take(50000).cloned().collect();
        let a = em_iteration(&big, &big2, theta0, 5, 1e-7, &bounds(), 1);
        let b = em_iteration(&big, &big2, theta0, 5, 1e-7, &bounds(), 3);
        assert_eq!(format!("{:?}", a), format!("{:?}", b));
    }

    #[test]
    fn clip_reports_changes() {
        let (t, c) = clip([-1.0, 1.0, 0.5, 0.5], &bounds());
        assert!(c && t[0] == 0.0);
        let (_, c) = clip([1.0, 1.0, 0.5, 0.5], &bounds());
        assert!(!c);
    }
}
