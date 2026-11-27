//! `idr._core`: native hot paths for IDR, exposed to Python with PyO3.
//!
//! Only numerically exact ports live here; see `cdf.rs` and `pairwise.rs` for why each
//! one is bit-identical to the original Python/Cython code.

pub mod cdf;
pub mod em;
pub mod pairwise;

#[cfg(feature = "python")]
mod py {
    use super::{cdf::Mixture, em, pairwise};
    use pyo3::exceptions::PyAssertionError;
    use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
    use pyo3::prelude::*;

    /// ordered_pseudo_values(n, mu, sigma, lamda, eps) -> float64[n]
    ///
    /// G^-1((i+1)/(n+1)) for i in 0..n. Gather with `z[ranks]` to get per-peak values.
    #[pyfunction]
    #[pyo3(signature = (n, mu, sigma, lamda, eps))]
    fn ordered_pseudo_values<'py>(
        py: Python<'py>,
        n: usize,
        mu: f64,
        sigma: f64,
        lamda: f64,
        eps: f64,
    ) -> Bound<'py, PyArray1<f64>> {
        let m = Mixture { mu, sigma, lambda: lamda };
        py.detach(|| m.ordered_pseudo_values(n, eps)).into_pyarray(py)
    }

    /// cdf(x, mu, sigma, lamda) -> float (the mixture CDF, as in the original `inv_cdf.cdf`).
    #[pyfunction]
    fn cdf(x: f64, mu: f64, sigma: f64, lamda: f64) -> f64 {
        Mixture { mu, sigma, lambda: lamda }.cdf(x)
    }

    /// global_idr_sorted(sorted_local_idr) -> float64[n]  (prefix means, numpy-exact)
    #[pyfunction]
    fn global_idr_sorted<'py>(
        py: Python<'py>,
        sorted: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = sorted.as_slice()?.to_vec();
        Ok(py.detach(|| pairwise::global_idr_sorted(&v)).into_pyarray(py))
    }

    /// pairwise_sum(a) -> float  (numpy 2.x float64 summation order; for tests)
    #[pyfunction]
    fn pairwise_sum(a: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(pairwise::pairwise_sum(a.as_slice()?))
    }

    /// legacy_sum(a) -> float  (numpy 1.21 `a.sum()`, independent of installed numpy)
    #[pyfunction]
    fn legacy_sum(a: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(pairwise::legacy_sum(a.as_slice()?))
    }

    /// legacy_mean(a) -> float  (numpy 1.21 `a.mean()`)
    #[pyfunction]
    fn legacy_mean(a: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        Ok(pairwise::legacy_mean(a.as_slice()?))
    }

    fn theta4(t: (f64, f64, f64, f64)) -> em::Theta {
        [t.0, t.1, t.2, t.3]
    }

    /// mixture_log_lhd(z1, z2, (mu, sigma, rho, p)) -> float
    #[pyfunction]
    fn mixture_log_lhd(
        py: Python<'_>,
        z1: PyReadonlyArray1<'_, f64>,
        z2: PyReadonlyArray1<'_, f64>,
        theta: (f64, f64, f64, f64),
    ) -> PyResult<f64> {
        let (a, b) = (z1.as_slice()?, z2.as_slice()?);
        Ok(py.detach(|| em::Mixture::new(a, b).log_lhd(&theta4(theta))))
    }

    /// em_iteration(z1, z2, theta0, max_iter, eps, bounds, threads=1) -> ((mu, sigma, rho, p), lhd, hit_bound)
    ///
    /// bounds = (min_mu, min_sigma, min_rho, max_rho, min_mix, max_mix).
    /// Raises AssertionError where the original asserted that the likelihood increased.
    #[pyfunction]
    #[pyo3(signature = (z1, z2, theta0, max_iter, eps, bounds, threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn em_iteration(
        py: Python<'_>,
        z1: PyReadonlyArray1<'_, f64>,
        z2: PyReadonlyArray1<'_, f64>,
        theta0: (f64, f64, f64, f64),
        max_iter: usize,
        eps: f64,
        bounds: (f64, f64, f64, f64, f64, f64),
        threads: usize,
    ) -> PyResult<((f64, f64, f64, f64), f64, bool)> {
        let (a, b) = (z1.as_slice()?, z2.as_slice()?);
        let bounds = em::Bounds {
            min_mu: bounds.0, min_sigma: bounds.1, min_rho: bounds.2,
            max_rho: bounds.3, min_mix: bounds.4, max_mix: bounds.5,
        };
        match py.detach(|| em::em_iteration(a, b, theta4(theta0), max_iter, eps, &bounds, threads)) {
            em::EmOutcome::Done(t, lhd, hit) => Ok(((t[0], t[1], t[2], t[3]), lhd, hit)),
            em::EmOutcome::LikelihoodDecreased { new_lhd, prev_lhd } => Err(PyAssertionError::new_err(
                format!("EM log likelihood decreased: {} < {}", new_lhd, prev_lhd),
            )),
        }
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(ordered_pseudo_values, m)?)?;
        m.add_function(wrap_pyfunction!(cdf, m)?)?;
        m.add_function(wrap_pyfunction!(global_idr_sorted, m)?)?;
        m.add_function(wrap_pyfunction!(pairwise_sum, m)?)?;
        m.add_function(wrap_pyfunction!(legacy_sum, m)?)?;
        m.add_function(wrap_pyfunction!(legacy_mean, m)?)?;
        m.add_function(wrap_pyfunction!(mixture_log_lhd, m)?)?;
        m.add_function(wrap_pyfunction!(em_iteration, m)?)?;
        Ok(())
    }
}
