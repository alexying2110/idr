"""Copula-mixture model math: pseudo values and the bivariate Gaussian mixture likelihood.

Model (Li et al. 2011): latent values (z1, z2) come from a mixture of a reproducible
component N((mu, mu), sigma^2 [[1, rho], [rho, 1]]) with weight p and an irreproducible
component N(0, I) with weight 1 - p. Observed data are ranks, so z are recovered as
"pseudo values" through the inverse marginal CDF (Rust: `idr._core`).

All element-wise expressions are written exactly as in IDR 2.0.4.2 so that results stay
bit-identical; functions only avoid *recomputing* identical intermediates. Reductions over
peaks use `legacy_sum` / `legacy_mean` (numpy 1.21 summation order, see src/pairwise.rs)
so results do not depend on the installed numpy version.
"""
from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy

from idr import _core

DEFAULT_PV_COVERGE_EPS = 1e-8

#: theta = (mu, sigma, rho, p)
Theta = Sequence[float]


def cdf(x: float, mu: float, sigma: float, lamda: float) -> float:
    """Marginal mixture CDF (compat with the old ``idr.inv_cdf.cdf``)."""
    return _core.cdf(x, mu, sigma, lamda)


def ordered_pseudo_values(n: int, mu: float, sigma: float, p: float,
                          EPS: float = DEFAULT_PV_COVERGE_EPS) -> numpy.ndarray:
    """G^-1((i+1)/(n+1)) for i = 0..n-1 (depends only on n and theta, not on ranks)."""
    return _core.ordered_pseudo_values(int(n), float(mu), float(sigma), float(p),
                                       float(EPS))


def compute_pseudo_values(r, mu, sigma, p, EPS=DEFAULT_PV_COVERGE_EPS) -> numpy.ndarray:
    """Pseudo values for one rank vector (0-based ranks, a permutation of 0..N-1)."""
    return ordered_pseudo_values(len(r), mu, sigma, p, EPS)[r]


def compute_pseudo_value_pair(r1, r2, mu, sigma, p, EPS=DEFAULT_PV_COVERGE_EPS
                              ) -> Tuple[numpy.ndarray, numpy.ndarray]:
    """Pseudo values for both replicates.

    Both rank vectors have the same length, so the (expensive, sequential) inversion is
    done once and gathered twice -- identical to two `compute_pseudo_values` calls.
    """
    assert len(r1) == len(r2)
    ordered = ordered_pseudo_values(len(r1), mu, sigma, p, EPS)
    return ordered[r1], ordered[r2]


def calc_gaussian_lhd(mu_1, mu_2, sigma_1, sigma_2, rho, z1, z2):
    """Element-wise bivariate normal log density."""
    # -1.837877 = -log(2)-log(pi)
    std_z1 = (z1 - mu_1) / sigma_1
    std_z2 = (z2 - mu_2) / sigma_2
    loglik = (
        -1.837877
        - math.log(sigma_1)
        - math.log(sigma_2)
        - 0.5 * math.log(1 - rho * rho)
        - (std_z1**2 - 2 * rho * std_z1 * std_z2 + std_z2**2) / (2 * (1 - rho * rho))
    )
    return loglik


def legacy_sum(a) -> float:
    """``a.sum()`` with numpy 1.21's float64 summation order."""
    return _core.legacy_sum(numpy.ascontiguousarray(a, dtype=numpy.float64))


def legacy_mean(a) -> float:
    """``a.mean()`` with numpy 1.21's float64 summation order."""
    return _core.legacy_mean(numpy.ascontiguousarray(a, dtype=numpy.float64))


def _theta_tuple(theta: Theta):
    return tuple(float(x) for x in theta)


class MixtureTerms:
    """Per-peak mixture terms for fixed pseudo values (z1, z2) and a given theta.

    ``signal = p*exp(signal_log_lhd)``, ``noise = (1-p)*exp(noise_log_lhd)``.
    The noise density does not depend on theta, so it is computed once per (z1, z2).
    """

    def __init__(self, z1, z2):
        self.z1, self.z2 = z1, z2
        self.exp_noise = numpy.exp(calc_gaussian_lhd(0, 0, 1, 1, 0, z1, z2))

    def terms(self, theta: Theta):
        mu, sigma, rho, p = theta
        signal_log_lhd = calc_gaussian_lhd(mu, mu, sigma, sigma, rho, self.z1, self.z2)
        signal = p * numpy.exp(signal_log_lhd)
        noise = (1 - p) * self.exp_noise
        return signal, signal + noise

    def post_membership_prbs(self, theta: Theta):
        signal, total = self.terms(theta)
        return signal / total

    def log_lhd(self, theta: Theta) -> float:
        return _core.mixture_log_lhd(self.z1, self.z2, _theta_tuple(theta))


def calc_post_membership_prbs(theta: Theta, z1, z2):
    """Posterior probability that each peak is from the reproducible component."""
    return MixtureTerms(z1, z2).post_membership_prbs(theta)


def calc_gaussian_mix_log_lhd(theta: Theta, z1, z2) -> float:
    """Total mixture log likelihood of (z1, z2) (Rust, numpy-1.21-exact)."""
    return _core.mixture_log_lhd(numpy.ascontiguousarray(z1, dtype=float),
                                 numpy.ascontiguousarray(z2, dtype=float),
                                 _theta_tuple(theta))


def calc_gaussian_mix_log_lhd_gradient(theta, z1, z2, fix_mu, fix_sigma):
    """Analytic gradient of the mixture log likelihood (kept for API compatibility)."""
    mu, sigma, rho, p = theta
    noise_log_lhd = calc_gaussian_lhd(0, 0, 1, 1, 0, z1, z2)
    signal_log_lhd = calc_gaussian_lhd(mu, mu, sigma, sigma, rho, z1, z2)
    ez = p * numpy.exp(signal_log_lhd) / (
        p * numpy.exp(signal_log_lhd) + (1 - p) * numpy.exp(noise_log_lhd))
    ez_sum = ez.sum()
    std_z1 = (z1 - mu) / sigma
    std_z2 = (z2 - mu) / sigma
    weighted_sum_sqs_1 = (ez * (std_z1**2)).sum()
    weighted_sum_sqs_2 = (ez * ((std_z2)**2)).sum()
    weighted_sum_prod = (ez * std_z2 * std_z1).sum()
    mu_grad = 0 if fix_mu else (ez * ((std_z1 + std_z2) / (1 - rho * rho))).sum()
    if fix_sigma:
        sigma_grad = 0
    else:
        sigma_grad = (weighted_sum_sqs_1 + weighted_sum_sqs_2 - 2 * rho * weighted_sum_prod)
        sigma_grad /= (1 - rho * rho)
        sigma_grad -= 2 * ez_sum
        sigma_grad /= sigma
    rho_grad = -rho * (rho * rho - 1) * ez_sum + (rho * rho + 1) * weighted_sum_prod - rho * (
        weighted_sum_sqs_1 + weighted_sum_sqs_2)
    rho_grad /= (1 - rho * rho) * (1 - rho * rho)
    p_grad = numpy.exp(signal_log_lhd) - numpy.exp(noise_log_lhd)
    p_grad /= p * numpy.exp(signal_log_lhd) + (1 - p) * numpy.exp(noise_log_lhd)
    p_grad = p_grad.sum()
    return numpy.array((mu_grad, sigma_grad, rho_grad, p_grad))


def simulate_values(N: int, params: Theta, rng=numpy.random):
    """Simulate (ranks, values) from the mixture model (for tests)."""
    mu, sigma, rho, p = params
    signal_sim_values = rng.multivariate_normal(
        numpy.array((mu, mu)), numpy.array(((sigma, rho), (rho, sigma))), int(N * p))
    noise_sim_values = rng.multivariate_normal(
        numpy.array((0, 0)), numpy.array(((1, 0), (0, 1))), N - int(N * p))
    sim_values = numpy.vstack((signal_sim_values, noise_sim_values))
    sim_values = (sim_values[:, 0], sim_values[:, 1])
    return [x.argsort().argsort() for x in sim_values], sim_values
