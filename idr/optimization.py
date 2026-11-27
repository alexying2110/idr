"""Fitting the copula mixture model: EM on pseudo values, alternated with re-computing them.

Algorithm (unchanged from IDR 2.0.4.2, `EMP_with_pseudo_value_algorithm`):

1. z = G^-1(ranks) for the current theta (pseudo values).
2. Run up to 30 EM steps on the Gaussian mixture with z fixed; if EM hits a parameter
   bound (or mu/sigma are fixed), use coordinate ascent (`fminbound`) instead.
3. Recompute z; stop when both the parameter change and the mean pseudo-value change
   are below EPS (after at least 5 outer iterations), or after N iterations.

Speed-ups relative to the original are all exact (bit-identical): pseudo values are
inverted once for both replicates (Rust), the EM inner loop runs in Rust with the same
element-wise operation order and numpy-1.21 summation order (`idr._core.em_iteration`),
and verbose log lines are only formatted when verbose logging is on. The Python EM
functions below are kept as the readable reference implementation (and for tests).
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy
from scipy.optimize import fminbound

import idr
from idr import log
from idr import _core
from idr.utility import (
    MixtureTerms,
    calc_gaussian_mix_log_lhd,
    calc_post_membership_prbs,
    compute_pseudo_value_pair,
    legacy_mean,
    legacy_sum,
)

MAX_NUM_EM_ITER = 30


def log_lhd_loss(r1, r2, theta) -> float:
    """Negative mixture log likelihood of the pseudo values implied by theta."""
    mu, sigma, rho, p = theta
    z1, z2 = compute_pseudo_value_pair(r1, r2, mu, sigma, p)
    return -calc_gaussian_mix_log_lhd(theta, z1, z2)


def _em_update(z1, z2, ez) -> numpy.ndarray:
    """M-step given posterior membership probabilities ``ez``."""
    ez_sum = legacy_sum(ez)

    mu_1 = legacy_sum(ez * z1) / (ez_sum)
    mu_2 = legacy_sum(ez * z2) / (ez_sum)
    mu = (mu_1 + mu_2) / 2

    weighted_sum_sqs_1 = legacy_sum(ez * ((z1 - mu)**2))
    weighted_sum_sqs_2 = legacy_sum(ez * ((z2 - mu)**2))

    sigma = math.sqrt((weighted_sum_sqs_1 + weighted_sum_sqs_2) / (2 * ez_sum))

    rho = 2 * legacy_sum(ez * (z1 - mu) * (z2 - mu)) / (
        weighted_sum_sqs_1 + weighted_sum_sqs_2)

    p = ez_sum / len(ez)

    return numpy.array([mu, sigma, rho, p])


def EM_step(z1, z2, starting_point) -> numpy.ndarray:
    """One EM step (E-step at ``starting_point``, then M-step)."""
    return _em_update(z1, z2, calc_post_membership_prbs(starting_point, z1, z2))


def clip_model_params(init_theta) -> Tuple[numpy.ndarray, bool]:
    """Clip theta into the allowed box; returns (theta, whether anything changed)."""
    theta_changed = False
    theta = init_theta.copy()
    if theta[0] < idr.MIN_MU:
        theta[0] = idr.MIN_MU
        theta_changed = True

    if theta[1] < idr.MIN_SIGMA:
        theta[1] = idr.MIN_SIGMA
        theta_changed = True

    if theta[2] < idr.MIN_RHO:
        theta[2] = idr.MIN_RHO
        theta_changed = True
    elif theta[2] > idr.MAX_RHO:
        theta[2] = idr.MAX_RHO
        theta_changed = True

    if theta[3] < idr.MIN_MIX_PARAM:
        theta[3] = idr.MIN_MIX_PARAM
        theta_changed = True
    elif theta[3] > idr.MAX_MIX_PARAM:
        theta[3] = idr.MAX_MIX_PARAM
        theta_changed = True

    return theta, theta_changed


def CA_step(z1, z2, theta, index, min_val, max_val):
    """Single coordinate ascent step on parameter ``index`` (bounded line search)."""
    mixture = MixtureTerms(z1, z2)
    inner_theta = theta.copy()

    def f(alpha):
        inner_theta[index] = theta[index] + alpha
        return -mixture.log_lhd(inner_theta)

    assert theta[index] >= min_val
    min_step_size = min_val - theta[index]
    assert theta[index] <= max_val
    max_step_size = max_val - theta[index]

    alpha = fminbound(f, min_step_size, max_step_size)
    prev_lhd = -f(0)
    new_lhd = -f(alpha)
    if new_lhd > prev_lhd:
        theta[index] += alpha
    else:
        new_lhd = prev_lhd
    return theta, new_lhd


def CA_iteration(z1, z2, prev_theta, max_iter,
                 fix_mu=False, fix_sigma=False, eps=1e-12):
    """Fit the Gaussian mixture params by coordinate ascent (z fixed)."""
    init_lhd = calc_gaussian_mix_log_lhd(prev_theta, z1, z2)
    prev_lhd = init_lhd
    min_vals = [idr.MIN_MU, idr.MIN_SIGMA, idr.MIN_RHO, idr.MIN_MIX_PARAM]
    max_vals = [idr.MAX_MU, idr.MAX_SIGMA, idr.MAX_RHO, idr.MAX_MIX_PARAM]
    theta = numpy.array(prev_theta).copy()
    for i in range(max_iter):
        for index, (min_val, max_val) in enumerate(zip(min_vals, max_vals)):
            if index == 0 and fix_mu:
                continue
            if index == 1 and fix_sigma:
                continue
            theta, new_lhd = CA_step(z1, z2, theta, index, min_val, max_val)

        theta, changed_params = clip_model_params(theta)
        assert changed_params == False

        if not changed_params:
            assert new_lhd + 1e-6 >= prev_lhd
            if new_lhd - prev_lhd < eps:
                return theta, new_lhd

        prev_theta = theta
        prev_lhd = new_lhd

    return theta, new_lhd


def EM_iteration(z1, z2, prev_theta, max_iter,
                 fix_mu=False, fix_sigma=False, eps=1e-12):
    """Fit the Gaussian mixture params by EM (z fixed); Rust implementation.

    Returns (theta, log likelihood, hit_bound).
    """
    theta, lhd, hit_bound = _core.em_iteration(
        numpy.ascontiguousarray(z1, dtype=float), numpy.ascontiguousarray(z2, dtype=float),
        tuple(float(x) for x in prev_theta), int(max_iter), float(eps),
        (idr.MIN_MU, idr.MIN_SIGMA, idr.MIN_RHO, idr.MAX_RHO,
         idr.MIN_MIX_PARAM, idr.MAX_MIX_PARAM), idr.THREADS)
    return numpy.array(theta), lhd, hit_bound


def EM_iteration_py(z1, z2, prev_theta, max_iter,
                    fix_mu=False, fix_sigma=False, eps=1e-12):
    """Pure-Python reference for `EM_iteration` (same result, ~10x slower)."""
    mixture = MixtureTerms(z1, z2)
    prev_lhd = mixture.log_lhd(prev_theta)
    ez = mixture.post_membership_prbs(prev_theta)
    for i in range(max_iter):
        theta = _em_update(z1, z2, ez)
        theta, changed_params = clip_model_params(theta)
        new_lhd = mixture.log_lhd(theta)
        ez = mixture.post_membership_prbs(theta)
        # if the model is at the boundary, abort
        if changed_params:
            return theta, new_lhd, True

        assert new_lhd + 1e-6 >= prev_lhd
        if new_lhd - prev_lhd < eps:
            return theta, new_lhd, False

        prev_theta = theta
        prev_lhd = new_lhd

    return theta, new_lhd, False


def EMP_with_pseudo_value_algorithm(
        r1, r2, theta_0,
        N=100, EPS=1e-4,
        fix_mu=False, fix_sigma=False, return_pseudo_values=False):
    """Alternate EM on fixed pseudo values with re-computing the pseudo values."""
    theta = theta_0
    z1, z2 = compute_pseudo_value_pair(r1, r2, theta[0], theta[1], theta[3])

    for i in range(N):
        prev_theta = theta
        # EM only works in the unconstrained case
        if not fix_mu and not fix_sigma:
            theta, new_lhd, changed_params = EM_iteration(
                z1, z2, prev_theta, MAX_NUM_EM_ITER,
                fix_mu=fix_mu, fix_sigma=fix_sigma, eps=EPS / 10)

        if fix_mu or fix_sigma or changed_params:
            theta = prev_theta
            theta, new_lhd = CA_iteration(
                z1, z2, prev_theta, MAX_NUM_EM_ITER,
                fix_mu=fix_mu, fix_sigma=fix_sigma, eps=EPS / 10)

        sum_param_change = legacy_sum(numpy.abs(theta - prev_theta))

        prev_z1, prev_z2 = z1, z2
        z1, z2 = compute_pseudo_value_pair(r1, r2, theta[0], theta[1], theta[3])
        mean_pseudo_val_change = (
            legacy_mean(numpy.abs(prev_z1 - z1)) + legacy_mean(numpy.abs(prev_z2 - z2)))

        if idr.VERBOSE and not idr.QUIET:
            log(("Iter %i" % i).ljust(12),
                "%.2e" % sum_param_change,
                "%.2e" % mean_pseudo_val_change,
                theta, level='VERBOSE')

        if i > 3 and (sum_param_change < EPS and mean_pseudo_val_change < EPS):
            break

    # z1, z2 are the pseudo values of the final theta, so this equals log_lhd_loss()
    loss = -calc_gaussian_mix_log_lhd(theta, z1, z2)
    if return_pseudo_values:
        return theta, loss, (z1, z2)
    return theta, loss


def estimate_model_params(
        r1, r2,
        theta_0,
        max_iter=5000, convergence_eps=1e-10,
        fix_mu=False, fix_sigma=False):
    """Fit theta = (mu, sigma, rho, p); returns (theta, final loss)."""
    theta, loss = EMP_with_pseudo_value_algorithm(
        r1, r2, theta_0, N=max_iter, EPS=convergence_eps,
        fix_mu=fix_mu, fix_sigma=fix_sigma)

    return theta, loss
