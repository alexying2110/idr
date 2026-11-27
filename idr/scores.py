"""Ranks, local IDR, global IDR and the multi-summit correction."""
from __future__ import annotations

from collections import defaultdict
from typing import List, Sequence, Tuple

import numpy

import idr
from idr import _core, log
from idr.optimization import estimate_model_params
from idr.peaks import MergedPeak
from idr.utility import calc_post_membership_prbs, compute_pseudo_value_pair


def build_rank_vectors(merged_peaks: Sequence[MergedPeak]):
    """0-based ranks of each replicate's signal, ties broken by numpy's global RNG.

    The RNG draws (two `numpy.random.random(N)` calls after `numpy.random.seed(seed)`)
    are part of the output contract and must not be reordered.
    """
    s1 = numpy.zeros(len(merged_peaks))
    s2 = numpy.zeros(len(merged_peaks))
    for i, x in enumerate(merged_peaks):
        s1[i], s2[i] = x.signals

    rank1 = numpy.lexsort((numpy.random.random(len(s1)), s1)).argsort()
    rank2 = numpy.lexsort((numpy.random.random(len(s2)), s2)).argsort()

    return (numpy.array(rank1, dtype=numpy.int_),
            numpy.array(rank2, dtype=numpy.int_))


def calc_local_IDR(theta, r1, r2):
    """Local IDR = 1 - posterior probability of the reproducible component.

    Peaks whose pseudo values sum below 0 (below the noise mean) get local IDR 1 unless
    --dont-filter-peaks-below-noise-mean; values are clipped to [CONVERGENCE_EPS, 1].
    """
    mu, sigma, rho, p = theta
    z1, z2 = compute_pseudo_value_pair(r1, r2, mu, sigma, p, EPS=1e-12)
    localIDR = 1 - calc_post_membership_prbs(numpy.array(theta), z1, z2)
    if idr.FILTER_PEAKS_BELOW_NOISE_MEAN:
        localIDR[z1 + z2 < 0] = 1

    # IDR values smaller than the optimization tolerance are meaningless
    localIDR = numpy.clip(localIDR, idr.CONVERGENCE_EPS_DEFAULT, 1)
    return localIDR


def calc_global_IDR(localIDR):
    """Global IDR: mean local IDR of all peaks at least as reproducible as this one.

    Equivalent to R's ``IDR.o <- sapply(rank(idr.o, ties='max'), top.mean, idr.o)``.
    The prefix means are computed in Rust with numpy's pairwise summation order, so the
    result is bit-identical to the original O(N^2) loop of ``x[:rank].mean()``.
    """
    local_idr_order = localIDR.argsort()
    ordered_local_idr = numpy.ascontiguousarray(localIDR[local_idr_order], dtype=float)
    ordered_IDR = _core.global_idr_sorted(ordered_local_idr)
    IDR = numpy.empty_like(ordered_IDR)
    IDR[local_idr_order] = ordered_IDR
    return IDR


def fit_model_and_calc_local_idr(r1, r2,
                                 starting_point=None,
                                 max_iter=idr.MAX_ITER_DEFAULT,
                                 convergence_eps=idr.CONVERGENCE_EPS_DEFAULT,
                                 fix_mu=False, fix_sigma=False):
    """Fit theta by EM on pseudo values, then return the local IDR of every peak."""
    if starting_point is None:
        starting_point = (idr.DEFAULT_MU, idr.DEFAULT_SIGMA,
                          idr.DEFAULT_RHO, idr.DEFAULT_MIX_PARAM)

    log("Initial parameter values: [%s]" % " ".join(
        "%.2f" % x for x in starting_point))

    log("Fitting the model parameters", 'VERBOSE')
    theta, loss = estimate_model_params(
        r1, r2,
        starting_point,
        max_iter=max_iter,
        convergence_eps=convergence_eps,
        fix_mu=fix_mu, fix_sigma=fix_sigma)

    log("Finished running IDR on the datasets", 'VERBOSE')
    log("Final parameter values: [%s]" % " ".join("%.2f" % x for x in theta))

    return calc_local_IDR(numpy.array(theta), r1, r2)


def correct_multi_summit_peak_IDR_values(idr_values, merged_peaks):
    """Give every peak of a multi-summit region the best (lowest) IDR of the region.

    Returns (indices of the peaks that already had the best value, corrected values).
    """
    assert len(idr_values) == len(merged_peaks)
    new_values = idr_values.copy()
    pk_idr_values = defaultdict(lambda: float('inf'))
    regions = [(pk.chrm, pk.strand, pk.start, pk.stop) for pk in merged_peaks]
    for i, region in enumerate(regions):
        pk_idr_values[region] = min(pk_idr_values[region], idr_values[i])
    best_indices = []
    for i, region in enumerate(regions):
        if new_values[i] == pk_idr_values[region]:
            best_indices.append(i)
        else:
            new_values[i] = pk_idr_values[region]
    return numpy.array(best_indices), new_values
