"""Diagnostic plot (ranks, log scores, rank-vs-IDR boxplots), as in IDR 2.0.4.2."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy

import idr


def plot(soft_idr_threshold: float, scores, ranks, IDRs, ofprefix: str) -> None:
    """Write a 2x2 diagnostic figure to ``<ofprefix>.png``.

    Red points have global IDR above ``soft_idr_threshold``.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = numpy.where(IDRs > soft_idr_threshold, '#FC9272', 'k')

    fig = plt.figure(num=None, figsize=(12, 12))

    plt.subplot(221)
    plt.axis([0, 1, 0, 1])
    plt.xlabel("Sample 1 Rank")
    plt.ylabel("Sample 2 Rank")
    plt.title("Ranks - (red >= %.2f IDR)" % soft_idr_threshold)
    plt.scatter((ranks[0] + 1) / float(max(ranks[0]) + 1),
                (ranks[1] + 1) / float(max(ranks[1]) + 1),
                edgecolor='none', c=colors, alpha=0.25, s=5)

    plt.subplot(222)
    plt.xlabel("Sample 1 log10 Score")
    plt.ylabel("Sample 2 log10 Score")
    plt.title("Log10 Scores - (red >= %.2f IDR)" % soft_idr_threshold)
    plt.scatter(numpy.log10(scores[0] + 1), numpy.log10(scores[1] + 1),
                edgecolor='none', c=colors, alpha=0.25, s=5)

    ymax = 0.5 - math.log10(idr.CONVERGENCE_EPS_DEFAULT)

    def make_boxplots(sample_i):
        groups = defaultdict(list)
        norm_ranks = (ranks[sample_i] + 1) / float(max(ranks[sample_i]) + 1)
        for rank, idr_val in zip(norm_ranks, -numpy.log10(IDRs)):
            groups[int(20 * rank)].append(float(idr_val))
        groups = [x[1] for x in sorted(groups.items())]

        plt.title("Sample %i Ranks vs IDR Values" % (sample_i + 1))
        plt.axis([0, 21, 0, ymax])
        plt.xlabel("Sample %i Peak Rank" % (sample_i + 1))
        plt.ylabel("-log10 IDR")
        plt.xticks([], [])
        plt.boxplot(groups, sym="")
        plt.axis([0, 21, 0, ymax])
        plt.scatter(20 * norm_ranks, -numpy.log10(IDRs),
                    alpha=0.1, c='black', edgecolor='none', s=5)

    plt.subplot(223)
    make_boxplots(0)
    plt.subplot(224)
    make_boxplots(1)

    plt.savefig(ofprefix + ".png")
    plt.close(fig)
