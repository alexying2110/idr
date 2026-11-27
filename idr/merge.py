"""Matching / merging of replicate peaks into one unified peak list.

Two modes (see README "Peak matching"):

* no oracle list: overlapping peaks from all replicates are grouped and merged
  (`iter_merge_grpd_intervals`);
* oracle list (``--peak-list``, e.g. pooled peaks): each oracle peak is matched to the
  single best overlapping peak in each replicate (`iter_matched_oracle_pks`).

The logic (including tie-breaking through tuple comparison of namedtuples, and the final
stable sort by merged signal) is kept exactly as in IDR 2.0.4.2 because the output order
and values depend on it.
"""
from __future__ import annotations

import sys
from collections import OrderedDict
from itertools import chain
from typing import Callable, Iterable, List, Optional, Sequence

from idr.peaks import GroupedPeaks, MergedPeak, Peak


def mean(items: Iterable[float]) -> float:
    """Arithmetic mean of an iterable (0.0 if empty), summed left to right."""
    items = list(items)
    if len(items) == 0:
        return 0.0
    return sum(items) / float(len(items))


#: Aggregation functions accepted by --peak-merge-method.
MERGE_FUNCTIONS = {"sum": sum, "avg": mean, "min": min, "max": max}


def iter_merge_grpd_intervals(intervals, n_samples: int, pk_agg_fn: Callable,
                              use_oracle_pks: bool, use_nonoverlapping_peaks: bool):
    """Merge one group of mutually overlapping peaks (no oracle list)."""
    # group peaks by their source and calculate the merged peak boundaries
    grpd_peaks = OrderedDict([(i + 1, []) for i in range(n_samples)])
    pk_start, pk_stop = 1e12, -1
    for interval, sample_id in intervals:
        # with a unified peak set, only its intervals define the merged boundaries
        if (not use_oracle_pks) or sample_id == 0:
            pk_start = min(interval.start, pk_start)
            pk_stop = max(interval.stop, pk_stop)
        if sample_id > 0:
            grpd_peaks[sample_id].append(interval)

    if pk_stop == -1:
        return None

    # skip regions that dont have a peak in all replicates
    if not use_nonoverlapping_peaks:
        if any(0 == len(peaks) for peaks in grpd_peaks.values()):
            return None

    # merged summit = int(mean) of each replicate's summit of its highest-signal peak
    replicate_summits = []
    for sample_id, pks in grpd_peaks.items():
        if use_oracle_pks and sample_id != 0:
            continue
        try:
            replicate_summit, summit_signal = pks[0].summit, pks[0].signal
        except IndexError:
            replicate_summit, summit_signal = None, -1e9
        for pk in pks[1:]:
            if pk.summit is not None and pk.signal > summit_signal:
                replicate_summit, summit_signal = pk.summit, pk.signal
        if replicate_summit is not None:
            replicate_summits.append(replicate_summit)

    summit = (int(mean(replicate_summits))
              if len(replicate_summits) > 0 else None)

    signals = [pk_agg_fn(pk.signal for pk in pks) if len(pks) > 0 else 0
               for pks in grpd_peaks.values()]
    merged_pk = (pk_start, pk_stop, summit,
                 pk_agg_fn(signals), signals, grpd_peaks)

    yield merged_pk
    return


def iter_matched_oracle_pks(pks, n_samples: int, pk_agg_fn: Callable,
                            use_nonoverlapping_peaks: bool = False):
    """Match each oracle peak in an overlap group to its best replicate peaks.

    Replicate peaks are ranked by (summit distance, -overlap fraction, -signal).
    """
    oracle_pks = [pk for pk, sample_id in pks if sample_id == 0]
    if len(oracle_pks) == 0:
        return None
    for oracle_pk in oracle_pks:
        peaks_and_scores = OrderedDict([(i + 1, []) for i in range(n_samples)])
        for pk, sample_id in pks:
            if sample_id == 0:
                continue
            # summit distance; a large value if either peak lacks a summit
            summit_distance = sys.maxsize
            if oracle_pk.summit is not None and pk.summit is not None:
                summit_distance = abs(oracle_pk.summit - pk.summit)
            overlap = (1 + min(oracle_pk.stop, pk.stop)
                       - max(oracle_pk.start, pk.start))
            overlap_frac = overlap / (oracle_pk.stop - oracle_pk.start + 1)
            peaks_and_scores[sample_id].append(
                ((summit_distance, -overlap_frac, -pk.signal), pk))

        if not use_nonoverlapping_peaks and any(
                0 == len(peaks) for peaks in peaks_and_scores.values()):
            continue

        # the aggregated signal is the signal of each replicate's closest match
        signals = []
        rep_pks = []
        for rep_id, scored_pks in peaks_and_scores.items():
            scored_pks.sort()
            if len(scored_pks) == 0:
                assert use_nonoverlapping_peaks
                signals.append(0)
                rep_pks.append(None)
            else:
                signals.append(scored_pks[0][1].signal)
                rep_pks.append([scored_pks[0][1], ])
        all_peaks = [oracle_pk, ] + rep_pks
        new_pk = (oracle_pk.start, oracle_pk.stop, oracle_pk.summit,
                  pk_agg_fn(signals),
                  signals,
                  OrderedDict(zip(range(len(all_peaks)), all_peaks)))
        yield new_pk

    return


def _group_overlapping(all_intervals):
    """Split sorted (peak, sample_id) pairs into runs of overlapping intervals."""
    grpd_intervals = [[], ]
    curr_start, curr_stop = all_intervals[0][:2]
    for pk, sample_id in all_intervals:
        if pk.start < curr_stop:
            curr_stop = max(pk.stop, curr_stop)
            grpd_intervals[-1].append((pk, sample_id))
        else:
            curr_start, curr_stop = pk.start, pk.stop
            grpd_intervals.append([(pk, sample_id), ])
    return grpd_intervals


def merge_peaks_in_contig(all_s_peaks: Sequence[List[Peak]], pk_agg_fn: Callable,
                          oracle_pks: Optional[List[Peak]] = None,
                          use_nonoverlapping_peaks: bool = False):
    """Merge peaks in a single contig/strand; returns raw merged-peak tuples."""
    oracle_pks_iter = oracle_pks if oracle_pks is not None else []

    all_intervals = []
    for sample_id, peaks in enumerate([oracle_pks_iter, ] + list(all_s_peaks)):
        all_intervals.extend((pk, sample_id) for pk in peaks)
    all_intervals.sort()

    # NB: the initial (curr_start, curr_stop) is taken from the first *tuple*, i.e.
    # (Peak, sample_id) -- see BUGS.md #1. Kept for identical grouping.
    grpd_intervals = _group_overlapping(all_intervals)

    merged_pks = []
    if oracle_pks is None:
        for intervals in grpd_intervals:
            for merged_pk in iter_merge_grpd_intervals(
                    intervals, len(all_s_peaks), pk_agg_fn,
                    use_oracle_pks=False,
                    use_nonoverlapping_peaks=use_nonoverlapping_peaks):
                merged_pks.append(merged_pk)
    else:
        for intervals in grpd_intervals:
            for merged_pk in iter_matched_oracle_pks(
                    intervals, len(all_s_peaks), pk_agg_fn,
                    use_nonoverlapping_peaks=use_nonoverlapping_peaks):
                merged_pks.append(merged_pk)
    return merged_pks


def merge_peaks(all_s_peaks: Sequence[GroupedPeaks], pk_agg_fn: Callable,
                oracle_pks: Optional[GroupedPeaks] = None,
                use_nonoverlapping_peaks: bool = False) -> List[MergedPeak]:
    """Merge peaks over all contigs/strands, sorted by merged signal (descending, stable)."""
    if oracle_pks is not None:
        contigs = sorted(oracle_pks.keys())
    else:
        contigs = sorted(set(chain(*[list(s_peaks.keys()) for s_peaks in all_s_peaks])))

    merged_peaks = []
    for key in contigs:
        contig_oracle_pks = oracle_pks[key] if oracle_pks is not None else None
        # s_peaks are defaultdicts: a missing contig yields an empty list
        merged_contig_peaks = merge_peaks_in_contig(
            [s_peaks[key] for s_peaks in all_s_peaks],
            pk_agg_fn, contig_oracle_pks,
            use_nonoverlapping_peaks=use_nonoverlapping_peaks)
        merged_peaks.extend(
            MergedPeak(*(key + pk)) for pk in merged_contig_peaks)

    merged_peaks.sort(key=lambda x: x.merged_signal, reverse=True)
    return merged_peaks
