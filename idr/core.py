"""The IDR run: load + merge peaks, rank, fit, score, write, plot.

Both command-line interfaces (legacy flags in `idr.legacy`, new interface in `idr.cli`)
build an ``argparse.Namespace`` with the attributes used here and call `run`.
"""
from __future__ import annotations

import numpy

import idr
from idr import log
from idr.merge import MERGE_FUNCTIONS, merge_peaks
from idr.output import write_results_to_file
from idr.peaks import NARROWPEAK_SIGNAL_INDEX, load_bed, load_gff
from idr.scores import (
    build_rank_vectors,
    calc_global_IDR,
    correct_multi_summit_peak_IDR_values,
    fit_model_and_calc_local_idr,
)

MIN_MERGED_PEAKS = 20


def load_samples(args):
    """Load both replicates (+ optional oracle list) and merge them.

    Returns (merged peaks sorted by merged signal, signal type name).
    """
    log("Loading the peak files", 'VERBOSE')
    if args.input_file_type in ['narrowPeak', 'broadPeak']:
        signal_type = 'signal.value' if args.rank is None else args.rank
        try:
            signal_index = NARROWPEAK_SIGNAL_INDEX[signal_type]
        except KeyError:
            raise ValueError(
                "Unrecognized signal type for {} filetype: '{}'".format(
                    args.input_file_type, signal_type))

        if args.peak_merge_method is not None:
            peak_merge_fn = MERGE_FUNCTIONS[args.peak_merge_method]
        elif signal_index in (4, 6):
            peak_merge_fn = sum
        else:
            peak_merge_fn = min
        summit_index = 9 if args.input_file_type == 'narrowPeak' else None
        f1, f2 = [load_bed(fp, signal_index, summit_index) for fp in args.samples]
        oracle_pks = (load_bed(args.peak_list, signal_index, summit_index)
                      if args.peak_list is not None else None)
    elif args.input_file_type in ['bed', ]:
        if args.rank is None:
            signal_type = 'score'
        if args.rank == 'score':
            signal_type = 'score'
            signal_index = 4
        else:
            # NB: rank=None also lands here and fails (see BUGS.md #3)
            try:
                signal_index = int(args.rank) - 1
                signal_type = "COL%i" % (signal_index + 1)
            except ValueError:
                raise ValueError("For bed files --signal-type must either "
                                 + "be set to score or an index specifying "
                                 + "the column to use.")

        peak_merge_fn = (sum if args.peak_merge_method is None
                         else MERGE_FUNCTIONS[args.peak_merge_method])
        f1, f2 = [load_bed(fp, signal_index) for fp in args.samples]
        oracle_pks = (load_bed(args.peak_list, signal_index)
                      if args.peak_list is not None else None)
    elif args.input_file_type in ['gff', ]:
        if args.rank is None:
            signal_type = 'score'
        else:
            assert args.rank == 'score'
            # NB: signal_type stays unset here (see BUGS.md #3)
        peak_merge_fn = (sum if args.peak_merge_method is None
                         else MERGE_FUNCTIONS[args.peak_merge_method])
        f1, f2 = [load_gff(fp) for fp in args.samples]
        oracle_pks = load_gff(args.peak_list) if args.peak_list is not None else None
    else:
        raise ValueError("Unrecognized file type: '{}'".format(args.input_file_type))

    log("Merging peaks", 'VERBOSE')
    merged_peaks = merge_peaks([f1, f2], peak_merge_fn,
                               oracle_pks, args.use_nonoverlapping_peaks)
    return merged_peaks, signal_type


def run(args) -> None:
    """Run IDR end to end. ``args.output_file`` is an open text file."""
    from idr.plot import plot

    merged_peaks, signal_type = load_samples(args)
    s1 = numpy.array([pk.signals[0] for pk in merged_peaks])
    s2 = numpy.array([pk.signals[1] for pk in merged_peaks])

    log("Ranking peaks", 'VERBOSE')
    r1, r2 = build_rank_vectors(merged_peaks)

    if args.only_merge_peaks:
        localIDRs, IDRs = None, None
    else:
        if len(merged_peaks) < MIN_MERGED_PEAKS:
            error_msg = "Peak files must contain at least 20 peaks post-merge"
            error_msg += "\nHint: Merged peaks were written to the output file"
            write_results_to_file(
                merged_peaks, args.output_file,
                args.output_file_type, signal_type)
            raise ValueError(error_msg)

        localIDRs = fit_model_and_calc_local_idr(
            r1, r2,
            starting_point=(
                args.initial_mu, args.initial_sigma,
                args.initial_rho, args.initial_mix_param),
            max_iter=args.max_iter,
            convergence_eps=args.convergence_eps,
            fix_mu=args.fix_mu, fix_sigma=args.fix_sigma)

        if args.use_best_multisummit_IDR:
            # plot only the best summit of each multi-summit region
            update_indices, localIDRs = correct_multi_summit_peak_IDR_values(
                localIDRs, merged_peaks)
            IDRs = calc_global_IDR(localIDRs)
            if args.plot:
                plot(args.soft_idr_threshold,
                     [s1[update_indices], s2[update_indices]],
                     [r1[update_indices], r2[update_indices]],
                     IDRs[update_indices],
                     args.output_file.name + ".noalternatesummitpeaks")
        else:
            IDRs = calc_global_IDR(localIDRs)

        if args.plot:
            plot(args.soft_idr_threshold, [s1, s2], [r1, r2], IDRs,
                 args.output_file.name)

    write_results_to_file(
        merged_peaks,
        args.output_file,
        args.output_file_type,
        signal_type,
        localIDRs=localIDRs,
        IDRs=IDRs,
        max_allowed_idr=args.idr_threshold,
        soft_max_allowed_idr=args.soft_idr_threshold,
        useBackwardsCompatibleOutput=args.use_old_output_format)
    args.output_file.close()

    # new CLI only: also write the peaks passing the soft threshold
    thresholded = getattr(args, 'thresholded_output_file', None)
    if thresholded is not None and IDRs is not None:
        with open(thresholded, "w") as ofp:
            quiet, idr.QUIET = idr.QUIET, True
            try:
                write_results_to_file(
                    merged_peaks, ofp, args.output_file_type, signal_type,
                    localIDRs=localIDRs, IDRs=IDRs,
                    max_allowed_idr=min(args.idr_threshold, args.soft_idr_threshold),
                    soft_max_allowed_idr=args.soft_idr_threshold,
                    useBackwardsCompatibleOutput=args.use_old_output_format)
            finally:
                idr.QUIET = quiet
