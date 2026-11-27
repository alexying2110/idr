"""Backward-compatible module: ``import idr.idr`` and ``idr.idr.main()`` keep working.

The implementation now lives in `idr.peaks`, `idr.merge`, `idr.scores`, `idr.output`,
`idr.plot`, `idr.core` and `idr.legacy`.
"""
from idr.core import load_samples, run  # noqa: F401
from idr.legacy import parse_args  # noqa: F401
from idr.merge import (  # noqa: F401
    iter_matched_oracle_pks, iter_merge_grpd_intervals, mean, merge_peaks,
    merge_peaks_in_contig)
from idr.output import (  # noqa: F401
    build_backwards_compatible_idr_output_line, build_idr_output_line_with_bed6,
    write_results_to_file)
from idr.peaks import MergedPeak, Peak, load_bed, load_gff  # noqa: F401
from idr.scores import (  # noqa: F401
    build_rank_vectors, calc_global_IDR, calc_local_IDR,
    correct_multi_summit_peak_IDR_values, fit_model_and_calc_local_idr)


def main():
    """Legacy entry point (reads sys.argv)."""
    from idr.legacy import main as legacy_main
    legacy_main()


if __name__ == '__main__':
    main()
