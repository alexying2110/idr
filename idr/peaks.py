"""Peak records and peak-file loaders (narrowPeak / broadPeak / bed / gff)."""
from __future__ import annotations

import gzip
import io
from collections import defaultdict, namedtuple
from typing import IO, Dict, List, Optional, Tuple

import idr

Peak = namedtuple(
    'Peak', ['chrm', 'strand', 'start', 'stop', 'signal', 'summit',
             'signalValue', 'pValue', 'qValue'])
# NB: the typename is 'Peak' in the original as well; kept for identical reprs.
MergedPeak = namedtuple(
    'Peak', ['chrm', 'strand', 'start', 'stop', 'summit',
             'merged_signal', 'signals', 'pks'])

#: Peaks grouped by (chromosome, strand), in file order.
GroupedPeaks = Dict[Tuple[str, str], List[Peak]]

#: Column index of each ranking measure in narrowPeak/broadPeak files.
NARROWPEAK_SIGNAL_INDEX = {"score": 4, "signal.value": 6, "p.value": 7, "q.value": 8}


def open_peak_file(fname: str) -> IO[str]:
    """Open a (possibly gzipped) text peak file."""
    if fname.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(fname, 'rb'))
    return open(fname, 'r')


def _data_lines(fp):
    for line in fp:
        if line.startswith("#") or line.startswith("track"):
            continue
        yield line.split()


def load_gff(fp) -> GroupedPeaks:
    """Load GFF peaks; the score (column 6) is the signal."""
    grpd_peaks = defaultdict(list)
    for data in _data_lines(fp):
        signal = float(data[5])
        peak = Peak(data[0], data[6],
                    int(float(data[3])), int(float(data[4])),
                    signal, None,
                    None, None, None)
        grpd_peaks[(peak.chrm, peak.strand)].append(peak)
    return grpd_peaks


def load_bed(fp, signal_index: int,
             peak_summit_index: Optional[int] = None) -> GroupedPeaks:
    """Load BED-like peaks (bed6+, narrowPeak, broadPeak).

    ``signal_index`` is the 0-based column used for ranking. ``peak_summit_index`` is the
    column holding the summit offset (narrowPeak: 9); -1 there means "no summit".
    Columns 7-9 (signalValue, pValue, qValue) are always parsed, as in the original, so
    plain BED6 input raises IndexError.
    """
    grpd_peaks = defaultdict(list)
    for data in _data_lines(fp):
        signal = float(data[signal_index])
        if idr.ONLY_ALLOW_NON_NEGATIVE_VALUES and signal < 0:
            raise ValueError("Invalid Signal Value: {:e}".format(signal))
        if peak_summit_index is None or int(data[peak_summit_index]) == -1:
            summit = None
        else:
            summit = int(data[peak_summit_index]) + int(float(data[1]))
        assert summit is None or summit >= 0
        peak = Peak(data[0], data[5],
                    int(float(data[1])), int(float(data[2])),
                    signal, summit,
                    float(data[6]), float(data[7]), float(data[8]))
        grpd_peaks[(peak.chrm, peak.strand)].append(peak)
    return grpd_peaks
