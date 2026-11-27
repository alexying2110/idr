"""Formatting and writing IDR result lines (exact 2.0.4.2 output format)."""
from __future__ import annotations

import math

import numpy

import idr
from idr import log
from idr.merge import mean

#: index of the ranking measure among (signalValue, pValue, qValue)
SIGNAL_TYPE_COLUMN = {"signal.value": 0, "p.value": 1, "q.value": 2}


def build_idr_output_line_with_bed6(
        m_pk, IDR, localIDR, output_file_type, signal_type,
        use_oracle_peak_values=True):
    """One output line: bed6 [+ narrowPeak/broadPeak columns] + IDR + per-replicate peaks.

    Columns (narrowPeak): chrom start end name score strand signalValue pValue qValue
    summit -log10(localIDR) -log10(IDR) then, per replicate, start end signal summit.
    """
    rv = [m_pk.chrm, str(m_pk.start), str(m_pk.stop),
          ".", "%i" % (min(1000, int(-125 * math.log2(IDR + 1e-12)))), m_pk.strand]
    if output_file_type == 'bed':
        pass
    elif output_file_type in ('narrowPeak', 'broadPeak'):
        # use the oracle peak's values for the score columns when there is one
        if use_oracle_peak_values and 0 in m_pk.pks:
            signal_values = [
                m_pk.pks[0].signalValue, m_pk.pks[0].pValue, m_pk.pks[0].qValue]
            signal_values = ["%.5f" % x for x in signal_values]
        else:
            # unused score columns are -1 per the format standard
            signal_values = ["-1", "-1", "-1"]
            signal_values[SIGNAL_TYPE_COLUMN[signal_type]] = ("%.5f" % m_pk.merged_signal)
        rv.extend(signal_values)
        if output_file_type == 'narrowPeak':
            rv.append(str(-1 if m_pk.summit is None
                          else m_pk.summit - m_pk.start))
    else:
        raise ValueError("Unrecognized output format '{}'".format(output_file_type))

    rv.append("%f" % -math.log10(max(1e-5, localIDR)))
    rv.append("%f" % -math.log10(max(1e-5, IDR)))

    for key, signal in enumerate(m_pk.signals):
        # key 0 is the oracle peak, replicates start at 1
        key += 1
        if m_pk.pks[key] is None:
            rv.append("-1")
            rv.append("-1")
            rv.append("%.5f" % signal)
            if output_file_type == 'narrowPeak':
                rv.append("-1")
        else:
            rv.append("%i" % min(x.start for x in m_pk.pks[key]))
            rv.append("%i" % max(x.stop for x in m_pk.pks[key]))
            rv.append("%.5f" % signal)
            if output_file_type == 'narrowPeak':
                rv.append("%i" % int(
                    mean(x.summit - x.start for x in m_pk.pks[key] if x.summit is not None)
                ))

    return "\t".join(rv)


def build_backwards_compatible_idr_output_line(
        m_pk, IDR, localIDR, output_file_type, signal_type):
    """Pre-2.0 output format (--use-old-output-format)."""
    rv = [m_pk.chrm, ]
    for key, signal in enumerate(m_pk.signals):
        rv.append("%i" % min(x.start for x in m_pk.pks[key + 1]))
        rv.append("%i" % max(x.stop for x in m_pk.pks[key + 1]))
        rv.append(".")
        rv.append("%.5f" % signal)

    rv.append("%.5f" % localIDR)
    rv.append("%.5f" % IDR)
    rv.append(m_pk.strand)

    return "\t".join(rv)


def write_results_to_file(merged_peaks, output_file,
                          output_file_type, signal_type,
                          max_allowed_idr=1.0,
                          soft_max_allowed_idr=1.0,
                          localIDRs=None, IDRs=None,
                          useBackwardsCompatibleOutput=False):
    """Write peaks with global IDR <= max_allowed_idr and log pass counts."""
    if useBackwardsCompatibleOutput:
        build_idr_output_line = build_backwards_compatible_idr_output_line
    else:
        build_idr_output_line = build_idr_output_line_with_bed6

    log("Writing results to file", "VERBOSE")

    if localIDRs is None or IDRs is None:
        assert IDRs is None
        assert localIDRs is None
        localIDRs = numpy.ones(len(merged_peaks))
        IDRs = numpy.ones(len(merged_peaks))

    num_peaks_passing_hard_thresh = 0
    num_peaks_passing_soft_thresh = 0
    lines = []
    # .tolist() gives Python floats: same values (and same %-formatting) as numpy scalars
    for localIDR, IDR, merged_peak in zip(
            localIDRs.tolist(), IDRs.tolist(), merged_peaks):
        if max_allowed_idr is not None and IDR > max_allowed_idr:
            continue
        num_peaks_passing_hard_thresh += 1
        if IDR <= soft_max_allowed_idr:
            num_peaks_passing_soft_thresh += 1
        lines.append(build_idr_output_line(
            merged_peak, IDR, localIDR, output_file_type, signal_type))
    if lines:
        output_file.write("\n".join(lines) + "\n")

    if len(merged_peaks) == 0:
        return

    log("Number of reported peaks - {}/{} ({:.1f}%)\n".format(
        num_peaks_passing_hard_thresh, len(merged_peaks),
        100 * float(num_peaks_passing_hard_thresh) / len(merged_peaks)))

    log("Number of peaks passing IDR cutoff of {} - {}/{} ({:.1f}%)\n".format(
        soft_max_allowed_idr,
        num_peaks_passing_soft_thresh, len(merged_peaks),
        100 * float(num_peaks_passing_soft_thresh) / len(merged_peaks)))
