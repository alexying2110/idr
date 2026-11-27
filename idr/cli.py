"""``idr`` entry point: new kltk-style interface plus the legacy 2.0.4.2 flags.

* Legacy (what ENCODE pipelines use) -- any invocation containing ``--samples``/``-s``::

      idr --samples r1.narrowPeak r2.narrowPeak --peak-list pooled.narrowPeak ...

* New::

      idr r1.narrowPeak.gz r2.narrowPeak.gz -p pooled.narrowPeak.gz -r p.value -t 0.05 -o out/

See docs/idr.md for every flag.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import os
import shutil
import signal
import sys
from typing import List, Optional, Tuple

import idr
from idr import legacy

PEAK_EXTENSIONS = {
    ".narrowpeak": "narrowPeak",
    ".regionpeak": "narrowPeak",
    ".broadpeak": "broadPeak",
    ".bed": "bed",
    ".gff": "gff",
    ".gtf": "gff",
}
RANK_CHOICES = "signal.value, p.value, q.value, score, or a 1-based column number"


def detect_file_type(path: str) -> Optional[str]:
    """Input type from the file extension (``.gz`` ignored); None if unknown."""
    name = path.lower()
    if name.endswith(".gz"):
        name = name[:-3]
    return PEAK_EXTENSIONS.get(os.path.splitext(name)[1])


def _warn(msg: str) -> None:
    print("idr: " + msg, file=sys.stderr)


def expand_inputs(items: List[str]) -> List[str]:
    """Expand files, globs and directories into peak files; drop invalid ones with a note."""
    out = []
    for item in items:
        if os.path.isdir(item):
            candidates = sorted(os.path.join(item, f) for f in os.listdir(item))
            candidates = [c for c in candidates
                          if os.path.isfile(c) and detect_file_type(c)]
        else:
            matches = sorted(glob.glob(item))
            candidates = matches if matches else [item]
        for c in candidates:
            if not os.path.isfile(c):
                _warn("skipping %s: no such file" % c)
            elif detect_file_type(c) is None:
                _warn("skipping %s: not a peak file (%s[.gz])"
                      % (c, "/".join(sorted(PEAK_EXTENSIONS))))
            elif os.path.getsize(c) == 0:
                _warn("skipping %s: empty file" % c)
            else:
                out.append(c)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="idr",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="IDR %s: reproducibility of peaks between two replicates "
                    "(Li et al. 2011).\n\nThe legacy interface "
                    "(idr --samples A B ...) is still accepted." % idr.__version__,
        epilog="Example: idr rep1.narrowPeak.gz rep2.narrowPeak.gz "
               "-p pooled.narrowPeak.gz -r p.value -t 0.05 -o idr_out")
    p.add_argument("inputs", nargs="*", metavar="REPLICATE",
                   help="exactly two replicate peak files (files, globs or a directory)")
    p.add_argument("-p", "--peak-list", metavar="POOLED",
                   help="oracle peak list, e.g. peaks called on pooled reads")
    p.add_argument("-r", "--rank", default=None,
                   help="ranking measure: " + RANK_CHOICES +
                        " (default: signal.value; score for bed/gff)")
    p.add_argument("-t", "--threshold", type=float, default=idr.DEFAULT_SOFT_IDR_THRESH,
                   help="IDR threshold for the thresholded output and the summary "
                        "(default: %(default)s)")
    p.add_argument("-i", "--idr-threshold", type=float, default=idr.DEFAULT_IDR_THRESH,
                   help="only report peaks with global IDR <= this in the "
                        "unthresholded file (default: %(default)s = all)")
    p.add_argument("-f", "--input-type", choices=["narrowPeak", "broadPeak", "bed", "gff"],
                   help="input format (default: from the file extension)")
    p.add_argument("-O", "--output-type", choices=["narrowPeak", "broadPeak", "bed"],
                   help="output format (default: input format, bed for gff)")
    p.add_argument("-o", "--out", help="output directory (default: ./<DATETIME>_idr)")
    p.add_argument("-n", "--name", default="idr", help="output file prefix (default: idr)")
    p.add_argument("-m", "--best-multisummit", action="store_true",
                   help="give multi-summit peaks the best IDR of their region "
                        "(ENCODE uses this for MACS2 peaks)")
    p.add_argument("-M", "--merge-method", choices=["sum", "avg", "min", "max"],
                   help="how overlapping peaks are merged (default: sum for "
                        "signal/score, min for p/q-value)")
    p.add_argument("-u", "--use-nonoverlapping-peaks", action="store_true",
                   help="keep peaks without a match in every replicate (signal 0)")
    p.add_argument("-P", "--no-plot", action="store_true", help="do not write plots")
    p.add_argument("--only-merge-peaks", action="store_true",
                   help="only write the merged peak list (no model fit)")
    p.add_argument("--old-output-format", action="store_true",
                   help="pre-2.0 output columns")
    p.add_argument("-S", "--seed", type=int, default=0,
                   help="random seed for breaking rank ties (default: 0)")
    p.add_argument("--max-iter", type=int, default=idr.MAX_ITER_DEFAULT,
                   help="max EM iterations (default: %(default)s)")
    p.add_argument("--convergence-eps", type=float, default=idr.CONVERGENCE_EPS_DEFAULT,
                   help="convergence tolerance (default: %(default)s)")
    p.add_argument("--initial-mu", type=float, default=idr.DEFAULT_MU)
    p.add_argument("--initial-sigma", type=float, default=idr.DEFAULT_SIGMA)
    p.add_argument("--initial-rho", type=float, default=idr.DEFAULT_RHO)
    p.add_argument("--initial-mix-param", type=float, default=idr.DEFAULT_MIX_PARAM)
    p.add_argument("--fix-mu", action="store_true", help="keep mu at its initial value")
    p.add_argument("--fix-sigma", action="store_true", help="keep sigma at its initial value")
    p.add_argument("--allow-negative-scores", action="store_true",
                   help="accept negative ranking values")
    p.add_argument("--dont-filter-peaks-below-noise-mean", action="store_true",
                   help="do not force local IDR=1 for peaks below the noise mean")
    p.add_argument("-@", "--threads", type=int, default=idr.THREADS,
                   help="threads for the EM step; output is identical for any value "
                        "(default: %(default)s, or $IDR_THREADS)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    p.add_argument("-q", "--quiet", action="store_true", help="no status messages")
    p.add_argument("-V", "--version", action="version", version="IDR %s" % idr.__version__)
    return p


def default_out_dir(now: Optional[datetime.datetime] = None) -> str:
    now = now or datetime.datetime.now()
    return os.path.join(os.getcwd(), now.strftime("%Y%m%dT%H%M%S") + "_idr")


def resolve(argv: List[str]) -> Tuple[argparse.Namespace, dict]:
    """Parse the new interface into the legacy Namespace used by `idr.core.run`."""
    parser = build_parser()
    a = parser.parse_args(argv)
    reps = expand_inputs(a.inputs)
    if len(reps) != 2:
        _warn("need exactly 2 valid replicate peak files, got %d" % len(reps))
        sys.exit(1)
    if a.peak_list:
        pooled = expand_inputs([a.peak_list])
        if len(pooled) != 1:
            _warn("invalid --peak-list %s" % a.peak_list)
            sys.exit(1)
        a.peak_list = pooled[0]

    types = {detect_file_type(f) for f in reps + ([a.peak_list] if a.peak_list else [])}
    input_type = a.input_type
    if input_type is None:
        if len(types) != 1:
            _warn("inputs have mixed types %s; set -f/--input-type" % sorted(types))
            sys.exit(1)
        input_type = types.pop()

    out_dir = os.path.abspath(a.out) if a.out else default_out_dir()
    prefix = os.path.join(out_dir, a.name)
    ns = argparse.Namespace(
        samples=reps, peak_list=a.peak_list, input_file_type=input_type,
        rank=a.rank, output_file=prefix + ".unthresholded-peaks.txt",
        output_file_type=a.output_type, log_output_file=prefix + ".log",
        idr_threshold=a.idr_threshold, soft_idr_threshold=a.threshold,
        use_old_output_format=a.old_output_format, plot=not a.no_plot,
        use_nonoverlapping_peaks=a.use_nonoverlapping_peaks,
        peak_merge_method=a.merge_method, initial_mu=a.initial_mu,
        initial_sigma=a.initial_sigma, initial_rho=a.initial_rho,
        initial_mix_param=a.initial_mix_param, fix_mu=a.fix_mu, fix_sigma=a.fix_sigma,
        dont_filter_peaks_below_noise_mean=a.dont_filter_peaks_below_noise_mean,
        use_best_multisummit_IDR=a.best_multisummit,
        allow_negative_scores=a.allow_negative_scores, random_seed=a.seed,
        max_iter=a.max_iter, convergence_eps=a.convergence_eps,
        only_merge_peaks=a.only_merge_peaks, verbose=a.verbose, quiet=a.quiet,
        thresholded_output_file="%s.idr%g.txt" % (prefix, a.threshold),
        threads=max(1, a.threads),
    )
    meta = {"out_dir": out_dir, "replicate_1": reps[0], "replicate_2": reps[1],
            "peak_list": a.peak_list or "none", "input_type": input_type}
    return ns, meta


def write_metadata(ns: argparse.Namespace, meta: dict, argv: List[str]) -> None:
    lines = ["date\t%s" % datetime.datetime.now().isoformat(timespec="seconds"),
             "version\tIDR %s" % idr.__version__,
             "command\tidr %s" % " ".join(argv)]
    lines += ["%s\t%s" % kv for kv in meta.items()]
    for key in sorted(vars(ns)):
        if key not in ("samples", "peak_list", "input_file_type"):
            lines.append("%s\t%s" % (key, getattr(ns, key)))
    text = "\n".join(lines) + "\n"
    with open(os.path.join(meta["out_dir"], "IDR_METADATA.txt"), "w") as fp:
        fp.write(text)
    if not ns.quiet:
        sys.stderr.write(text)


def run_new(argv: List[str]) -> None:
    from idr.core import run
    from idr.peaks import open_peak_file

    ns, meta = resolve(argv)
    out_dir = meta["out_dir"]
    created = not os.path.exists(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    def on_interrupt(signum, frame):
        if created:
            shutil.rmtree(out_dir, ignore_errors=True)
        _warn("interrupted; removed partial output %s" % out_dir if created
              else "interrupted")
        sys.exit(130)

    signal.signal(signal.SIGINT, on_interrupt)
    write_metadata(ns, meta, argv)

    ns.samples = [open_peak_file(f) for f in ns.samples]
    ns.peak_list = open_peak_file(ns.peak_list) if ns.peak_list else None
    ns.output_file = open(ns.output_file, "w")
    ns.log_output_file = open(ns.log_output_file, "w")
    idr.log_ofp = ns.log_output_file
    idr.THREADS = ns.threads
    legacy.finalize_args(ns)
    try:
        run(ns)
    finally:
        if idr.log_ofp is not sys.stderr:
            idr.log_ofp.close()
            idr.log_ofp = sys.stderr
    if not ns.quiet:
        with open(os.path.join(out_dir, os.path.basename(ns.output_file.name)
                               .replace(".unthresholded-peaks.txt", ".log"))) as fp:
            sys.stderr.write(fp.read())


def is_legacy(argv: List[str]) -> bool:
    """Legacy calls always pass --samples/-s (required there, unused by the new CLI)."""
    return any(a in ("--samples", "-s") or a.startswith("--samples=")
               or (a.startswith("--sa") and "--samples".startswith(a.split("=")[0]))
               for a in argv)


def main(argv: Optional[List[str]] = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if is_legacy(argv):
        try:
            legacy.main(argv)
        except BaseException:
            # the original bin/idr echoed the command line on any error
            print(" ".join(sys.argv))
            raise
        return
    if not argv:
        build_parser().print_usage(sys.stderr)
        sys.stderr.write("Run 'idr -h' for all options. Legacy: idr --samples A B [...]\n")
        sys.exit(1)
    run_new(argv)


if __name__ == "__main__":
    main()
