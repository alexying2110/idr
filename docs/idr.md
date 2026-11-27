# idr

Measure the reproducibility of peaks called on two replicates with the Irreproducible
Discovery Rate (Li, Brown, Huang & Bickel 2011). Peaks are matched across replicates (or to
an oracle/pooled peak list), ranked, and a two-component copula mixture is fitted. Every
peak gets a local and a global IDR.

`idr` has one step, so there are no subcommands. Two interfaces share one implementation:

* **new** (below): positional replicates, output directory, metadata file;
* **legacy** (IDR 2.0.4.2 flags, used by the ENCODE ChIP-seq/ATAC-seq pipelines): any call
  with `--samples`/`-s` is handled exactly as before (same flags, defaults, file names and
  byte-identical output). See "Legacy interface" below.

## Example Usage

```bash
# ENCODE-style: two relaxed replicate peak sets + pooled peaks, rank by p-value
idr rep1.narrowPeak.gz rep2.narrowPeak.gz -p pooled.narrowPeak.gz -r p.value -t 0.05 -m -o idr_out

# replicates from a directory (exactly two peak files inside)
idr peaks/ -p pooled.narrowPeak.gz -o idr_out

# SPP regionPeaks (TF ChIP-seq default ranking is signal.value)
idr rep1.regionPeak.gz rep2.regionPeak.gz -p pooled.regionPeak.gz -t 0.05

# legacy call, unchanged (ENCODE chip-seq-pipeline2 / atac-seq-pipeline)
idr --samples rep1.narrowPeak.gz rep2.narrowPeak.gz --peak-list pooled.narrowPeak.gz \
    --input-file-type narrowPeak --output-file out.txt --rank p.value \
    --soft-idr-threshold 0.05 --plot --use-best-multisummit-IDR --log-output-file out.log
```

## Arguments

Replicate peak files are the positional input: files, globs or directories (expanded to
files with a peak extension: `.narrowPeak`, `.regionPeak`, `.broadPeak`, `.bed`, `.gff`,
`.gtf`, each optionally `.gz`). Missing, empty or wrongly named files are dropped with a
one-line message on stderr. After that there must be exactly two files, or `idr` exits 1.

### `-p`, `--peak-list`
Oracle peak list (e.g. peaks called on pooled reads). Each oracle peak is matched to the best
overlapping peak of each replicate (closest summit, then largest overlap, then highest score).
Without it, overlapping replicate peaks are merged. Default: none.

### `-r`, `--rank`
Ranking measure: `signal.value`, `p.value`, `q.value`, `score`, or a 1-based column number
(bed). Default: `signal.value` (narrowPeak/broadPeak), `score` (gff). bed needs it set (see BUGS.md #1).

### `-t`, `--threshold`
IDR threshold for the thresholded output file and the summary in the log. Default: `0.05`.

### `-i`, `--idr-threshold`
Only peaks with global IDR <= this are written to the unthresholded file. Default: `1` (all).

### `-f`, `--input-type`
`narrowPeak`, `broadPeak`, `bed` or `gff`. Default: detected from the extensions
(`.regionPeak` = narrowPeak); mixed types are an error.

### `-O`, `--output-type`
`narrowPeak`, `broadPeak` or `bed`. Default: the input type (`bed` for gff).

### `-o`, `--out`
Output directory. Default: `./<DATETIME>_idr` (DATETIME = `%Y%m%dT%H%M%S`).

### `-n`, `--name`
Prefix of the output files. Default: `idr`.

### `-m`, `--best-multisummit`
Give all peaks of a multi-summit region (same chrom/start/end) the best IDR of the region.
ENCODE uses this for MACS2 peaks. Default: off.

### `-M`, `--merge-method`
How peaks are aggregated when merged: `sum`, `avg`, `min`, `max`. Default: `sum` for
signal/score/columns, `min` for p/q-values.

### `-u`, `--use-nonoverlapping-peaks`
Keep peaks that have no match in every replicate (missing signal = 0). Default: off.

### `-P`, `--no-plot`
Do not write the diagnostic PNGs. Default: plots are written.

### `--only-merge-peaks`
Only write the merged peak list (IDR columns set to 1). Default: off.

### `--old-output-format`
Pre-2.0 column layout. Default: off.

### `-S`, `--seed`
Seed of the random tie-breaking between equal ranking values. Default: `0`.

### `--max-iter`, `--convergence-eps`
Max outer iterations and convergence tolerance of the fit. Defaults: `3000`, `1e-6`.

### `--initial-mu`, `--initial-sigma`, `--initial-rho`, `--initial-mix-param`
Starting point of the fit. Defaults: `0.1`, `1.0`, `0.2`, `0.5`.

### `--fix-mu`, `--fix-sigma`
Keep mu / sigma at the initial value (fit by coordinate ascent). Default: off.

### `--allow-negative-scores`
Accept negative ranking values (e.g. SPP q-values). Default: off (error).

### `--dont-filter-peaks-below-noise-mean`
Do not force local IDR = 1 for peaks whose pseudo values sum below 0. Default: off.

### `-@`, `--threads`
Threads for the EM step. The output is bit-identical for any value. Default: `1`
(or `$IDR_THREADS`; the legacy interface reads only `$IDR_THREADS`).

### `-v`, `--verbose` / `-q`, `--quiet`
More / no status messages.

### `-V`, `--version`, `-h`, `--help`
Version / help.

## Output

```
<out_dir>/
  IDR_METADATA.txt                     # date, version, command, inputs, every resolved parameter
  idr.log                              # fitted parameters and pass counts (legacy --log-output-file)
  idr.unthresholded-peaks.txt          # all merged peaks (legacy --output-file), see columns below
  idr.idr0.05.txt                      # same columns, only peaks with global IDR <= -t
  idr.unthresholded-peaks.txt.png      # diagnostic plot (unless -P)
  idr.unthresholded-peaks.txt.noalternatesummitpeaks.png   # with -m only
```

narrowPeak output columns: chrom, start, end, name (`.`), score
`min(int(-125*log2(IDR)), 1000)`, strand, signalValue, p-value, q-value, summit,
-log10(local IDR), -log10(global IDR), then for each replicate: start, end, signal, summit.
broadPeak drops the summit columns; bed keeps the first six plus the IDR and replicate columns.

## Notes

- Output is byte-identical to IDR 2.0.4.2 run with numpy 1.21 (Python 3.8), for both
  interfaces. With numpy >= 2 the *original* code gives slightly different IDR values on
  inputs with more than 8192 merged peaks (BUGS.md #3); this version always uses the
  numpy-1.21 summation order, so results no longer depend on the environment.
- Floating-point results are reproduced on the platform the golden files were made on
  (macOS arm64). The original itself was not bit-reproducible across platforms (libm `erf`,
  FMA contraction), and neither is this version.
- Inputs should be **relaxed** peak sets (e.g. MACS2 p < 0.01 capped at 300k, or SPP 300k),
  not thresholded ones; IDR needs the noise component to fit the mixture.
- Ctrl+C removes the output directory if `idr` created it.
- `-g/--genome` is not needed: IDR does not use chromosome sizes. (ENCODE clips peaks to the
  chromosome ends after IDR with `bedClip`.)

## TODOs

- Port peak loading/matching (about 15 s on 300k-peak inputs) to Rust.
- Optional fixes for BUGS.md #1, #2, #6 behind explicit flags.
- Optional ENCODE-style post-processing (clip to chrom sizes with `-g`, sort, uniq) of the thresholded file.
