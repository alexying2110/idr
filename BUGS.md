# Known issues in the original IDR 2.0.4.2

Found while refactoring. **None of these are fixed silently**: the refactored code keeps the
original behaviour (the gate requires byte-identical output). Fixes, if wanted, will only be
offered behind explicit flags.

| # | Where (original) | What | Impact | Repro |
|---|---|---|---|---|
| 1 | `idr.py: load_samples`, bed branch | `--input-file-type bed` without `--rank` crashes: `int(None)` -> `TypeError` (help says the default is `score`). | bed users must pass `--rank score` or a column. | `idr --samples a.bed b.bed --input-file-type bed` |
| 2 | `idr.py: load_samples`, gff branch | `--input-file-type gff --rank score` crashes with `UnboundLocalError: signal_type` (only the no-`--rank` path sets it). | gff with an explicit rank fails. | `idr --samples a.gff b.gff --input-file-type gff --rank score` |
| 3 | numerics (all `.sum()`/`.mean()`) | Results depend on the installed **numpy version**: numpy 1.21 reduces float64 in 8192-element buffers, numpy 2.x in one pairwise tree. On a 100k-peak run ~17% of lines differ in the 6th decimal of the IDR columns (thresholded peak sets can differ at the boundary). | Same input, different output across environments. The refactor pins the numpy-1.21 order (`src/pairwise.rs`), so output is now environment-independent and equals the numpy-1.21 baseline. | run original on numpy 1.21 vs >= 2 on >8192 merged peaks |
| 4 | `idr.py: merge_peaks_in_contig` | Initial `curr_start, curr_stop = all_intervals[0][:2]` takes a `(Peak, sample_id)` tuple, so `curr_stop` is a sample id. The first group is always empty. | Harmless (empty group yields nothing). | code reading |
| 5 | `idr.py: build_idr_output_line_with_bed6` | Error path references undefined `outputFormat` -> `NameError` instead of the intended `ValueError`. | Unreachable from the CLI (argparse choices). Refactor raises the intended `ValueError`. | code reading |
| 6 | output, per-replicate summit column | If none of a replicate's merged peaks has a summit, `int(mean([]))` prints `0` instead of `-1`. | Misleading summit column for summit-less narrowPeaks (summit = -1). | narrowPeak inputs with column 10 = -1 |
| 7 | `optimization.py: EM_iteration / CA_iteration` | Convergence checks are `assert` statements; under `python -O` they are skipped and a decreasing likelihood no longer aborts. When they fire, the user gets a bare `AssertionError`. | Rare; the Rust EM raises `AssertionError` with a message at the same point. | n/a |
| 8 | `idr.py: plot` | Titles say "red >= IDR" but points are red only when IDR > threshold. | Cosmetic. | code reading |
| 9 | ties in `build_rank_vectors` | Ties are broken with `numpy.random.random` from the legacy global RNG (seed 0). Output depends on this RNG stream; numpy keeps it stable, but any extra global RNG draw before ranking changes results. | Reproducible only with the legacy `numpy.random` API. | n/a |
| 10 | performance | Global IDR is `O(N^2)` (`x[:rank].mean()` per peak) and pseudo values are inverted separately for two replicates that share N and theta. | ~15 min per ENCODE TF run. Fixed exactly in the refactor (see README). | n/a |
