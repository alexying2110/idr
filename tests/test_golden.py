"""Byte-identical output vs. the original IDR 2.0.4.2 (golden files from baseline/COMMANDS.sh)."""
import os

import pytest

from conftest import GOLDEN, POOLED, REP1, REP2, run_idr

CASES = {
    # the exact ENCODE chip-seq-pipeline2 / atac-seq-pipeline invocation
    "smoke_encode_signal": ["--samples", REP1, REP2, "--peak-list", POOLED,
                            "--input-file-type", "narrowPeak", "--rank", "signal.value",
                            "--soft-idr-threshold", "0.05", "--plot",
                            "--use-best-multisummit-IDR"],
    "smoke_merge_default": ["--samples", REP1, REP2],
    "smoke_fixmu": ["--samples", REP1, REP2, "--peak-list", POOLED, "--fix-mu",
                    "--fix-sigma", "--initial-mu", "2.5", "--initial-sigma", "1.2"],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_legacy_cli_matches_original(case, tmp_path):
    out, log = tmp_path / "out.txt", tmp_path / "log.txt"
    res = run_idr(CASES[case] + ["--output-file", str(out), "--log-output-file", str(log)])
    assert res.returncode == 0, res.stderr
    for name, path in (("out.txt", out), ("log.txt", log)):
        with open(os.path.join(GOLDEN, case, name), "rb") as fp:
            assert path.read_bytes() == fp.read(), name
    if "--plot" in CASES[case]:
        assert (tmp_path / "out.txt.png").stat().st_size > 0
        assert (tmp_path / "out.txt.noalternatesummitpeaks.png").stat().st_size > 0
