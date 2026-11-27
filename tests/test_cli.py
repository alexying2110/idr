"""New kltk-style interface."""
import os

from conftest import POOLED, REP1, REP2, run_idr

from idr.cli import detect_file_type, expand_inputs, is_legacy


def test_detect_file_type():
    assert detect_file_type("a.narrowPeak.gz") == "narrowPeak"
    assert detect_file_type("a.regionPeak") == "narrowPeak"
    assert detect_file_type("a.broadPeak") == "broadPeak"
    assert detect_file_type("a.bam") is None


def test_expand_inputs_drops_invalid(tmp_path, capsys):
    (tmp_path / "x.narrowPeak").write_text("chr1\t1\t2\t.\t0\t.\t1\t-1\t1\t0\n")
    (tmp_path / "y.txt").write_text("junk")
    got = expand_inputs([str(tmp_path), str(tmp_path / "missing.bed"), str(tmp_path / "y.txt")])
    assert got == [str(tmp_path / "x.narrowPeak")]
    err = capsys.readouterr().err
    assert "missing.bed" in err and "y.txt" in err


def test_is_legacy():
    assert is_legacy(["--samples", "a", "b"])
    assert is_legacy(["-s", "a", "b"])
    assert not is_legacy(["a", "b", "-p", "c"])


def test_no_args_prints_usage():
    res = run_idr([])
    assert res.returncode == 1 and "usage" in res.stderr


def test_new_cli_matches_legacy_output(tmp_path):
    out = tmp_path / "new"
    res = run_idr([REP1, REP2, "-p", POOLED, "-r", "signal.value", "-t", "0.05", "-m",
                   "-o", str(out), "-q"])
    assert res.returncode == 0, res.stderr
    names = sorted(os.listdir(out))
    assert names == ["IDR_METADATA.txt", "idr.idr0.05.txt", "idr.log",
                     "idr.unthresholded-peaks.txt",
                     "idr.unthresholded-peaks.txt.noalternatesummitpeaks.png",
                     "idr.unthresholded-peaks.txt.png"]
    leg = tmp_path / "legacy.txt"
    res = run_idr(["--samples", REP1, REP2, "--peak-list", POOLED, "--rank", "signal.value",
                   "--soft-idr-threshold", "0.05", "--use-best-multisummit-IDR",
                   "-o", str(leg), "-l", str(tmp_path / "l.log")])
    assert res.returncode == 0, res.stderr
    assert (out / "idr.unthresholded-peaks.txt").read_bytes() == leg.read_bytes()
    thr = (out / "idr.idr0.05.txt").read_text().splitlines()
    assert 0 < len(thr) < len(leg.read_text().splitlines())
    assert all(float(l.split("\t")[11]) >= -__import__("math").log10(0.05) - 1e-9 for l in thr)


def test_wrong_number_of_inputs(tmp_path):
    res = run_idr([REP1, "-o", str(tmp_path / "o")])
    assert res.returncode == 1 and "exactly 2" in res.stderr
