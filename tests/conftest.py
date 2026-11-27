import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
GOLDEN = os.path.join(HERE, "golden")
REP1 = os.path.join(DATA, "ENCFF694KDC.chr21.narrowPeak.gz")
REP2 = os.path.join(DATA, "ENCFF973WXW.chr21.narrowPeak.gz")
POOLED = os.path.join(DATA, "ENCFF175EOP.chr21.narrowPeak.gz")


def run_idr(args, cwd=None):
    """Run the `idr` entry point in a fresh interpreter (it uses module globals)."""
    return subprocess.run([sys.executable, "-m", "idr.cli"] + list(args), cwd=cwd,
                          capture_output=True, text=True)


@pytest.fixture
def smoke_files():
    return REP1, REP2, POOLED
