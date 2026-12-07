import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    from synthetic import write_synthetic
    d = tmp_path_factory.mktemp("raw")
    write_synthetic(d)
    return d
