import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config as C 


def need(*paths):
 
    for p in paths:
        if not Path(p).exists():
            pytest.skip(f"missing {Path(p).relative_to(ROOT)}: run the earlier pipeline step first")


@pytest.fixture(scope="session")
def raw_df():
    need(C.RAW_CSV)
    import preprocess
    _, df = preprocess.load_typed()
    return df
