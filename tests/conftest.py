"""Shared test helpers. Tests never create data: they read the real dataset and the files produced by the
pipeline, and are SKIPPED (not failed) when those files are not there yet."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402


def need(*paths):
    """Skip the test when a required file does not exist yet."""
    for p in paths:
        if not Path(p).exists():
            pytest.skip(f"missing {Path(p).relative_to(ROOT)}: run the earlier pipeline step first")


@pytest.fixture(scope="session")
def raw_df():
    need(C.RAW_CSV)
    import preprocess
    _, df = preprocess.load_typed()
    return df
