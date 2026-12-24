"""Load the processed tables produced by Phase 2."""
import pandas as pd
import config as C
from splits import boundaries
from temporal_features import base_numeric


def load():
    clean = pd.read_csv(C.PROCESSED / "data_clean.csv", parse_dates=["timestamp"])
    meta = pd.read_csv(C.PROCESSED / "data_metadata.csv")
    return clean.merge(meta, on="row_id", validate="1:1")


def numeric_columns(df):
    """The 18 numeric predictors of scenario A."""
    return base_numeric(df)


def targets(kind):
    return pd.read_csv(C.PROCESSED / f"targets_{kind}.csv", parse_dates=["timestamp", "target_time"])


def development_mask(times, df):
    gap_start, _ = boundaries(df)
    return times < gap_start
