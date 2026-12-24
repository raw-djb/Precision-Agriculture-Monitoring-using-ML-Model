"""Chronological design: development | gap | final test, purged by target time.
Phase 1 only previews counts; no split files are written."""
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from config import TIME, TEST_FRACTION, GAP_HOURS, CLASSES


def boundaries(df, test_fraction=TEST_FRACTION, gap_hours=GAP_HOURS):
    ts = pd.to_datetime(df[TIME], format="mixed").sort_values(kind="stable")
    test_start = ts.iloc[int(len(ts) * (1 - test_fraction))]
    return test_start - pd.Timedelta(hours=gap_hours), test_start


def purge(train, validation_start):
    """Keep training rows that have a target observed before validation begins."""
    return train[(train.status == "ok") & (train.target_time < validation_start)]


def preview(targets, gap_start, test_start, gap_hours=GAP_HOURS, n_splits=5):
    d = targets.sort_values([TIME, "row_id"]).reset_index(drop=True)
    dev = d[d[TIME] < gap_start]
    test = d[(d[TIME] >= test_start) & (d.status == "ok")]
    dev_ok = purge(dev, test_start)
    # folds are cut on distinct timestamps so that equal times never straddle a boundary
    times = np.array(sorted(dev[TIME].unique()))
    folds = []
    for k, (_, val_idx) in enumerate(TimeSeriesSplit(n_splits=n_splits).split(times), 1):
        v_start, v_end = pd.Timestamp(times[val_idx[0]]), pd.Timestamp(times[val_idx[-1]])
        before = dev[dev[TIME] < v_start - pd.Timedelta(hours=gap_hours)]
        train = purge(before, v_start)
        val = dev[(dev[TIME] >= v_start) & (dev[TIME] <= v_end) & (dev.status == "ok")
                  & (dev.target_time < test_start)]
        folds.append({"fold": k, "validation_start": v_start, "validation_end": v_end,
                      "n_train": len(train), "n_purged_after_gap": int((before.status == "ok").sum()) - len(train),
                      "n_validation": len(val),
                      "train_classes": train.target_label.value_counts().reindex(CLASSES, fill_value=0).to_dict(),
                      "validation_classes": val.target_label.value_counts().reindex(CLASSES, fill_value=0).to_dict()})
    return {"gap_start": gap_start, "test_start": test_start, "n_dev_rows": len(dev),
            "n_dev_supervised": len(dev_ok),
            "n_dev_purged": int((dev.status == "ok").sum()) - len(dev_ok),
            "n_test_supervised": len(test),
            "test_classes": test.target_label.value_counts().reindex(CLASSES, fill_value=0).to_dict(),
            "temporal_folds": folds}


def persistence(targets, test_start):
    """Development only: how often the target equals the current label."""
    d = purge(targets, test_start)
    p = d.target_label.value_counts(normalize=True)
    return {"n": len(d), "agreement": float((d.environmental_condition == d.target_label).mean()),
            "expected_if_independent": float((p ** 2).sum()), "majority_share": float(p.max())}
