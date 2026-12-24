"""Per-sensor coverage and future-target construction.

Rules: same sensor only; target strictly later than the input; if two rows share a
sensor and timestamp with different labels, that target is ambiguous (not used);
with identical labels the lowest row_id represents them; T2 ties take the earlier reading.
"""
import numpy as np
import pandas as pd
from config import TIME, SENSOR, TARGET, T2_HORIZON_H, T2_TOLERANCE_H


def _prepare(df):
    d = df[["row_id", SENSOR, TIME, TARGET]].copy()
    d[TIME] = pd.to_datetime(d[TIME], format="mixed")
    return d.sort_values([SENSOR, TIME, "row_id"], kind="stable")


def _slots(group):
    """One entry per distinct timestamp of a sensor."""
    s = group.groupby(TIME).agg(row_id=("row_id", "min"), label=(TARGET, "first"),
                                n_labels=(TARGET, "nunique")).reset_index()
    return s


def build_targets(df, kind, horizon_h=T2_HORIZON_H, tol_h=T2_TOLERANCE_H):
    if kind not in ("T1", "T2"):
        raise ValueError("kind must be T1 or T2")
    if kind == "T2" and horizon_h - tol_h <= 0:
        raise ValueError("T2 window must lie strictly in the future")
    parts = []
    for _, g in _prepare(df).groupby(SENSOR, sort=True):
        slots = _slots(g)
        times = slots[TIME].values
        now = g[TIME].values
        if kind == "T1":
            pos = np.searchsorted(times, now, side="right")
            found = pos < len(times)
            missing = np.where(found, "ok", "no_later_reading")
        else:
            want = now + np.timedelta64(int(horizon_h * 3600), "s")
            tol = np.timedelta64(int(tol_h * 3600), "s")
            right = np.searchsorted(times, want, side="left")
            left = np.clip(right - 1, 0, len(times) - 1)
            right = np.clip(right, 0, len(times) - 1)
            take_left = np.abs(times[left] - want) <= np.abs(times[right] - want)
            pos = np.where(take_left, left, right)
            found = np.abs(times[pos] - want) <= tol
            missing = np.where(found, "ok", np.where(want - tol > times[-1],
                               "series_ended", "no_reading_in_window"))
        pos = np.clip(pos, 0, len(times) - 1)
        ambiguous = found & (slots["n_labels"].values[pos] > 1)
        ok = found & ~ambiguous
        out = g[["row_id", SENSOR, TIME, TARGET]].copy()
        out["status"] = np.where(ambiguous, "ambiguous_label", missing)
        out["target_row_id"] = pd.Series(slots["row_id"].values[pos], index=g.index).where(ok).astype("Int64")
        out["target_time"] = pd.Series(times[pos], index=g.index).where(ok)
        out["target_label"] = pd.Series(slots["label"].values[pos], index=g.index).where(ok)
        parts.append(out)
    res = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
    res["horizon_h"] = (res["target_time"] - res[TIME]).dt.total_seconds() / 3600
    return res


def sensor_coverage(df, t1, t2):
    d = _prepare(df)
    rows = []
    for sensor, g in d.groupby(SENSOR):
        gap = g[TIME].diff().dt.total_seconds().dropna() / 3600
        a, b = t1[t1[SENSOR] == sensor], t2[t2[SENSOR] == sensor]
        rows.append({"sensor_node_id": sensor, "n_records": len(g), "t_min": g[TIME].min(),
                     "t_max": g[TIME].max(), "interval_min_h": gap.min(),
                     "interval_median_h": gap.median(), "interval_p95_h": gap.quantile(0.95),
                     "interval_max_h": gap.max(), "n_gaps_over_24h": int((gap > 24).sum()),
                     "n_gaps_over_48h": int((gap > 48).sum()),
                     "duplicate_timestamps": int(g[TIME].duplicated().sum()),
                     "t1_coverage": (a["status"] == "ok").mean(),
                     "t2_coverage": (b["status"] == "ok").mean()})
    return pd.DataFrame(rows)


def global_stream(df):
    ts = pd.to_datetime(df[TIME], format="mixed").drop_duplicates().sort_values()
    step = ts.diff().dt.total_seconds().dropna() / 60
    grid = pd.date_range(ts.min(), ts.max(), freq="30min")
    return {"distinct_timestamps": len(ts), "interval_minutes_counts": step.value_counts().to_dict(),
            "expected_30min_slots": len(grid), "missing_30min_slots": len(grid.difference(ts)),
            "off_grid_timestamps": len(pd.DatetimeIndex(ts).difference(grid))}


def t2_sensitivity(df):
    rows = []
    for h in (6, 12, 24, 48):
        for tol in (0.5, 1, 2, 4):
            t = build_targets(df, "T2", h, tol)
            rows.append({"horizon_h": h, "tolerance_h": tol, "n_ok": int((t.status == "ok").sum()),
                         "coverage": (t.status == "ok").mean()})
    return pd.DataFrame(rows)
