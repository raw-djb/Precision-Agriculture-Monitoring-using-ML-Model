"""Data-quality and coverage figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from config import TIME, SENSOR, TARGET


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_all(df, columns, classes, coverage, t1, t2_grid, outdir):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(classes["class"], classes["count"])
    ax.set(title="Class distribution", xlabel="environmental condition", ylabel="rows")
    _save(fig, outdir / "class_distribution.png")

    fig, ax = plt.subplots(figsize=(8, 8))
    cols = ["n_missing", "n_unparsable_numeric", "n_outside_assumed_range", "n_case_or_space_variants"]
    columns.set_index("column")[cols].plot.barh(ax=ax)
    ax.set(title="Quality issues per column (0 = none found)", xlabel="count")
    ax.set_xlim(0, max(1, columns[cols].to_numpy().max() * 1.1))
    _save(fig, outdir / "data_quality_by_column.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(coverage.sensor_node_id.astype(str), coverage.n_records)
    ax.set(title="Readings per sensor", xlabel="sensor", ylabel="rows")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    _save(fig, outdir / "readings_per_sensor.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(t1.horizon_h.dropna(), bins=60)
    ax.axvline(24, color="black", ls="--")
    ax.set(title="Time to next reading of the same sensor (T1 horizon)", xlabel="hours", ylabel="rows")
    _save(fig, outdir / "t1_horizon_hours.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    for h, g in t2_grid.groupby("horizon_h"):
        ax.plot(g.tolerance_h, 100 * g.coverage, marker="o", label=f"{h} h")
    ax.set(title="Fixed-horizon coverage", xlabel="tolerance (± h)", ylabel="% of rows", ylim=(0, 100))
    ax.legend(title="horizon")
    _save(fig, outdir / "t2_coverage.png")

    month = pd.to_datetime(df[TIME], format="mixed").dt.to_period("M").astype(str)
    share = pd.crosstab(month, df[TARGET], normalize="index") * 100
    fig, ax = plt.subplots(figsize=(10, 4))
    share.plot.bar(stacked=True, ax=ax)
    ax.set(title="Class share by month", ylabel="share of rows (%)", xlabel="month")
    ax.legend(bbox_to_anchor=(1, 1))
    _save(fig, outdir / "class_share_by_month.png")
