"""Temporal analysis (workflow Phase 2, steps 1, 3 and 4; assignment 5.2)."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
import config as C
from analysis_data import load, numeric_columns, targets
from splits import boundaries
from plot_style import plt, save, grid, label, CLASS_COLORS, EDA_TABLES

KEY = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", "solar_radiation_w_m2",
       "leaf_wetness_pct", "rainfall_mm"]
SHOWN = C.CLASSES


def timestamp_checks(df):
    d = df.sort_values("timestamp")
    stream = d.timestamp.diff().dt.total_seconds().dropna() / 60
    per = d.groupby(C.SENSOR).timestamp.diff().dt.total_seconds().dropna() / 3600
    daily = d.set_index("timestamp").resample("D").size()
    rows = [("rows", len(d)), ("first_timestamp", d.timestamp.min()), ("last_timestamp", d.timestamp.max()),
            ("duplicate_timestamps_all_sensors", int(d.timestamp.duplicated().sum())),
            ("stream_interval_min_minutes", stream.min()), ("stream_interval_max_minutes", stream.max()),
            ("stream_intervals_not_30min", int((stream != 30).sum())),
            ("sensor_interval_median_hours", per.median()), ("sensor_interval_p95_hours", per.quantile(0.95)),
            ("sensor_interval_max_hours", per.max()), ("sensor_intervals_over_24h", int((per > 24).sum())),
            ("days_covered", len(daily)), ("rows_per_full_day_median", daily.median()),
            ("days_with_fewer_than_48_rows", int((daily < 48).sum()))]
    pd.DataFrame(rows, columns=["check", "value"]).to_csv(EDA_TABLES / "timestamp_checks.csv", index=False)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    axes[0].plot(daily.index, daily.values)
    axes[0].set(title="Readings per day, all sensors (48 = no gap at 30-minute steps)", xlabel="date", ylabel="rows per day", ylim=(0, 55))
    axes[1].hist(per, bins=np.arange(0, per.max() + 2, 2))
    axes[1].set(title="Time between two readings of the same sensor", xlabel="interval (hours)", ylabel="number of intervals")
    for i, (s, g) in enumerate(d.groupby(C.SENSOR)):
        first = g[g.timestamp < d.timestamp.min() + pd.Timedelta(days=14)]
        axes[2].plot(first.timestamp, np.full(len(first), i), "|", color="black", ms=5)
    axes[2].set_yticks(range(0, 30, 3), sorted(d[C.SENSOR].unique())[::3])
    axes[2].set(title="When each sensor reported, first 14 days", xlabel="date and time", ylabel="sensor")
    save(fig, "temporal", "timestamp_checks.png")
    return dict(rows)


def cycles_and_drift(df, num):
    d = df.assign(hour=df.timestamp.dt.hour, month=df.timestamp.dt.to_period("M").astype(str))
    hourly, monthly = d.groupby("hour")[num].mean(), d.groupby("month")[num].mean()
    hourly.to_csv(EDA_TABLES / "hourly_profile.csv")
    monthly.to_csv(EDA_TABLES / "monthly_profile.csv")
    strength = pd.DataFrame({
        "share_of_variance_explained_by_hour": [((d.groupby("hour")[c].transform("mean") - d[c].mean()) ** 2).sum()
                                                / ((d[c] - d[c].mean()) ** 2).sum() for c in num],
        "share_of_variance_explained_by_month": [((d.groupby("month")[c].transform("mean") - d[c].mean()) ** 2).sum()
                                                 / ((d[c] - d[c].mean()) ** 2).sum() for c in num]}, index=num)
    strength.to_csv(EDA_TABLES / "cycle_strength.csv", index_label="variable")
    fig, axes = grid(len(KEY))
    for ax, col in zip(axes, KEY):
        g = d.groupby("hour")[col]
        ax.plot(g.mean(), marker="o", ms=3, label="mean")
        ax.fill_between(g.mean().index, g.quantile(0.25), g.quantile(0.75), alpha=0.2, label="middle 50%")
        ax.set(title=f"Daily cycle: {label(col).split(' (')[0]}", xlabel="hour of day", ylabel=label(col), xticks=range(0, 24, 4))
    axes[0].legend()
    save(fig, "temporal", "seasonality_mesure.png")
    fig, axes = grid(len(KEY))
    for ax, col in zip(axes, KEY):
        ax.plot(range(len(monthly)), monthly[col], marker="o")
        ax.set_xticks(range(len(monthly)), monthly.index, rotation=60, fontsize=7)
        sd = d[col].std()
        ax.set_ylim(d[col].mean() - sd / 2, d[col].mean() + sd / 2)
        ax.set(title=f"Monthly mean: {label(col).split(' (')[0]}", xlabel="month (November is partial)", ylabel=label(col))
    fig.suptitle("Monthly means; each y-axis spans one standard deviation of the variable")
    save(fig, "temporal", "monthly_conditions.png")
    fig, axes = plt.subplots(len(KEY), 1, figsize=(11, 12), sharex=True)
    daily = d.set_index("timestamp")[KEY].resample("D").mean()
    for ax, col in zip(axes, KEY):
        ax.plot(daily.index, daily[col], lw=0.8, label="daily mean")
        ax.plot(daily.index, daily[col].rolling(14, min_periods=7).mean(), color="black", label="14-day average")
        ax.set(title=f"{label(col).split(' (')[0]} over time", ylabel=label(col))
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel("date")
    save(fig, "temporal", "variables_over_time.png")

    results = {}
    for name, key, fname in [("month", d.month, "target_drift_mesure.png"), ("hour", d.hour, "class_by_hour.png")]:
        table = pd.crosstab(key, d[C.TARGET])[SHOWN]
        share = table.div(table.sum(axis=1), axis=0) * 100
        share.to_csv(EDA_TABLES / f"class_share_by_{name}.csv")
        test = stats.chi2_contingency(table)
        v = np.sqrt(test.statistic / (table.values.sum() * (min(table.shape) - 1)))
        results[f"class_vs_{name}"] = {"chi2": float(test.statistic), "p_value": float(test.pvalue), "cramers_v": float(v)}
        fig, ax = plt.subplots(figsize=(11, 4))
        share.plot.bar(stacked=True, ax=ax, color=CLASS_COLORS, width=0.85)
        ax.set(title=f"Target class share by {name} (chi-square " + ("p < 0.001)" if test.pvalue < 0.001 else f"p = {test.pvalue:.2f})"),
               xlabel="month" if name == "month" else "hour of day", ylabel="share of rows (%)")
        ax.legend(bbox_to_anchor=(1, 1))
        save(fig, "temporal", fname)

    fig, axes = plt.subplots(2, 1, figsize=(11, 6))
    counts = d.groupby("hour").size()
    axes[0].bar(counts.index, counts.values)
    axes[0].set(title="Observations per hour of day", xlabel="hour of day", ylabel="rows", xticks=range(24))
    for col in KEY[:4]:
        z = (hourly[col] - df[col].mean()) / df[col].std()
        axes[1].plot(z, marker="o", ms=3, label=label(col).split(" (")[0])
    axes[1].set(title="Standardised variable profiles by hour", xlabel="hour of day", ylabel="standard deviations from mean", xticks=range(24))
    axes[1].legend(ncol=4)
    save(fig, "temporal", "date_per_hour.png")
    results["max_hour_share"] = strength.share_of_variance_explained_by_hour.round(3).to_dict()
    results["max_month_share_any_variable"] = float(strength.share_of_variance_explained_by_month.max())
    return results


def dependence(df, num):
    """ACF/PACF and tests on the merged 30-minute stream, raw and with the hour-of-day mean removed."""
    d = df.sort_values("timestamp").reset_index(drop=True)
    rows = []
    for col in num:
        raw = d[col]
        adjusted = raw - d.groupby([d.timestamp.dt.hour, d.timestamp.dt.minute])[col].transform("mean")
        for version, x in [("raw", raw.to_numpy()), ("hour_of_day_removed", adjusted.to_numpy())]:
            a = acf(x, nlags=48, fft=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                adf = adfuller(x, maxlag=48, autolag="AIC", result_object=False)
                kp = kpss(x, regression="c", nlags="auto", result_object=False)
            lb = acorr_ljungbox(x, lags=[48])
            rows.append({"variable": col, "series": version, "acf_lag1": a[1], "acf_lag24_12h": a[24], "acf_lag48_24h": a[48],
                         "ljung_box_stat_lag48": lb.lb_stat.iloc[0], "ljung_box_p": lb.lb_pvalue.iloc[0],
                         "adf_stat": adf[0], "adf_p": adf[1], "kpss_stat": kp[0], "kpss_p": kp[1]})
    tests = pd.DataFrame(rows)
    tests.to_csv(EDA_TABLES / "temporal_tests.csv", index=False)

    fig, axes = plt.subplots(len(KEY), 2, figsize=(12, 14))
    band = 1.96 / np.sqrt(len(d))
    for i, col in enumerate(KEY):
        for ax, (values, kind) in zip(axes[i], [(acf(d[col], nlags=96, fft=True), "ACF"), (pacf(d[col], nlags=96), "PACF")]):
            ax.bar(range(1, 97), values[1:], width=0.8)
            ax.axhspan(-band, band, color="grey", alpha=0.3, label="approx. 95% band")
            ax.set(title=f"{kind}: {label(col).split(' (')[0]}", xlabel="lag (steps of 30 minutes)", ylabel="correlation", ylim=(-1, 1))
    axes[0][0].legend()
    fig.suptitle("Merged 30-minute stream (consecutive rows come from different sensors)", y=1.0)
    save(fig, "temporal", "acf_pacf.png")

    # per sensor: correlation between readings separated by about the same elapsed time
    pairs = []
    for _, g in d.groupby(C.SENSOR):
        t = g.timestamp.to_numpy()
        for i in range(len(g)):
            j = i + 1
            while j < len(g) and (t[j] - t[i]) <= np.timedelta64(48, "h"):
                pairs.append((g.index[i], g.index[j], (t[j] - t[i]) / np.timedelta64(1, "h")))
                j += 1
    p = pd.DataFrame(pairs, columns=["i", "j", "hours"])
    edges = [0, 1, 2, 4, 6, 9, 12, 15, 18, 21, 24, 30, 36, 42, 48]
    p["bin"] = pd.cut(p.hours, edges)
    res = []
    for b, g in p.groupby("bin", observed=True):
        for col in KEY:
            res.append({"hours_from": b.left, "hours_to": b.right, "variable": col, "n_pairs": len(g),
                        "correlation": np.corrcoef(d[col].to_numpy()[g.i], d[col].to_numpy()[g.j])[0, 1]})
    res = pd.DataFrame(res)
    res.to_csv(EDA_TABLES / "sensor_time_lag_correlation.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for col, g in res.groupby("variable"):
        ax.plot((g.hours_from + g.hours_to) / 2, g.correlation, marker="o", ms=3, label=label(col).split(" (")[0])
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Same-sensor correlation by elapsed time between two readings", xlabel="elapsed time (hours, bin centre)", ylabel="correlation")
    ax.legend(ncol=3)
    save(fig, "temporal", "sensor_time_lag_correlation.png")
    return {"raw": tests[tests.series == "raw"].set_index("variable").acf_lag1.round(3).to_dict(),
            "after_hour_removal": tests[tests.series == "hour_of_day_removed"].set_index("variable").acf_lag1.round(3).to_dict()}


def lead_lag(df):
    """Lags in steps of 30 minutes on the merged stream, -6 h to +6 h.

    Positive lag: predictor taken BEFORE the response (usable).
    Negative lag: predictor taken AFTER the response (future information, flagged)."""
    d = df.sort_values("timestamp").reset_index(drop=True)
    pairs = [("solar_radiation_w_m2", "air_temperature_c"), ("solar_radiation_w_m2", "soil_temperature_c"),
             ("air_temperature_c", "soil_temperature_c"), ("air_temperature_c", "relative_humidity_pct"),
             ("relative_humidity_pct", "leaf_wetness_pct"), ("rainfall_mm", "soil_moisture_pct"),
             ("rainfall_mm", "relative_humidity_pct")]
    pairs += [(v, f"class={c}") for v, c in [("soil_moisture_pct", "Dry_Stress"), ("relative_humidity_pct", "High_Humidity"),
                                            ("air_temperature_c", "Heat_Stress")]]
    hour_key = [d.timestamp.dt.hour, d.timestamp.dt.minute]
    rows = []
    for a, b in pairs:
        y = (d[C.TARGET] == b.split("=")[1]).astype(float) if b.startswith("class=") else d[b]
        x_adj = d[a] - d.groupby(hour_key)[a].transform("mean")
        y_adj = y - y.groupby(hour_key).transform("mean")
        for lag in range(-12, 13):
            rows.append({"predictor": a, "response": b, "lag_steps": lag, "lag_hours": lag / 2,
                         "correlation": d[a].shift(lag).corr(y), "correlation_hour_removed": x_adj.shift(lag).corr(y_adj),
                         "future_directed": lag < 0})
    out = pd.DataFrame(rows)
    best = out[out.lag_steps >= 0].groupby(["predictor", "response"]).correlation.apply(lambda s: s.abs().idxmax())
    out["selected_lag"] = out.index.isin(best)
    out["interpretation"] = np.select(
        [out.future_directed, out.correlation.abs() < 0.05, out.selected_lag],
        ["uses a future value of the predictor: never a feature", "negligible correlation (|r| < 0.05)",
         "strongest past-or-present lag for this pair (descriptive)"], "past or present lag")
    out.to_csv(EDA_TABLES / "lead_lag_analysis.csv", index=False)
    fig, axes = grid(len(pairs), ncols=2, w=6, h=2.8)
    for ax, (a, b) in zip(axes, pairs):
        g = out[(out.predictor == a) & (out.response == b)]
        ax.axvspan(-6, 0, color="red", alpha=0.07, label="future-directed (not usable)")
        ax.plot(g.lag_hours, g.correlation, marker="o", ms=3, label="raw")
        ax.plot(g.lag_hours, g.correlation_hour_removed, marker="s", ms=3, label="hour-of-day removed")
        ax.axhline(0, color="black", lw=0.6)
        ax.set(title=f"{label(a).split(' (')[0]} → {b if b.startswith('class') else label(b).split(' (')[0]}",
               xlabel="lag (hours; positive = predictor comes first)", ylabel="correlation", ylim=(-1.05, 1.05))
    axes[0].legend(fontsize=7)
    save(fig, "temporal", "lead_lag_plot.png")
    sel = out[out.selected_lag]
    return {"selected": sel[["predictor", "response", "lag_hours", "correlation", "correlation_hour_removed"]].round(3).to_dict("records"),
            "max_abs_hour_removed_non_simultaneous": float(out[out.lag_steps != 0].correlation_hour_removed.abs().max())}


def sensor_trends():
    t = pd.read_csv(C.TABLES / "Exploratory_temporal.csv")
    t = t[t.node_id != "ALL"].reset_index(drop=True)
    order = np.argsort(t.trend_pval.to_numpy())
    m = len(t)
    passed = t.trend_pval.to_numpy()[order] <= 0.05 * np.arange(1, m + 1) / m        # Benjamini-Hochberg
    k = passed.nonzero()[0].max() + 1 if passed.any() else 0
    t["significant_after_fdr"] = False
    t.loc[order[:k], "significant_after_fdr"] = True
    t[["variable", "node_id", "trend_slope_per_day", "trend_pval", "significant_after_fdr"]].to_csv(EDA_TABLES / "sensor_trends.csv", index=False)
    matrix = t.pivot(index="node_id", columns="variable", values="trend_pval")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(-np.log10(matrix), aspect="auto", cmap="viridis", vmin=0, vmax=4)
    ax.set_xticks(range(matrix.shape[1]), [label(c) for c in matrix.columns], rotation=90)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set(title=f"Evidence for a linear trend, per sensor and variable ({k} of {m} remain after FDR correction)",
           xlabel="variable", ylabel="sensor")
    fig.colorbar(im, ax=ax, label="-log10(p-value)", shrink=0.7)
    save(fig, "temporal", "sensor_trends.png")
    return {"series_tested": m, "raw_p_below_0.05": int((t.trend_pval < 0.05).sum()), "significant_after_fdr": int(k)}


def target_analysis(df):
    gap_start, test_start = boundaries(df)
    rows, summary = [], {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for i, kind in enumerate(("T1", "T2")):
        t = targets(kind)
        ok = t[t.status == "ok"]
        part = pd.Series(np.where(ok.timestamp >= test_start, "test", np.where(ok.timestamp < gap_start, "development", "gap")), index=ok.index)
        part[(part == "development") & (ok.target_time >= test_start)] = "purged"
        table = pd.crosstab(part, ok.target_label).reindex(columns=SHOWN, fill_value=0)
        for p, r in table.iterrows():
            rows += [{"target": kind, "partition": p, "class": c, "count": int(r[c]), "percentage": 100 * r[c] / r.sum()} for c in SHOWN]
        month = pd.crosstab(ok.target_time.dt.to_period("M").astype(str), ok.target_label)[SHOWN]
        month.div(month.sum(axis=1), axis=0).mul(100).plot.bar(stacked=True, ax=axes[i][0], color=CLASS_COLORS, width=0.85, legend=False)
        axes[i][0].set(title=f"{kind}: future class share by month of the target", xlabel="month", ylabel="share (%)")
        cover = t.assign(hour=t.timestamp.dt.hour).groupby("hour").status.apply(lambda s: 100 * (s == "ok").mean())
        axes[i][1].bar(cover.index, cover.values)
        axes[i][1].set(title=f"{kind}: share of readings with a target, by hour of the input", xlabel="hour of day", ylabel="coverage (%)", ylim=(0, 105))
        trans = pd.crosstab(ok.current_label[ok.target_time < gap_start], ok.target_label[ok.target_time < gap_start], normalize="index")
        trans.reindex(index=SHOWN, columns=SHOWN).to_csv(EDA_TABLES / f"transition_{kind}_development.csv")
        summary[kind] = {"usable": int(len(ok)), "coverage": float(len(ok) / len(t)), "partition_counts": part.value_counts().to_dict()}
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03))
    save(fig, "temporal", "target_coverage_and_distribution.png")
    pd.DataFrame(rows).to_csv(EDA_TABLES / "target_distribution.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"wspace": 0.55})
    for ax, kind in zip(axes, ("T1", "T2")):
        m = pd.read_csv(EDA_TABLES / f"transition_{kind}_development.csv", index_col=0)
        im = ax.imshow(m * 100, cmap="Blues", vmin=0, vmax=60)
        ax.set_xticks(range(5), SHOWN, rotation=40, ha="right")
        ax.set_yticks(range(5), SHOWN)
        for a in range(5):
            for b in range(5):
                ax.text(b, a, f"{100 * m.iat[a, b]:.0f}", ha="center", va="center", color="white" if m.iat[a, b] > 0.35 else "black")
        ax.set(title=f"{kind}: future class given current class (development)", xlabel="future class", ylabel="current class")
    fig.colorbar(im, ax=axes, label="share of row (%)")
    (C.ROOT / "results/figures/temporal").mkdir(parents=True, exist_ok=True)
    fig.savefig(C.ROOT / "results/figures/temporal/target_transitions.png", bbox_inches="tight")
    plt.close(fig)
    return summary


def run():
    EDA_TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    num = numeric_columns(df)
    summary = {"timestamps": timestamp_checks(df), "cycles_and_drift": cycles_and_drift(df, num),
               "lag1_merged_stream": dependence(df, num), "lead_lag": lead_lag(df),
               "sensor_trends": sensor_trends(), "targets": target_analysis(df)}
    C.save_json(summary, EDA_TABLES / "temporal_summary.json")
    return summary


if __name__ == "__main__":
    print(run())
