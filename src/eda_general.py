"""General EDA: distributions, outliers, classes, relationships, separability, sensors."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler
import config as C
from analysis_data import load, numeric_columns, targets, development_mask
from plot_style import plt, save, grid, label, CLASS_COLORS, EDA_TABLES

SHOWN = C.CLASSES


def distributions(df, num):
    fig, axes = grid(len(num))
    for ax, col in zip(axes, num):
        ax.hist(df[col], bins=40, color="#4C72B0")
        ax.set(title=f"Distribution of {label(col).split(' (')[0]}", xlabel=label(col), ylabel="rows")
    save(fig, "eda", "histograms.png")
    fig, axes = grid(len(num))
    for ax, col in zip(axes, num):
        ax.boxplot(df[col], vert=False, flierprops={"markersize": 2})
        ax.set(title=f"Spread of {label(col).split(' (')[0]}", xlabel=label(col), ylabel="all rows", yticks=[])
    save(fig, "eda", "boxplots.png")
    fig, axes = grid(len(num))
    for ax, col in zip(axes, num):
        bp = ax.boxplot([df.loc[df[C.TARGET] == c, col] for c in SHOWN], patch_artist=True, flierprops={"markersize": 1})
        for patch, c in zip(bp["boxes"], SHOWN):
            patch.set_facecolor(CLASS_COLORS[c])
        ax.set_xticks(range(1, 6), SHOWN, rotation=35, ha="right", fontsize=7)
        ax.set(title=f"{label(col).split(' (')[0]} by current class", xlabel="class", ylabel=label(col))
    save(fig, "eda", "boxplots_by_class.png")


def categorical_and_classes(df):
    cats = ["crop_type", "growth_stage", "field_zone", "irrigation_status", "sensor_status"]
    fig, axes = grid(len(cats))
    for ax, col in zip(axes, cats):
        counts = df[col].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
        ax.set(title=f"Rows per {col.replace('_', ' ')}", xlabel=col.replace("_", " "), ylabel="rows")
        ax.tick_params(axis="x", rotation=30)
    save(fig, "eda", "categorical_barplots.png")
    counts = df[C.TARGET].value_counts().reindex(SHOWN)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    bars = ax.bar(SHOWN, counts, color=[CLASS_COLORS[c] for c in SHOWN])
    ax.bar_label(bars, [f"{v:,}\n{v / len(df):.1%}" for v in counts], fontsize=8)
    ax.set(title="Target class distribution", xlabel="environmental condition", ylabel="rows", ylim=(0, counts.max() * 1.18))
    save(fig, "eda", "class_distribution.png")
    return {"imbalance_ratio_max_over_min": float(counts.max() / counts.min())}


def correlations(df, num):
    out = []
    for method in ("pearson", "spearman"):
        corr = df[num].corr(method=method)
        corr.to_csv(EDA_TABLES / f"correlation_{method}.csv")
        fig, ax = plt.subplots(figsize=(10, 8.5))
        im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
        names = [label(c) for c in num]
        ax.set_xticks(range(len(num)), names, rotation=90)
        ax.set_yticks(range(len(num)), names)
        for i in range(len(num)):
            for j in range(len(num)):
                if abs(corr.iat[i, j]) >= 0.3:
                    ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if abs(corr.iat[i, j]) > 0.7 else "black")
        ax.set(title=f"{method.title()} correlation between numeric predictors", xlabel="variable", ylabel="variable")
        fig.colorbar(im, ax=ax, label="correlation coefficient", shrink=0.8)
        save(fig, "eda", f"correlation_{method}.png")
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                if abs(corr.loc[a, b]) > 0.9:
                    out.append({"method": method, "variable_a": a, "variable_b": b, "correlation": corr.loc[a, b]})
    pd.DataFrame(out).to_csv(EDA_TABLES / "high_correlation_pairs.csv", index=False)
    pairs = [("air_temperature_c", "soil_temperature_c"), ("solar_radiation_w_m2", "light_intensity_lux"),
             ("solar_radiation_w_m2", "evapotranspiration_mm"), ("air_temperature_c", "relative_humidity_pct"),
             ("relative_humidity_pct", "leaf_wetness_pct"), ("soil_moisture_pct", "rainfall_mm")]
    fig, axes = grid(len(pairs))
    for ax, (a, b) in zip(axes, pairs):
        for c in SHOWN:
            g = df[df[C.TARGET] == c]
            ax.scatter(g[a], g[b], s=2, alpha=0.3, color=CLASS_COLORS[c], label=c)
        ax.set(title=f"r = {df[a].corr(df[b]):.2f}", xlabel=label(a), ylabel=label(b))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, markerscale=4, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Selected relationships between variables, coloured by class")
    save(fig, "eda", "scatter_relationships.png")
    return out


def fisher_ratio(x, y):
    """Between-class variance divided by within-class variance (higher = better separated)."""
    overall = x.mean()
    groups = [x[y == c] for c in np.unique(y)]
    between = sum(len(g) * (g.mean() - overall) ** 2 for g in groups)
    within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    return float(between / within)


def overlap_coefficient(x, inside, bins=40):
    """Shared area of the histograms of one class and of all other rows (1 = identical)."""
    edges = np.histogram_bin_edges(x, bins)
    p = np.histogram(x[inside], edges)[0] / inside.sum()
    q = np.histogram(x[~inside], edges)[0] / (~inside).sum()
    return float(np.minimum(p, q).sum())


def separability(df, num):
    y = df[C.TARGET].to_numpy()
    rows = [{"variable": c, "fisher_current_class": fisher_ratio(df[c].to_numpy(), y)} for c in num]
    fisher = pd.DataFrame(rows).set_index("variable")
    # future targets: development rows only, so the final test block is not inspected
    for kind in ("T1", "T2"):
        t = targets(kind)
        t = t[(t.status == "ok") & development_mask(t.target_time, df)]
        x = df.set_index("row_id").loc[t.row_id]
        fisher[f"fisher_{kind}_dev"] = [fisher_ratio(x[c].to_numpy(), t.target_label.to_numpy()) for c in num]
    fisher = fisher.sort_values("fisher_current_class", ascending=False)
    fisher.to_csv(EDA_TABLES / "fisher_ratios.csv")
    pd.DataFrame([{"class": c, "variable": v, "overlap_with_other_classes": overlap_coefficient(df[v].to_numpy(), y == c)}
                  for c in SHOWN for v in num]).to_csv(EDA_TABLES / "class_overlap.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    fisher.plot.bar(ax=ax)
    ax.set(title="Fisher discriminant ratio per variable: current class and future targets",
           xlabel="variable", ylabel="between / within class variance (no unit)")
    ax.set_xticklabels([label(c) for c in fisher.index], rotation=60, ha="right")
    ax.legend(["current class (all rows)", "T1 next reading (development)", "T2 24 h (development)"])
    save(fig, "eda", "fisher_ratios.png")

    X = StandardScaler().fit_transform(df[num])          # for pictures only
    pca = PCA(random_state=C.SEED).fit(X)
    Z = pca.transform(X)[:, :2]
    ratio = pca.explained_variance_ratio_
    pd.DataFrame({"component": range(1, len(ratio) + 1), "explained_variance_ratio": ratio,
                  "cumulative": ratio.cumsum()}).to_csv(EDA_TABLES / "pca_explained_variance.csv", index=False)
    idx = np.random.default_rng(C.SEED).choice(len(df), 4000, replace=False)
    emb = TSNE(n_components=2, random_state=C.SEED, init="pca", perplexity=30).fit_transform(X[idx])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].plot(range(1, len(ratio) + 1), 100 * ratio.cumsum(), marker="o")
    axes[0].set(title="PCA cumulative explained variance", xlabel="number of components", ylabel="variance explained (%)")
    for ax, pts, classes, title, xl in [(axes[1], Z, y, "PCA projection (all rows)", ("component 1", "component 2")),
                                        (axes[2], emb, y[idx], "t-SNE projection (4,000 rows)", ("t-SNE axis 1", "t-SNE axis 2"))]:
        for c in SHOWN:
            m = classes == c
            ax.scatter(pts[m, 0], pts[m, 1], s=2, alpha=0.4, color=CLASS_COLORS[c], label=c)
        ax.set(title=title, xlabel=xl[0], ylabel=xl[1])
    axes[2].legend(markerscale=4, loc="center left", bbox_to_anchor=(1, 0.5))
    save(fig, "eda", "projections_pca_tsne.png")

    sil = silhouette_samples(X, y)
    s = pd.DataFrame({"class": y, "s": sil}).groupby("class").s.agg(["mean", "median", "size"]).reindex(SHOWN)
    s.to_csv(EDA_TABLES / "silhouette_per_class.csv")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(SHOWN, s["mean"], color=[CLASS_COLORS[c] for c in SHOWN])
    ax.axhline(0, color="black", lw=0.8)
    ax.set(title="Mean silhouette of each class (18 standardised variables)", xlabel="current class",
           ylabel="silhouette (-1 to 1, no unit)")
    save(fig, "eda", "silhouette_per_class.png")
    return {"pca_components_for_90pct": int(np.argmax(ratio.cumsum() >= 0.9) + 1),
            "pca_first_two_pct": float(100 * ratio[:2].sum()),
            "silhouette_mean_by_class": s["mean"].to_dict(), "silhouette_overall": float(sil.mean()),
            "max_fisher": {c: [fisher[c].idxmax(), float(fisher[c].max())] for c in fisher.columns}}


def sensor_differences(df, num):
    rows = []
    for col in num:
        groups = [g[col].to_numpy() for _, g in df.groupby(C.SENSOR)]
        H, p = stats.kruskal(*groups)
        rows.append({"variable": col, "kruskal_H": H, "p_value": p,
                     "epsilon_squared": max(0.0, (H - len(groups) + 1) / (len(df) - len(groups)))})
    res = pd.DataFrame(rows)
    res["p_bonferroni"] = np.minimum(res.p_value * len(res), 1)
    res.to_csv(EDA_TABLES / "sensor_differences_tests.csv", index=False)
    means = df.groupby(C.SENSOR)[num].mean()
    means.to_csv(EDA_TABLES / "sensor_means.csv")
    z = (means - df[num].mean()) / df[num].std()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax.set_xticks(range(len(num)), [label(c) for c in num], rotation=90)
    ax.set_yticks(range(len(z)), z.index)
    ax.set(title="Sensor mean minus overall mean, in overall standard deviations", xlabel="variable", ylabel="sensor")
    fig.colorbar(im, ax=ax, label="difference (standard deviations)", shrink=0.7)
    save(fig, "eda", "sensor_means_heatmap.png")
    table = pd.crosstab(df[C.SENSOR], df[C.TARGET])[SHOWN]
    chi = stats.chi2_contingency(table)
    share = table.div(table.sum(axis=1), axis=0) * 100
    share.to_csv(EDA_TABLES / "class_share_by_sensor.csv")
    fig, ax = plt.subplots(figsize=(11, 4))
    share.plot.bar(stacked=True, ax=ax, color=CLASS_COLORS, width=0.85)
    ax.set(title="Class share per sensor", xlabel="sensor", ylabel="share of the sensor's rows (%)")
    ax.legend(bbox_to_anchor=(1, 1))
    save(fig, "eda", "class_share_by_sensor.png")
    return {"sensor_class_chi2_p": float(chi.pvalue), "variables_differing_after_bonferroni": res.variable[res.p_bonferroni < 0.05].tolist(),
            "max_epsilon_squared": float(res.epsilon_squared.max())}


def run():
    EDA_TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    num = numeric_columns(df)
    described = df[num].describe().T
    described["skewness"], described["kurtosis"] = df[num].skew(), df[num].kurt()
    described.to_csv(EDA_TABLES / "numeric_summary.csv", index_label="variable")
    summary = {"rows": len(df), "missing_cells": int(df.isna().sum().sum()), "numeric_predictors": len(num)}
    distributions(df, num)
    summary.update(categorical_and_classes(df))
    summary["pairs_abs_corr_over_0.9"] = correlations(df, num)
    summary.update(separability(df, num))
    summary.update(sensor_differences(df, num))
    e = pd.read_csv(C.TABLES / "Exploratory_Data.csv")
    out = e[e.type == "numeric"].set_index("variable")[["pct_out_iqr", "pct_out_z", "pct_out_if", "pct_out_lof"]]
    out = out.loc[num]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    out.plot.bar(ax=ax)
    ax.set(title="Share of rows flagged as outliers by four methods (flagged, not removed)",
           xlabel="variable", ylabel="rows flagged (%)")
    ax.set_xticklabels([label(c) for c in num], rotation=60, ha="right")
    ax.legend(["IQR 1.5", "|z| > 3", "Isolation Forest (share fixed at 1%)", "Local Outlier Factor"])
    save(fig, "eda", "outlier_shares.png")
    C.save_json(summary, EDA_TABLES / "general_summary.json")
    return summary


if __name__ == "__main__":
    print(run())
