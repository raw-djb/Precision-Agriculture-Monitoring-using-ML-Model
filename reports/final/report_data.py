"""Single source of the numbers used by the report and the slides. Reads saved results only.
    python reports/final/report_data.py"""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, t as student

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

T = ROOT / "results" / "tables"
OUT = T / "report"


def js(p):
    return json.loads((ROOT / p).read_text())


def slide_figure(pred, sel):
    """Row-normalised confusion matrices with large labels, for the slides."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    short = ["Optimal", "Dry", "Adverse", "High hum.", "Heat"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True)
    for ax, t, name in zip(axes, ("T1", "T2"), ("decision tree", "naive Bayes")):
        d = pred[(pred.target == t) & (pred.scenario == sel[t]["scenario"]) & (pred.model_name == sel[t]["model"])]
        m = confusion_matrix(d.y_true, d.y_pred, labels=C.CLASSES, normalize="true")
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=11, color="white" if m[i, j] > 0.55 else "black")
        ax.set_xticks(range(5), short, rotation=40, ha="right", fontsize=11)
        ax.set_yticks(range(5), short, fontsize=11)
        ax.set_title(f"{t}: {name}", fontsize=13)
        ax.set_xlabel("predicted class", fontsize=11)
    axes[0].set_ylabel("true class", fontsize=11)
    fig.suptitle("Share of each true class, chronological test", fontsize=13)
    fig.tight_layout()
    (ROOT / "presentation/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "presentation/figures/confusion_selected.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(T / "ml/fold_metrics.csv")
    cv = folds[(folds.scheme == "stratified_10fold") & (folds.config == "C1")]
    rep = cv.groupby(["target", "scenario", "model", "rep"])[["f1_macro", "balanced_accuracy", "auc_roc", "pr_auc"]].mean()
    g = rep.groupby(level=[0, 1, 2])
    level1 = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    half = student.ppf(0.975, 2) * level1.f1_macro_std / np.sqrt(3)
    level1["f1_macro_ci_lower"], level1["f1_macro_ci_upper"] = level1.f1_macro_mean - half, level1.f1_macro_mean + half
    level1.reset_index().to_csv(OUT / "repetition_level_stats.csv", index=False)

    models = js("config/experiments.json")["models"]
    friedman = {}
    for target in ("T1", "T2"):
        x = [rep.loc[(target, "A", m)].f1_macro.to_numpy() for m in models]
        r = friedmanchisquare(*x)
        friedman[target] = {"chi2": float(r.statistic), "p": float(r.pvalue), "models": len(models), "repetitions": 3}

    imp = pd.read_csv(ROOT / "results/feature_importance.csv")
    imp = imp[imp.method == "permutation"]
    rows, piv = [], {}
    for mid, d in imp.groupby("model_id"):
        p = d.pivot(index="feature", columns="cv_fold", values="importance")
        piv[mid] = p.mean(axis=1)
        pairs = list(itertools.combinations(p.columns, 2))
        rows.append({"model_id": mid, "features": len(p),
                     "spearman_between_folds": np.mean([spearmanr(p[a], p[b])[0] for a, b in pairs]),
                     "top10_overlap_between_folds": np.mean([len(set(p[a].nlargest(10).index) & set(p[b].nlargest(10).index)) / 10 for a, b in pairs])})
    stability = pd.DataFrame(rows)
    stability.to_csv(OUT / "importance_stability.csv", index=False)
    between = []
    for target in ("T1", "T2"):
        ids = [m for m in piv if m.startswith(target)]
        for a, b in itertools.combinations(ids, 2):
            common = piv[a].index.intersection(piv[b].index)
            between.append({"target": target, "model_a": a, "model_b": b, "common_features": len(common),
                            "spearman": spearmanr(piv[a][common], piv[b][common])[0]})
    pd.DataFrame(between).to_csv(OUT / "importance_between_models.csv", index=False)

    pred = pd.read_csv(T / "ml/test_predictions.csv.gz")
    sel = js("results/tables/ml/selection.json")["selected"]
    s2 = pred[(pred.target == "T2") & (pred.scenario == sel["T2"]["scenario"]) & (pred.model_name == sel["T2"]["model"])].copy()
    s2["confidence"] = s2[[f"proba_{c}" for c in C.CLASSES]].max(axis=1)
    s2["correct"] = s2.y_true == s2.y_pred
    bands = pd.cut(s2.confidence, [0, 0.4, 0.6, 0.8, 1.0], labels=["up to 0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"])
    conf = s2.groupby(bands, observed=False).correct.agg(["size", "mean"]).reset_index()
    conf.columns = ["confidence", "rows", "share_correct"]
    conf.to_csv(OUT / "t2_confidence_bands.csv", index=False)
    stamps = pd.read_csv(C.PROCESSED / "data_clean.csv", usecols=["row_id", "timestamp"])
    s2 = s2.merge(stamps, on="row_id")
    pick = lambda d, asc: d.sort_values(["confidence", "row_id"], ascending=[asc, True]).head(2)
    ex = pd.concat([pick(s2[s2.correct], False).assign(kind="correct, high confidence"),
                    pick(s2[~s2.correct], False).assign(kind="wrong, high confidence"),
                    pick(s2, True).assign(kind="lowest confidence")])
    ex = ex[["kind", "row_id", "timestamp", "y_true", "y_pred", "confidence"]]
    ex.to_csv(OUT / "t2_error_examples.csv", index=False)

    slide_figure(pred, sel)

    test = pd.read_csv(T / "ml/test_metrics.csv")
    boot = pd.read_csv(T / "ml/test_bootstrap_ci.csv")
    learned = boot[boot.scenario != "none"]
    comp = pd.read_csv(ROOT / "results/comparisons.csv")
    comp["kind"] = comp.comparison_id.str.extract(r"\.(vs_[a-z_]+|scenario)")[0]
    comp["target"] = comp.comparison_id.str[:2]
    relevant = comp.significant & comp.practically_relevant
    counts = comp.assign(better=relevant & (comp.delta > 0), worse=relevant & (comp.delta < 0)).groupby(["target", "kind"]).agg(
        n=("delta", "size"), better=("better", "sum"), worse=("worse", "sum")).reset_index()
    counts.to_csv(OUT / "comparison_counts.csv", index=False)

    def records(df):
        return json.loads(df.to_json(orient="records"))

    data = {
        "checks": js("results/tables/eda/general_summary.json"),
        "split": js("splits/split_summary.json"),
        "selection": sel,
        "label_rule": js("results/tables/phase1/label_rule_check_dev.json"),
        "test": records(test), "boot": records(boot),
        "model_comparison": records(pd.read_csv(T / "ml/model_comparison.csv")),
        "preprocessing": records(pd.read_csv(T / "ml/preprocessing_experiments.csv")),
        "compare_cv": records(pd.read_csv(T / "ml/compare_cv_results.csv")),
        "effects": records(pd.read_csv(T / "ml/proxy_and_label_input_effects_summary.csv")),
        "level1": records(level1.reset_index()), "friedman": friedman,
        "stability": records(stability), "between": records(pd.DataFrame(between)),
        "confidence": records(conf), "examples": records(ex), "comparison_counts": records(counts),
        "above_random": {t: int((learned[learned.target == t].delta_vs_stratified_random_lower > 0).sum()) for t in ("T1", "T2")},
        "above_hour": {t: int((learned[learned.target == t].delta_vs_hour_of_day_lower > 0).sum()) for t in ("T1", "T2")},
        "n_learned_per_target": int((learned.target == "T1").sum()),
        "mlp_warnings": int(((folds.model == "mlp") & folds.notes.notna()).sum()),
        "mlp_folds": int((folds.model == "mlp").sum()),
        "n_units": int(folds.groupby(["target", "scenario", "config", "scheme", "model"]).ngroups),
    }
    (OUT / "report_data.json").write_text(json.dumps(data, indent=1))
    print(friedman)
    print(stability.round(2).to_string(index=False))
    print(conf.to_string(index=False))
    print(ex.to_string(index=False))
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
