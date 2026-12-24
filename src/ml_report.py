"""Turn the saved fold results (results/ml_cache) and test results into tables, schema files and figures.
    python src/ml_report.py            (after ml_run.py and ml_test.py)"""
import gzip
import hashlib
import json
import platform
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
import config as C
import ml_models as M
from ml_run import CACHE, experiment_list, path_of, folds_for
from plot_style import plt, save

OUT = C.ROOT / "results" / "tables" / "ml"
PRED = C.ROOT / "results" / "predictions"
BINOME = "BXX"          # pair number unknown; replace before submission
EXP = json.loads((C.ROOT / "config" / "experiments.json").read_text())
SCENARIOS, MODELS, BASELINES = EXP["scenarios"], EXP["models"], EXP["baselines"]
KEYS = ["target", "scenario", "config", "scheme", "model"]
MAIN = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
        "specificity", "auc_roc", "pr_auc"]
CV_NAME = {"temporal": "temporal", "stratified_5fold": "stratified_5fold", "stratified_10fold": "stratified_10fold",
           "group_sensor": "group", "group_zone": "group"}


def model_id(job):
    return f"{job[0]}__{job[1]}__{job[2]}__{job[4]}"


def load():
    cache = {job: joblib.load(path_of(job)) for job in experiment_list()}
    rows = []
    for job, r in cache.items():
        for f in r["folds"]:
            rows.append({**dict(zip(KEYS, job)), "rep": f["rep"], "fold": f["fold"], "n_train": f["n_train"],
                         "n_validation": len(f["y"]), "n_features": r["n_features"], "fit_time_sec": f["fit_s"],
                         "inference_time_sec": f["inf_s"], "notes": ";".join(f["notes"]), **f["metrics"]})
    return cache, pd.DataFrame(rows)


def summarise(folds):
    g = folds.groupby(KEYS, sort=False)
    s = g[[c for c in folds.columns if c in MAIN or c.startswith(("precision_", "recall_", "f1_"))]].mean()
    std = g[MAIN].std(ddof=1).add_suffix("_std")
    extra = g.agg(folds=("fold", "size"), n_features=("n_features", "first"), fit_time_sec=("fit_time_sec", "mean"),
                  convergence_warnings=("notes", lambda x: int((x != "").sum())))
    return pd.concat([s, std, extra], axis=1).reset_index()


def predictions(cache):
    PRED.mkdir(parents=True, exist_ok=True)
    names = np.array(C.CLASSES)
    for scheme in EXP["schemes"]:
        with gzip.open(PRED / f"fold_predictions_{scheme}.csv.gz", "wt", compresslevel=6) as fh:
            header = True
            for job, r in cache.items():
                if job[3] != scheme:
                    continue
                for f in r["folds"]:
                    d = pd.DataFrame(f["proba"].round(4), columns=[f"proba_{c}" for c in C.CLASSES])
                    d.insert(0, "y_pred", names[f["pred"]])
                    d.insert(0, "y_true", names[f["y"]])
                    d.insert(0, "row_id", f["row_id"])
                    for i, (k, v) in enumerate(zip(KEYS + ["repeat", "fold"], list(job) + [f["rep"], f["fold"]])):
                        d.insert(i, k, v)
                    d.to_csv(fh, index=False, header=header)
                    header = False


def comparison_tables(s, test):
    base = s[s.config == "C1"]
    wide = base.pivot_table(index=["target", "scenario", "model"], columns="scheme", values="f1_macro", sort=False)
    wide.columns = [f"f1_macro_{c}" for c in wide.columns]
    t = test.set_index(["target", "scenario", "model"])
    full = wide.join(t[MAIN].add_prefix("test_"), how="left").reset_index()
    full.to_csv(OUT / "model_comparison.csv", index=False)
    learned = full[full.scenario != "none"]
    for col, name in [("f1_macro_temporal", "validation"), ("test_f1_macro", "test"), ("f1_macro_stratified_10fold", "stratified_10fold")]:
        learned.pivot_table(index=["target", "model"], columns="scenario", values=col, sort=False)[SCENARIOS].to_csv(OUT / f"scenario_comparison_{name}.csv")
    cols = ["f1_macro_temporal", "test_f1_macro", "f1_macro_stratified_10fold"]
    tt = full.pivot_table(index=["scenario", "model"], columns="target", values=cols, sort=False)
    tt.columns = [f"{a}_{b}" for a, b in tt.columns]
    tt.to_csv(OUT / "t1_vs_t2.csv")
    effects = []
    pairs = [("proxies (label inputs kept)", "A", "A_noP"), ("proxies (label inputs removed)", "B", "B_noP"),
             ("label inputs (proxies kept)", "A", "B"), ("label inputs (proxies removed)", "A_noP", "B_noP")]
    for col in cols:
        p = learned.pivot_table(index=["target", "model"], columns="scenario", values=col, sort=False)
        for label, a, b in pairs:
            d = (p[a] - p[b]).rename("delta_f1_macro").reset_index()
            effects.append(d.assign(effect_of=label, with_set=a, without_set=b, evaluation=col))
    effects = pd.concat(effects)
    effects.to_csv(OUT / "proxy_and_label_input_effects.csv", index=False)
    effects.groupby(["target", "evaluation", "effect_of"], sort=False).delta_f1_macro.agg(["mean", "min", "max"]).to_csv(OUT / "proxy_and_label_input_effects_summary.csv")
    chrono = full.assign(cv10_minus_validation=full.f1_macro_stratified_10fold - full.f1_macro_temporal,
                         cv10_minus_test=full.f1_macro_stratified_10fold - full.test_f1_macro)
    chrono[["target", "scenario", "model", "f1_macro_temporal", "test_f1_macro", "f1_macro_stratified_5fold",
            "f1_macro_stratified_10fold", "f1_macro_group_sensor", "f1_macro_group_zone",
            "cv10_minus_validation", "cv10_minus_test"]].to_csv(OUT / "chronological_vs_random_cv.csv", index=False)
    pre = s[s.scheme.isin(["temporal", "stratified_5fold"])]
    ref = pre[pre.config == "C1"].set_index(["target", "scenario", "scheme", "model"]).f1_macro
    lags = pre[pre.config == "C5_temporal"].set_index(["target", "scenario", "scheme", "model"]).f1_macro
    rows = []
    for r in pre[pre.config != "C1"].itertuples():
        key = (r.target, r.scenario, r.scheme, r.model)
        against = "C5_temporal" if r.config == "C2_knn_impute" else "C1"
        other = (lags if against == "C5_temporal" else ref)[key]
        rows.append({"target": r.target, "scenario": r.scenario, "scheme": r.scheme, "model": r.model, "config": r.config,
                     "reference": against, "f1_macro": r.f1_macro, "f1_macro_reference": other, "delta": r.f1_macro - other})
    pd.DataFrame(rows).to_csv(OUT / "preprocessing_experiments.csv", index=False)
    per = []
    for r in test.to_dict("records"):
        per += [{"target": r["target"], "scenario": r["scenario"], "model": r["model"], "class": c,
                 "precision": r[f"precision_{c}"], "recall": r[f"recall_{c}"], "f1": r[f"f1_{c}"]} for c in C.CLASSES]
    pd.DataFrame(per).to_csv(OUT / "per_class_test.csv", index=False)
    per = []
    for r in base[base.scheme == "temporal"].to_dict("records"):
        per += [{"target": r["target"], "scenario": r["scenario"], "model": r["model"], "class": c,
                 "precision": r[f"precision_{c}"], "recall": r[f"recall_{c}"], "f1": r[f"f1_{c}"]} for c in C.CLASSES]
    pd.DataFrame(per).to_csv(OUT / "per_class_validation.csv", index=False)
    return full


def holm(p):
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1)
    return out


def comparisons(folds):
    """Paired sign-flip permutation test on the 30 stratified 10x3 fold scores. Exploratory only."""
    rng = np.random.default_rng(C.SEED)
    d = folds[(folds.scheme == "stratified_10fold") & (folds.config == "C1")].sort_values(["rep", "fold"])
    scores = {k: g.f1_macro.to_numpy() for k, g in d.groupby(["target", "scenario", "model"])}
    plan = []
    for t in EXP["targets"]:
        for sc in SCENARIOS:
            for m in MODELS:
                if m != "logreg":
                    plan.append((f"{t}.{sc}.vs_logreg", (t, sc, m), (t, sc, "logreg")))
                for base in ("majority", "stratified_random", "persistence"):
                    plan.append((f"{t}.{sc}.vs_{base}", (t, sc, m), (t, "none", base)))
        for m in MODELS:
            for a, b in [("A", "A_noP"), ("B", "B_noP"), ("A", "B"), ("A_noP", "B_noP")]:
                plan.append((f"{t}.scenario.{a}_vs_{b}", (t, a, m), (t, b, m)))
    rows = []
    signs = rng.choice([-1, 1], size=(10000, 30))
    for cid, a, b in plan:
        diff = scores[a] - scores[b]
        obs = diff.mean()
        p = (np.sum(np.abs(signs @ diff / 30) >= abs(obs) - 1e-12) + 1) / 10001
        boot = diff[rng.integers(0, 30, (10000, 30))].mean(axis=1)
        rows.append({"comparison_id": f"{cid}.{a[2]}", "binome_id": BINOME, "model_a": f"{a[0]}__{a[1]}__C1__{a[2]}",
                     "model_b": f"{b[0]}__{b[1]}__C1__{b[2]}", "metric": "f1_macro", "mean_a": scores[a].mean(),
                     "mean_b": scores[b].mean(), "delta": obs, "delta_ci_lower": np.quantile(boot, .025),
                     "delta_ci_upper": np.quantile(boot, .975),
                     "effect_size": obs / diff.std(ddof=1) if diff.std(ddof=1) > 0 else 0.0, "p_value": p,
                     "family": cid.rsplit(".", 1)[0] if "scenario" not in cid else f"{a[0]}.scenario"})
    r = pd.DataFrame(rows)
    r["p_value_corrected"] = r.groupby("family").p_value.transform(lambda x: holm(x.to_numpy()))
    r["test_used"] = "permutation"
    r["significant"] = r.p_value_corrected < 0.05
    r["practically_relevant"] = r.delta.abs() >= 0.02
    r["notes"] = "exploratory; stratified 10x3 (random CV, not future prediction); folds are not independent; Holm within " + r.family
    r.drop(columns="family").to_csv(C.ROOT / "results" / "comparisons.csv", index=False)


def schema_files(cache, folds, summary, test, boot):
    rows = []
    metrics = ["f1_macro", "balanced_accuracy", "auc_roc", "pr_auc", "accuracy", "precision_macro", "recall_macro",
               "specificity", "f1_weighted"]

    def add(job, split, scheme, rep, fold, level, metric, value, **kw):
        note = f"config={job[2]}; scenario={job[1]}; target={job[0]}"
        if scheme.startswith("group"):
            note += f"; grouping={scheme[6:]}"
        rows.append({"binome_id": BINOME, "model_id": model_id(job), "model_family": M.FAMILY[job[4]], "dataset_split": split,
                     "cv_scheme": CV_NAME[scheme], "cv_repetition": rep, "cv_fold": fold, "niveau": level, "metric": metric,
                     "value": value, "std": kw.get("std"), "ci_lower": kw.get("lo"), "ci_upper": kw.get("hi"),
                     "n_samples": kw.get("n"), "train_size": 1.0, "random_state": C.SEED, "fit_time_sec": kw.get("fit"),
                     "inference_time_sec": kw.get("inf"), "model_size_mb": kw.get("size"), "n_features": kw.get("nf"), "notes": note})

    for job, g in folds.groupby(KEYS, sort=False):
        for r in g.itertuples():
            for m in metrics:
                add(job, "validation", job[3], r.rep, r.fold, "fold", m, getattr(r, m), n=r.n_validation,
                    fit=r.fit_time_sec, inf=r.inference_time_sec, nf=r.n_features)
        if job[3] == "stratified_10fold":
            for rep, h in g.groupby("rep"):
                for m in metrics:
                    add(job, "validation", job[3], rep, -1, "repetition", m, h[m].mean(), std=h[m].std())
        for m in metrics:
            add(job, "validation", job[3], 0, -1, "global", m, g[m].mean(), std=g[m].std())
    ci = boot.set_index(["target", "scenario", "model"])
    for r in test.to_dict("records"):
        job = (r["target"], r["scenario"], "C1", "temporal", r["model"])
        for m in metrics:
            extra = {}
            if m == "f1_macro":
                k = ci.loc[(job[0], job[1], job[4])]
                extra = {"lo": k.ci_lower, "hi": k.ci_upper}
            add(job, "test", "temporal", 0, -1, "global", m, r[m], n=r["n_test"], fit=r["fit_time_sec"],
                inf=r["inference_time_sec"], size=r["model_size_mb"], nf=r["n_features"], **extra)
    pd.DataFrame(rows).to_csv(C.ROOT / "results" / "results.csv", index=False)

    hyper = []
    for job in cache:
        if job[1] == "none" or job[3] != "temporal":
            continue
        clf = M.estimator(job[4], balanced=job[2] == "CW_balanced")
        params = clf.get_params(deep=job[4] in ("svm",))
        if job[4] == "stacking":
            params = {"estimators": "logreg,rf,knn,nb", "final_estimator": "LogisticRegression(max_iter=1000)", "cv": 5}
        for k, v in params.items():
            if not hasattr(v, "fit"):
                hyper.append({"binome_id": BINOME, "model_id": model_id(job), "cv_repetition": 0, "cv_fold": -1,
                              "hyperparameter": k, "value": str(v)})
    pd.DataFrame(hyper).to_csv(C.ROOT / "results" / "hyperparameters.csv", index=False)

    import imblearn, lightgbm, sklearn, xgboost
    versions = json.dumps({"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                           "pandas": pd.__version__, "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__,
                           "imblearn": imblearn.__version__})
    data = M.Data()
    exp = []
    for job, r in cache.items():
        cols = [] if job[1] == "none" else data.columns(job[1], job[2])
        spec = "baseline:" + job[4] if job[1] == "none" else str(M.build(job[4], cols, job[2])) + str(cols)
        exp.append({"binome_id": BINOME, "model_id": model_id(job), "description": f"{job[4]} | {job[1]} | {job[2]} | {job[3]} | {job[0]}",
                    "pipeline_hash": hashlib.sha256(spec.encode()).hexdigest()[:16], "library_versions": versions,
                    "start_time": r["start"], "end_time": r["end"], "git_commit": "", "notes": "seed 42; no git repository"})
    pd.DataFrame(exp).to_csv(C.ROOT / "results" / "experiments.csv", index=False)


def importance(data, selection):
    """Permutation (macro-F1, 10 repeats) and Gini importance on the chronological validation folds."""
    jobs = {(t, sc, "rf") for t in EXP["targets"] for sc in ("A", "B")}
    jobs |= {(t, v["scenario"], v["model"]) for t, v in selection["selected"].items()}
    rows = []
    for target, sc, model in sorted(jobs):
        cols = data.columns(sc, "C1")
        for _, fold, train, val in folds_for(target, "temporal"):
            obj = M.build(model, cols, "C1").fit(data.X.loc[train, cols], data.y(target, train))
            perm = permutation_importance(obj, data.X.loc[val, cols], data.y(target, val), scoring="f1_macro",
                                          n_repeats=10, random_state=C.SEED, n_jobs=2)
            values = {"permutation": perm.importances_mean}
            if model == "rf":
                values["gini"] = obj.named_steps["clf"].feature_importances_
            for method, v in values.items():
                rank = pd.Series(v).rank(ascending=False, method="first").astype(int)
                rows += [{"binome_id": BINOME, "model_id": f"{target}__{sc}__C1__{model}", "cv_repetition": 0, "cv_fold": fold,
                          "method": method, "feature": f, "importance": x, "rank": k} for f, x, k in zip(cols, v, rank)]
    out = pd.DataFrame(rows)
    out.to_csv(C.ROOT / "results" / "feature_importance.csv", index=False)
    return out


def figures(summary, full, test, selection, imp):
    names = C.CLASSES
    short = ["Optimal", "Dry", "Adverse", "High hum.", "Heat"]
    preds = pd.read_csv(OUT / "test_predictions.csv.gz")

    def heat(ax, cm, title):
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{norm[i, j]:.2f}" if cm.size else "", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.55 else "black")
        ax.set_xticks(range(5), short, rotation=45, ha="right")
        ax.set_yticks(range(5), short)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title(title)
        return im

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for row, target in enumerate(EXP["targets"]):
        sel = selection["selected"][target]
        p = preds[(preds.target == target) & (preds.scenario == sel["scenario"]) & (preds.model_name == sel["model"])]
        cm = confusion_matrix(p.y_true, p.y_pred, labels=names)
        ax = axes[row, 0]
        ax.imshow(cm, cmap="Blues")
        for i in range(5):
            for j in range(5):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() * .55 else "black")
        ax.set_xticks(range(5), short, rotation=45, ha="right")
        ax.set_yticks(range(5), short)
        ax.set_xlabel("predicted class")
        ax.set_ylabel("true class")
        ax.set_title(f"{target}: {sel['model']}, {sel['scenario']} (row counts)")
        fig.colorbar(heat(axes[row, 1], cm, f"{target}: share of each true class"), ax=axes[row, 1], label="share of row")
    fig.suptitle("Confusion matrices of the selected models, chronological test")
    save(fig, "ml", "confusion_matrix.png")

    for target in EXP["targets"]:
        sc = selection["selected"][target]["scenario"]
        fig, axes = plt.subplots(3, 4, figsize=(14, 11))
        for ax, model in zip(axes.flat, MODELS):
            p = preds[(preds.target == target) & (preds.scenario == sc) & (preds.model_name == model)]
            heat(ax, confusion_matrix(p.y_true, p.y_pred, labels=names), model)
        axes.flat[-1].axis("off")
        fig.suptitle(f"{target}, scenario {sc}: confusion matrices on the chronological test (share of each true class)")
        save(fig, "ml", f"confusion_matrix_all_models_{target}.png")

    series = [("f1_macro_temporal", "chronological validation"), ("test_f1_macro", "chronological test"),
              ("f1_macro_stratified_10fold", "random stratified 10x3 (supplementary)"),
              ("f1_macro_group_sensor", "unseen sensor ID (supplementary)")]
    order = BASELINES + MODELS
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for ax, target in zip(axes, EXP["targets"]):
        d = full[(full.target == target) & full.scenario.isin(["none", "A"])].set_index("model").loc[order]
        x = np.arange(len(order))
        for i, (col, label) in enumerate(series):
            ax.bar(x + (i - 1.5) * 0.2, d[col], 0.2, label=label)
        ax.set_title(f"{target} (learned models: scenario A, 20 features)")
        ax.set_ylabel("macro-F1")
    axes[1].set_xticks(np.arange(len(order)), order, rotation=35, ha="right")
    axes[1].set_xlabel("model (first four are simple baselines)")
    axes[0].legend(ncol=2)
    fig.suptitle("Macro-F1 by evaluation scheme")
    save(fig, "ml", "cv_results_comparison.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for row, target in enumerate(EXP["targets"]):
        for ax, (col, label) in zip(axes[row], series[:2]):
            p = full[(full.target == target) & (full.scenario != "none")].pivot(index="model", columns="scenario", values=col).loc[MODELS, SCENARIOS]
            im = ax.imshow(p.values, cmap="viridis", aspect="auto")
            for i in range(p.shape[0]):
                for j in range(4):
                    v = p.values[i, j]
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7,
                            color="black" if v > (p.values.min() + p.values.max()) / 2 else "white")
            ax.set_xticks(range(4), SCENARIOS)
            ax.set_yticks(range(len(MODELS)), MODELS)
            ax.set_xlabel("feature scenario")
            ax.set_ylabel("model")
            ax.set_title(f"{target}: {label}")
            fig.colorbar(im, ax=ax, label="macro-F1")
    fig.suptitle("Macro-F1 by model and feature scenario (colour scale differs per panel)")
    save(fig, "ml", "scenario_comparison.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    for ax, target in zip(axes, EXP["targets"]):
        sc = selection["selected"][target]["scenario"]
        d = test[(test.target == target) & test.scenario.isin(["none", sc])].set_index("model").loc[order]
        m = d[[f"f1_{c}" for c in names]].values
        ax.imshow(m, cmap="viridis", vmin=0, vmax=max(0.6, m.max()), aspect="auto")
        for i in range(m.shape[0]):
            for j in range(5):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black" if m[i, j] > .35 else "white")
        ax.set_xticks(range(5), short, rotation=45, ha="right")
        ax.set_yticks(range(len(order)), order)
        ax.set_xlabel("class")
        ax.set_ylabel("model")
        ax.set_title(f"{target} (learned models: scenario {sc})")
    fig.suptitle("Per-class F1 on the chronological test")
    save(fig, "ml", "per_class_f1_test.png")

    d = imp[(imp.method == "permutation") & imp.model_id.str.contains("__rf")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, mid in zip(axes.flat, ["T1__A__C1__rf", "T1__B__C1__rf", "T2__A__C1__rf", "T2__B__C1__rf"]):
        g = d[d.model_id == mid].groupby("feature").importance.agg(["mean", "std"]).sort_values("mean").tail(10)
        ax.barh(g.index, g["mean"], xerr=g["std"])
        ax.set_title(mid.replace("__C1__", " ").replace("__", " "))
        ax.set_xlabel("drop in macro-F1 when shuffled (mean, std over 5 folds)")
        ax.set_ylabel("feature")
    fig.suptitle("Random forest permutation importance on chronological validation folds (top 10)")
    save(fig, "ml", "feature_importance.png")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, folds = load()
    folds.to_csv(OUT / "fold_metrics.csv", index=False)
    s = summarise(folds)
    s.to_csv(OUT / "compare_cv_results.csv", index=False)
    s.to_json(OUT / "compare_cv_results.json", orient="records", indent=1)
    predictions(cache)
    test = pd.read_csv(OUT / "test_metrics.csv")
    boot = pd.read_csv(OUT / "test_bootstrap_ci.csv")
    selection = json.loads((OUT / "selection.json").read_text())
    full = comparison_tables(s, test)
    comparisons(folds)
    schema_files(cache, folds, s, test, boot)
    imp = importance(M.Data(), selection)
    figures(s, full, test, selection, imp)
    print("report tables and figures written")


if __name__ == "__main__":
    run()
