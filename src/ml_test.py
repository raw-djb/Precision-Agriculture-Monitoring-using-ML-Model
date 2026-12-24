"""Final chronological test.  1) freeze the selection from validation folds  2) evaluate once.
Run after ml_run.py:  python src/ml_test.py"""
import json
import pickle
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import config as C
import ml_models as M
from ml_run import CACHE, experiment_list, path_of

OUT = C.ROOT / "results" / "tables" / "ml"
N_FEATURES = {"A": 20, "A_noP": 16, "B": 17, "B_noP": 13}


def validation_scores():
    rows = []
    for job in experiment_list():
        if job[3] == "temporal" and job[2] == "C1" and job[1] != "none":
            folds = joblib.load(path_of(job))["folds"]
            rows.append({"target": job[0], "scenario": job[1], "model": job[4],
                         "val_f1_macro_mean": np.mean([f["metrics"]["f1_macro"] for f in folds]),
                         "val_f1_macro_std": np.std([f["metrics"]["f1_macro"] for f in folds], ddof=1),
                         "n_features": N_FEATURES[job[1]]})
    return pd.DataFrame(rows)


def freeze_selection():
    path = OUT / "selection.json"
    if path.exists():
        return json.loads(path.read_text())
    v = validation_scores().sort_values(["target", "val_f1_macro_mean", "n_features"], ascending=[True, False, True])
    v.to_csv(OUT / "validation_ranking.csv", index=False)
    best = {t: g.iloc[0].to_dict() for t, g in v.groupby("target")}
    sel = {"frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "rule": json.loads((C.ROOT / "config/experiments.json").read_text())["selection_rule"],
           "selected": best, "test_evaluated_before_freeze": False}
    C.save_json(sel, path)
    return sel


def day_bootstrap(y, preds, days, n=1000):
    """Macro-F1 resampled by whole days (rows of one day stay together). preds: name -> codes."""
    rng = np.random.default_rng(C.SEED)
    unique = np.unique(days)
    index = [np.flatnonzero(days == d) for d in unique]
    out = {k: np.empty(n) for k in preds}
    for b in range(n):
        take = np.concatenate([index[i] for i in rng.integers(0, len(unique), len(unique))])
        for k, p in preds.items():
            out[k][b] = f1_score(y[take], p[take], labels=range(5), average="macro", zero_division=0)
    return out


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    selection = freeze_selection()
    data = M.Data()
    e = json.loads((C.ROOT / "config/experiments.json").read_text())
    split = {k: pd.read_csv(C.ROOT / "splits" / f) for k, f in [("dev", "dev_index.csv"), ("test", "test_index.csv")]}
    test_start = pd.Timestamp(json.loads((C.ROOT / "splits/split_summary.json").read_text())["test_start"])
    metrics_rows, predictions, boot_rows = [], [], []
    for target in e["targets"]:
        t = data.targets[target]
        usable = t[t.status == "ok"]
        train = usable[usable.index.isin(split["dev"].row_id) & (pd.to_datetime(usable.target_time) < test_start)].index.to_numpy()
        test = usable[usable.index.isin(split["test"].row_id)].index.to_numpy()
        assert pd.to_datetime(t.loc[train].target_time).max() < test_start <= pd.to_datetime(t.loc[test].timestamp).min()
        y = data.y(target, test)
        days = data.X.loc[test].timestamp.dt.date.astype(str).to_numpy()
        preds = {}
        units = [("none", b) for b in e["baselines"]] + [(s, m) for s in e["scenarios"] for m in e["models"]]
        for scenario, model in units:
            proba, pred, fit_s, inf_s, obj, notes = M.fit_predict(data, model, target, scenario, "C1", train, test)
            size = len(pickle.dumps(obj)) / 1e6 if obj is not None else 0.0
            key = f"{scenario}|{model}"
            preds[key] = pred
            metrics_rows.append({"target": target, "scenario": scenario, "model": model, "n_train": len(train), "n_test": len(test),
                                 "fit_time_sec": fit_s, "inference_time_sec": inf_s, "model_size_mb": size,
                                 "n_features": 0 if obj is None else len(data.columns(scenario, "C1")), **M.metrics(y, pred, proba)})
            df = pd.DataFrame(proba.round(5), columns=[f"proba_{c}" for c in C.CLASSES])
            df.insert(0, "row_id", test)
            df.insert(1, "y_true", np.array(C.CLASSES)[y])
            df.insert(2, "y_pred", np.array(C.CLASSES)[pred])
            df = df.assign(target=target, scenario=scenario, model_name=model, preprocessing_config="C1")
            predictions.append(df)
            sel = selection["selected"][target]
            if (scenario, model) == (sel["scenario"], sel["model"]) or (scenario == sel["scenario"] and model == "logreg"):
                (C.ROOT / "models").mkdir(exist_ok=True)
                joblib.dump(obj, C.ROOT / "models" / f"{target}__{scenario}__{model}.joblib", compress=3)
            print(target, scenario, model, round(metrics_rows[-1]["f1_macro"], 3), flush=True)
        boot = day_bootstrap(y, preds, days)
        for key, sample in boot.items():
            scenario, model = key.split("|")
            row = {"target": target, "scenario": scenario, "model": model,
                   "f1_macro": f1_score(y, preds[key], labels=range(5), average="macro", zero_division=0),
                   "ci_lower": np.quantile(sample, 0.025), "ci_upper": np.quantile(sample, 0.975)}
            for base in ("stratified_random", "hour_of_day", "majority"):
                diff = sample - boot[f"none|{base}"]
                row.update({f"delta_vs_{base}": row["f1_macro"] - f1_score(y, preds[f"none|{base}"], labels=range(5), average="macro", zero_division=0),
                            f"delta_vs_{base}_lower": np.quantile(diff, 0.025), f"delta_vs_{base}_upper": np.quantile(diff, 0.975)})
            boot_rows.append(row)
    pd.DataFrame(metrics_rows).to_csv(OUT / "test_metrics.csv", index=False)
    pd.concat(predictions).to_csv(OUT / "test_predictions.csv.gz", index=False)
    pd.DataFrame(boot_rows).to_csv(OUT / "test_bootstrap_ci.csv", index=False)


if __name__ == "__main__":
    run()
