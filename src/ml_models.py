"""Model definitions (standard values of the assignment's table, p5-7) and one fit/score function."""
import time
import warnings
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
import config as C
from pipeline import build_preprocessor
from sklearn.feature_selection import SelectKBest, f_classif

SCALED = {"logreg", "knn", "svm", "mlp"}
FAMILY = {"majority": "baseline", "stratified_random": "baseline", "persistence": "baseline", "hour_of_day": "baseline",
          "nb": "baseline", "tree": "tree", "logreg": "linear", "knn": "neighbors", "svm": "kernel", "rf": "ensemble",
          "extra_trees": "ensemble", "xgboost": "boosting", "lightgbm": "boosting", "mlp": "neural", "stacking": "meta"}


def estimator(name, balanced=False):
    w = "balanced" if balanced else None
    s = C.SEED
    if name == "nb":
        return GaussianNB(var_smoothing=1e-9)
    if name == "tree":
        return DecisionTreeClassifier(random_state=s)
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=1000, class_weight=w)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform")
    if name == "svm":       # probabilities by sigmoid calibration inside the training rows
        return CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", gamma="scale", class_weight=w, cache_size=800), cv=3, ensemble=False)
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, max_features="sqrt", class_weight=w, random_state=s, n_jobs=1)
    if name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=100, max_features="sqrt", random_state=s, n_jobs=1)
    if name == "xgboost":
        return XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, reg_alpha=0, reg_lambda=1,
                             subsample=1.0, colsample_bytree=1.0, random_state=s, n_jobs=1, verbosity=0)
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31, max_depth=-1, class_weight=w,
                              random_state=s, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(100,), activation="relu", max_iter=200, random_state=s)
    if name == "stacking":
        base = [("logreg", estimator("logreg")), ("rf", estimator("rf")), ("knn", estimator("knn")), ("nb", estimator("nb"))]
        return StackingClassifier(base, final_estimator=LogisticRegression(max_iter=1000), cv=5, n_jobs=1)
    raise ValueError(name)


def build(model, columns, config):
    scaler = "standard" if model in SCALED or model == "stacking" else "none"
    scaler = {"C3_no_scaling": "none", "C3_robust": "robust"}.get(config, scaler)

    pre = build_preprocessor(
        columns,
        scaler=scaler,
        imputer="knn" if config == "C2_knn_impute" else None,
        clip=(0.01, 0.99) if config == "C4_clip" else None
    )

    clf = estimator(model, balanced=config == "CW_balanced")

    if config == "SMOTE":
        return ImbPipeline([
            ("pre", pre),
            ("smote", SMOTE(random_state=C.SEED)),
            ("clf", clf)
        ])

    if config == "FS_k10":
        return Pipeline([
            ("pre", pre),
            ("select", SelectKBest(score_func=f_classif, k=10)),
            ("clf", clf)
        ])

    return Pipeline([
        ("pre", pre),
        ("clf", clf)
    ])


class Data:
    """Predictor table indexed by row_id, plus target labels and times."""

    def __init__(self):
        clean = pd.read_csv(C.PROCESSED / "data_clean.csv", parse_dates=["timestamp"])
        feats = pd.read_csv(C.PROCESSED / "temporal_features.csv")
        self.X = clean.merge(feats, on="row_id", validate="1:1").set_index("row_id")
        self.sets = __import__("json").loads((C.PROCESSED / "feature_sets.json").read_text())
        self.targets = {k: pd.read_csv(C.PROCESSED / f"targets_{k}.csv").set_index("row_id") for k in ("T1", "T2")}
        self.code = {c: i for i, c in enumerate(C.CLASSES)}

    def columns(self, scenario, config):
        cols = list(self.sets[scenario]["base"])
        if config in ("C5_temporal", "C2_knn_impute"):
            cols += self.sets[scenario]["engineered"]
        if config == "H_hour":
            cols += ["hour_sin", "hour_cos"]
        return cols

    def y(self, target, ids, col="target_label"):
        return self.targets[target].loc[ids, col].map(self.code).to_numpy()


def baseline_proba(name, data, target, train, val):
    y = data.y(target, train)
    prior = np.bincount(y, minlength=5) / len(y)
    if name == "majority":
        return np.tile(np.eye(5)[prior.argmax()], (len(val), 1)), None
    if name == "stratified_random":
        m = DummyClassifier(strategy="stratified", random_state=C.SEED).fit(np.zeros((len(y), 1)), y)
        pred = m.predict(np.zeros((len(val), 1)))
        return np.tile(prior, (len(val), 1)), pred
    if name == "persistence":
        return np.eye(5)[data.y(target, val, "current_label")], None
    if name == "hour_of_day":
        hours = data.X.timestamp.dt.hour
        table = np.ones((24, 5)) * prior       # one pseudo-row of the overall mix per hour
        np.add.at(table, (hours.loc[train].to_numpy(), y), 1)
        return (table / table.sum(axis=1, keepdims=True))[hours.loc[val].to_numpy()], None
    raise ValueError(name)


def fit_predict(data, model, target, scenario, config, train, val):
    """Returns probabilities (n,5), predicted codes, fit seconds, inference seconds, fitted object, warnings."""
    t0 = time.time()
    if scenario == "none":
        proba, pred = baseline_proba(model, data, target, train, val)
        fit_s, inf_s, obj, notes = time.time() - t0, 0.0, None, []
    else:
        cols = data.columns(scenario, config)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            obj = build(model, cols, config).fit(data.X.loc[train, cols], data.y(target, train))
            fit_s = time.time() - t0
            t0 = time.time()
            raw = obj.predict_proba(data.X.loc[val, cols])
            pred = obj.predict(data.X.loc[val, cols])
            inf_s = time.time() - t0
        notes = sorted({type(x.message).__name__ for x in w if "Convergence" in type(x.message).__name__})
        proba = np.zeros((len(val), 5))
        proba[:, obj.classes_.astype(int)] = raw
    if pred is None:
        pred = proba.argmax(axis=1)
    return proba, np.asarray(pred, dtype=int), fit_s, inf_s, obj, notes


def metrics(y, pred, proba):
    lab = list(range(5))
    p, r, f, sup = precision_recall_fscore_support(y, pred, labels=lab, zero_division=0)
    cm = confusion_matrix(y, pred, labels=lab)
    tn = cm.sum() - cm.sum(0) - cm.sum(1) + np.diag(cm)
    fp = cm.sum(0) - np.diag(cm)
    present = np.unique(y)
    onehot = np.eye(5)[y]
    out = {"accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
           "precision_macro": p.mean(), "recall_macro": r.mean(), "f1_macro": f.mean(),
           "f1_weighted": float((f * sup).sum() / sup.sum()), "specificity": float(np.mean(tn / (tn + fp))),
           "auc_roc": float(np.mean([roc_auc_score(onehot[:, k], proba[:, k]) for k in present])) if len(present) > 1 else np.nan,
           "pr_auc": float(np.mean([average_precision_score(onehot[:, k], proba[:, k]) for k in present]))}
    for i, c in enumerate(C.CLASSES):
        out.update({f"precision_{c}": p[i], f"recall_{c}": r[i], f"f1_{c}": f[i]})
    return {k: float(v) for k, v in out.items()}
