"""Run every validation experiment (development rows only). Resumable: finished units are skipped.
    python src/ml_run.py
The final test set is NOT touched here."""
import itertools
import json
import os
import sys
import time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import joblib                                   # noqa: E402
import numpy as np                              # noqa: E402
import config as C                              # noqa: E402
import ml_models as M                           # noqa: E402
import make_splits as S                         # noqa: E402

CACHE = C.ROOT / "results" / "ml_cache"
DATA = None


def experiment_list():
    e = json.loads((C.ROOT / "config" / "experiments.json").read_text())
    jobs = []
    for target, scheme in itertools.product(e["targets"], e["schemes"]):
        jobs += [(target, "none", "C1", scheme, b) for b in e["baselines"]]
        jobs += [(target, s, "C1", scheme, m) for s in e["scenarios"] for m in e["models"]]
    for target, scheme in itertools.product(e["targets"], ["temporal", "stratified_5fold"]):
        for config, spec in e["preprocessing_experiments"].items():
            jobs += [(target, s, config, scheme, m) for s in spec["scenarios"] for m in spec["models"]]
    order = {"temporal": 0, "stratified_5fold": 1, "stratified_10fold": 2, "group_sensor": 3, "group_zone": 4}
    return sorted(jobs, key=lambda j: (order[j[3]], j[2] != "C1", j[4] == "svm", j[0]))


def folds_for(target, scheme):
    suffix = "" if target == "T1" else "_T2"
    folder = C.ROOT / "splits"
    if scheme == "temporal":
        js = json.loads((folder / f"splits_temporal{suffix}.json").read_text())
        return [(0, int(k), v["train_row_ids"], v["validation_row_ids"]) for k, v in js.items()]
    if scheme.startswith("stratified"):
        stem = "splits_stratified" if scheme == "stratified_10fold" else "splits_stratified5"
        js = json.loads((folder / f"{stem}{suffix}.json").read_text())
    else:
        col = C.SENSOR if scheme == "group_sensor" else "field_zone"
        js = [f for f in json.loads((folder / f"splits_spatial{suffix}.json").read_text()) if f["grouping"] == col]
    return [(f.get("repeat_id", 0), f["fold_id"], f["train_row_ids"], f["validation_row_ids"]) for f in js]


def path_of(job):
    return CACHE / ("__".join(job) + ".joblib")


def run_job(job):
    global DATA
    if path_of(job).exists():
        return
    DATA = DATA or M.Data()
    target, scenario, config, scheme, model = job
    out, start = [], time.strftime("%Y-%m-%dT%H:%M:%S")
    for rep, fold, train, val in folds_for(target, scheme):
        train, val = np.array(train), np.array(val)
        assert not np.intersect1d(train, val).size
        proba, pred, fit_s, inf_s, _, notes = M.fit_predict(DATA, model, target, scenario, config, train, val)
        y = DATA.y(target, val)
        out.append({"rep": rep, "fold": fold, "row_id": val.astype(np.int32), "y": y.astype(np.int8), "pred": pred.astype(np.int8),
                    "proba": proba.astype(np.float32), "fit_s": fit_s, "inf_s": inf_s, "n_train": len(train),
                    "metrics": M.metrics(y, pred, proba), "notes": notes})
    tmp = path_of(job).with_suffix(".tmp")
    joblib.dump({"job": job, "folds": out, "start": start, "end": time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "n_features": 0 if scenario == "none" else len(DATA.columns(scenario, config))}, tmp, compress=3)
    tmp.rename(path_of(job))


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = experiment_list()
    todo = [j for j in jobs if not path_of(j).exists()]
    print(f"{len(jobs)} experiment units, {len(todo)} to run", flush=True)
    for i, _ in enumerate(joblib.Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 2, return_as="generator_unordered",
                                          batch_size=1)(joblib.delayed(run_job)(j) for j in todo), 1):
        if i % 25 == 0 or i == len(todo):
            print(time.strftime("%H:%M:%S"), f"{i}/{len(todo)}", flush=True)
    print("DONE", flush=True)
