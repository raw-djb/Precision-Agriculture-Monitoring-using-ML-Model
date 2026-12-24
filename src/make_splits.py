"""Workflow Phase 3: save every partition and fold once; all models reuse these files."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold, TimeSeriesSplit
import config as C
from splits import boundaries, purge

SPLITS = C.ROOT / "splits"


def development(kind, gap_start, test_start):
    """Supervised development rows: input before the gap, target observed before the test."""
    t = pd.read_csv(C.PROCESSED / f"targets_{kind}.csv", parse_dates=["timestamp", "target_time"])
    d = purge(t[t.timestamp < gap_start], test_start).sort_values(["timestamp", "row_id"]).reset_index(drop=True)
    meta = pd.read_csv(C.PROCESSED / "data_metadata.csv", usecols=["row_id", "field_zone"])
    return t, d.merge(meta, on="row_id", validate="1:1")


def temporal_folds(t, d, gap_start, test_start):
    """Same boundaries as splits.preview: 5 expanding folds on development timestamps."""
    all_dev = t[t.timestamp < gap_start]
    times = np.array(sorted(all_dev.timestamp.unique()))
    for k, (_, idx) in enumerate(TimeSeriesSplit(n_splits=5).split(times), 1):
        start, end = pd.Timestamp(times[idx[0]]), pd.Timestamp(times[idx[-1]])
        train = purge(all_dev[all_dev.timestamp < start - pd.Timedelta(hours=C.GAP_HOURS)], start)
        val = d[(d.timestamp >= start) & (d.timestamp <= end)]
        gap = all_dev[(all_dev.timestamp < start) & ~all_dev.row_id.isin(train.row_id) & (all_dev.status == "ok")]
        yield k, train.row_id.to_numpy(), val.row_id.to_numpy(), gap.row_id.to_numpy()


def all_folds(d):
    """(scheme, repeat, fold, train_ids, validation_ids) for the non-temporal schemes."""
    ids, y = d.row_id.to_numpy(), d.target_label.to_numpy()
    rep = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=C.SEED)
    for i, (a, b) in enumerate(rep.split(ids, y)):
        yield "stratified_10fold", i // 10, i % 10 + 1, ids[a], ids[b]
    for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(ids, y), 1):
        yield "stratified_5fold", 0, i, ids[a], ids[b]
    for scheme, col in [("group_sensor", C.SENSOR), ("group_zone", "field_zone")]:
        for i, (a, b) in enumerate(GroupKFold(5).split(ids, y, d[col]), 1):
            yield scheme, 0, i, ids[a], ids[b]


def run():
    SPLITS.mkdir(exist_ok=True)
    clean = pd.read_csv(C.PROCESSED / "data_clean.csv", usecols=["row_id", "timestamp"], parse_dates=["timestamp"])
    gap_start, test_start = boundaries(clean)
    masks = {"development": clean.timestamp < gap_start,
             "gap": (clean.timestamp >= gap_start) & (clean.timestamp < test_start),
             "test": clean.timestamp >= test_start}
    names = {"development": "dev_index.csv", "gap": "gap_index.csv", "test": "test_index.csv"}
    for part, mask in masks.items():
        clean[mask].assign(partition=part).to_csv(SPLITS / names[part], index=False)
    summary = {"rule": "latest 20% of rows by time is the test; 24 h gap before it; training targets must be observed before the next block",
               "gap_start": str(gap_start), "test_start": str(test_start), "test_end": str(clean.timestamp.max()),
               "development_start": str(clean.timestamp.min()), "rows": {k: int(v.sum()) for k, v in masks.items()},
               "gap_hours": C.GAP_HOURS, "dataset_sha256": C.EXPECTED_SHA256, "targets": {}}
    for kind in ("T1", "T2"):
        suffix = "" if kind == "T1" else "_T2"
        t, d = development(kind, gap_start, test_start)
        lab = t.set_index("row_id").target_label
        stamp = t.set_index("row_id").timestamp
        test = t[(t.timestamp >= test_start) & (t.status == "ok")]
        summary["targets"][kind] = {"development_supervised": len(d), "test_supervised": len(test),
                                    "development_purged_at_test": int(((t.timestamp < gap_start) & (t.status == "ok")).sum()) - len(d),
                                    "test_class_counts": test.target_label.value_counts().to_dict()}
        frames, info, js, counts = [], [], {}, []
        for k, train, val, gap in temporal_folds(t, d, gap_start, test_start):
            for split, ids in [("train", train), ("gap", gap), ("validation", val)]:
                frames.append(pd.DataFrame({"fold_id": k, "row_id": ids, "timestamp": stamp.loc[ids].values, "split": split}))
                if split != "gap":
                    n = lab.loc[ids].value_counts().reindex(C.CLASSES, fill_value=0)
                    counts += [{"fold_id": k, "split": split, "class": c, "count": int(n[c]), "proportion": n[c] / len(ids)} for c in C.CLASSES]
            info.append({"fold_id": k, "train_start": stamp.loc[train].min(), "train_end": stamp.loc[train].max(),
                         "validation_start": stamp.loc[val].min(), "validation_end": stamp.loc[val].max(),
                         "n_train": len(train), "n_gap": len(gap), "n_validation": len(val)})
            js[k] = {"train_row_ids": train.tolist(), "gap_row_ids": gap.tolist(), "validation_row_ids": val.tolist()}
        pd.concat(frames).to_csv(SPLITS / f"splits_temporal{suffix}.csv", index=False)
        C.save_json(js, SPLITS / f"splits_temporal{suffix}.json")
        pd.DataFrame(info).to_csv(SPLITS / f"temporal_fold_summary{suffix}.csv", index=False)
        pd.DataFrame(counts).to_csv(SPLITS / f"temporal_class_counts{suffix}.csv", index=False)

        collected, strat_counts = {}, []
        for scheme, rep, k, train, val in all_folds(d):
            collected.setdefault(scheme, []).append((rep, k, train, val))
            if scheme.startswith("stratified"):
                for split, ids in [("train", train), ("validation", val)]:
                    n = lab.loc[ids].value_counts().reindex(C.CLASSES, fill_value=0)
                    strat_counts += [{"repeat_id": rep, "fold_id": k, "split": split, "class": c, "count": int(n[c]),
                                      "proportion": n[c] / len(ids), "scheme": scheme} for c in C.CLASSES]
        for scheme, stem in [("stratified_10fold", "splits_stratified"), ("stratified_5fold", "splits_stratified5")]:
            pd.concat([pd.DataFrame({"repeat_id": r, "fold_id": k, "row_id": ids, "split": s})
                       for r, k, tr, va in collected[scheme] for s, ids in [("train", tr), ("validation", va)]]
                      ).to_csv(SPLITS / f"{stem}{suffix}.csv", index=False)
            (SPLITS / f"{stem}{suffix}.json").write_text(json.dumps(
                [{"repeat_id": r, "fold_id": k, "train_row_ids": tr.tolist(), "validation_row_ids": va.tolist()}
                 for r, k, tr, va in collected[scheme]]))
        pd.DataFrame(strat_counts).to_csv(SPLITS / f"stratified_class_counts{suffix}.csv", index=False)
        group = d.set_index("row_id")
        frames, js = [], []
        for scheme, col in [("group_sensor", C.SENSOR), ("group_zone", "field_zone")]:
            for _, k, tr, va in collected[scheme]:
                for s, ids in [("train", tr), ("validation", va)]:
                    frames.append(pd.DataFrame({"fold_id": k, "row_id": ids, "group_id": group.loc[ids, col].values, "split": s, "grouping": col}))
                js.append({"grouping": col, "fold_id": k, "train_group_ids": sorted(group.loc[tr, col].unique()),
                           "validation_group_ids": sorted(group.loc[va, col].unique()),
                           "train_row_ids": tr.tolist(), "validation_row_ids": va.tolist()})
        pd.concat(frames).to_csv(SPLITS / f"splits_spatial{suffix}.csv", index=False)
        (SPLITS / f"splits_spatial{suffix}.json").write_text(json.dumps(js, default=str))
    base = {"random_seed": C.SEED, "target_column": C.TARGET, "dataset_sha256": C.EXPECTED_SHA256, "files_without_suffix": "T1", "suffix_T2": "_T2"}
    C.save_json({**base, "n_splits": 10, "n_repeats": 3, "additional_n_splits": 5, "rows": "development supervised"}, SPLITS / "stratified_cv_config.json")
    C.save_json({**base, "n_splits": 5, "gap_hours": C.GAP_HOURS, "gap_rows_workflow_equivalent": 48, "timestamp_column": "timestamp",
                 "ordering": "by input timestamp", "purge": "training target_time < validation start"}, SPLITS / "temporal_cv_config.json")
    C.save_json({**base, "n_splits": 5, "grouping_columns": [C.SENSOR, "field_zone"],
                 "interpretation": "unseen sensor ID / unseen zone label hold-outs only; NOT spatial validation"}, SPLITS / "spatial_cv_config.json")
    C.save_json(summary, SPLITS / "split_summary.json")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
