"""Step 2: T1 and T2 future targets (rules in temporal.py)."""
import pandas as pd
import config as C
import temporal as T
from preprocess import load_typed


def run():
    _, df = load_typed()
    meta = {"rules": {"same_sensor_only": True, "strictly_later": True,
                      "T1": "next distinct timestamp of the same sensor",
                      "T2": f"closest reading to t+{C.T2_HORIZON_H}h within +-{C.T2_TOLERANCE_H}h; tie takes earlier",
                      "conflicting_duplicate_timestamp": "ambiguous_label",
                      "horizon_h": "reporting only, never a predictor"},
            "targets": {}}
    for kind in ("T1", "T2"):
        t = T.build_targets(df, kind).rename(columns={C.TARGET: "current_label"})
        t.to_csv(C.PROCESSED / f"targets_{kind}.csv", index=False)
        meta["targets"][kind] = {"rows": len(t), "usable": int((t.status == "ok").sum()),
                                 "status_counts": t.status.value_counts().to_dict(),
                                 "class_counts": t.target_label.value_counts().to_dict(),
                                 "horizon_h": t.horizon_h.describe().round(3).to_dict()}
    C.save_json(meta, C.PROCESSED / "target_metadata.json")


if __name__ == "__main__":
    run()
