"""Check that numbers in the PDF and the slides agree with the saved result files.
    python reports/final/verify_consistency.py"""
import json
import re
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results/tables"
pdf = "\n".join(p.extract_text() for p in PdfReader(ROOT / "reports/final/GroupXX_Report.pdf").pages)
prs = Presentation(ROOT / "presentation/GroupXX_Presentation.pptx")
checks, failed = 0, []


def check(ok, what):
    global checks
    checks += 1
    if not ok:
        failed.append(what)


test = pd.read_csv(T / "ml/test_metrics.csv").set_index(["target", "scenario", "model"])
mc = pd.read_csv(T / "ml/model_comparison.csv").set_index(["target", "scenario", "model"])
names = {"Majority (B1)": "majority", "Stratified random (B2)": "stratified_random", "Persistence": "persistence", "Hour of day": "hour_of_day",
         "Naive Bayes (B3)": "nb", "Decision tree (B4)": "tree", "Logistic regression": "logreg", "KNN": "knn", "SVM (RBF)": "svm",
         "Random forest": "rf", "Extra Trees": "extra_trees", "XGBoost": "xgboost", "LightGBM": "lightgbm", "MLP": "mlp", "Stacking": "stacking"}
base = {"majority", "stratified_random", "persistence", "hour_of_day"}

# 1. the two test tables of the PDF, row by row
cols = ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro", "auc_roc", "pr_auc"]
for t, start, end in [("T1", "T1 test results", "T2 test results"), ("T2", "T2 test results", "The 95% interval")]:
    block = pdf[pdf.index(start): pdf.index(end)]
    for label, m in names.items():
        hit = re.search(rf"^{re.escape(label)}\s+((?:\d\.\d{{3}}\s+){{8}})", block, re.M)
        row = test.loc[(t, "none" if m in base else "A_noP", m)]
        check(hit is not None and hit.group(1).split() == [f"{row[c]:.3f}" for c in cols], f"PDF {t} test row {label}")

# 2. slide tables and chart
slides = list(prs.slides)
allowed = {f"{v:.3f}" for df in (test, mc) for v in df.select_dtypes("number").to_numpy().ravel() if v == v}
boot = pd.read_csv(T / "ml/test_bootstrap_ci.csv")
pre = pd.read_csv(T / "ml/preprocessing_experiments.csv")
allowed |= {f"{v:.3f}" for df in (boot, pre) for v in df.select_dtypes("number").to_numpy().ravel() if v == v}
text = []
for s in slides:
    for sh in s.shapes:
        if sh.has_text_frame:
            text.append(sh.text_frame.text)
        if sh.has_table:
            rows = [[c.text for c in r.cells] for r in sh.table.rows]
            text += [" ".join(r) for r in rows]
            if rows[0][0] == "Validation macro-F1":
                for r in rows[1:]:
                    want = [f"{mc.loc[(t, sc, names.get(r[0], names.get(r[0] + ' (B3)', names.get(r[0] + ' (B4)'))))].f1_macro_temporal:.3f}"
                            for t in ("T1", "T2") for sc in ("A", "A_noP", "B", "B_noP")]
                    check(r[1:] == want, f"slide scenario table row {r[0]}")
        if sh.has_chart and len(sh.chart.plots[0].categories) == 5 and len(sh.chart.plots[0].series) == 2:
            for t, series, chosen in zip(("T1", "T2"), sh.chart.plots[0].series, ("tree", "nb")):
                want = [test.loc[(t, "none", m)].f1_macro for m in ("majority", "stratified_random", "persistence", "hour_of_day")] + [test.loc[(t, "A_noP", chosen)].f1_macro]
                check([f"{v:.3f}" for v in series.values] == [f"{v:.3f}" for v in want], f"slide chart {t}")
for token in re.findall(r"(?<![\d.])0\.\d{3}(?![\d])", " ".join(text)):
    check(token in allowed, f"slide number {token} not found in result files")

# 3. numbers typed into the prose
ratio = json.loads((T / "eda/general_summary.json").read_text())
check(abs(ratio["imbalance_ratio_max_over_min"] - 10.6) < 0.06, "imbalance 10.6")
check(ratio["pca_components_for_90pct"] == 12, "12 PCA components")
cyc = pd.read_csv(T / "eda/cycle_strength.csv").set_index("variable").share_of_variance_explained_by_hour
for var, pct in [("evapotranspiration_mm", 95), ("solar_radiation_w_m2", 95), ("air_temperature_c", 85), ("relative_humidity_pct", 69)]:
    check(abs(100 * cyc[var] - pct) <= 0.6, f"hour share {var} is {100 * cyc[var]:.1f}, text says {pct}")
fi = pd.read_csv(T / "eda/fisher_ratios.csv")
check(round(fi.fisher_current_class.max(), 2) == 1.21 and round(fi.fisher_T1_dev.max(), 3) == 0.001 and round(fi.fisher_T2_dev.max(), 2) == 0.17, "Fisher ratios")
mon = pd.read_csv(T / "eda/cycle_strength.csv").share_of_variance_explained_by_month.max()
check(mon < 0.001, f"month share max {mon:.5f} < 0.1%")

# 4. names, scope and placeholders
for word in ("spatial generalisation",):
    for m in re.finditer(word, pdf):
        check("no " in pdf[max(0, m.start() - 60):m.start()].lower().replace("\n", " "), f"unnegated '{word}': ...{pdf[max(0, m.start() - 60):m.end()]}")
sel = json.loads((T / "ml/selection.json").read_text())["selected"]
check((sel["T1"]["model"], sel["T1"]["scenario"], sel["T2"]["model"], sel["T2"]["scenario"]) == ("tree", "A_noP", "nb", "A_noP"), "selected models")
for n in ("0.204", "0.261", "0.258"):
    check(n in pdf and n in " ".join(text) + " ".join(f"{v:.3f}" for s in slides for sh in s.shapes if sh.has_chart for p in sh.chart.plots for se in p.series for v in se.values), f"headline {n} in both")

print(f"{checks} checks, {len(failed)} failed")
print("\n".join(failed))
