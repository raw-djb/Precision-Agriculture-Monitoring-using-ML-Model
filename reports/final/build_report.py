"""Build GroupXX_Report.pdf from the saved results. All metrics are read from files.
    python reports/final/report_data.py && python reports/final/build_report.py"""
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402

D = json.loads((ROOT / "results/tables/report/report_data.json").read_text())
FIG = ROOT / "results/figures"
TEST = pd.DataFrame(D["test"]).set_index(["target", "scenario", "model"])
BOOT = pd.DataFrame(D["boot"]).set_index(["target", "scenario", "model"])
MC = pd.DataFrame(D["model_comparison"]).set_index(["target", "scenario", "model"])
L1 = pd.DataFrame(D["level1"]).set_index(["target", "scenario", "model"])
SEL = D["selection"]
MODELS = ["nb", "tree", "logreg", "knn", "svm", "rf", "extra_trees", "xgboost", "lightgbm", "mlp", "stacking"]
BASE = ["majority", "stratified_random", "persistence", "hour_of_day"]
SC = ["A", "A_noP", "B", "B_noP"]
NAME = {"majority": "Majority (B1)", "stratified_random": "Stratified random (B2)", "persistence": "Persistence",
        "hour_of_day": "Hour of day", "nb": "Naive Bayes (B3)", "tree": "Decision tree (B4)", "logreg": "Logistic regression",
        "knn": "KNN", "svm": "SVM (RBF)", "rf": "Random forest", "extra_trees": "Extra Trees", "xgboost": "XGBoost",
        "lightgbm": "LightGBM", "mlp": "MLP", "stacking": "Stacking"}
CLS = C.CLASSES

for name, style in [("LS", "Regular"), ("LS-B", "Bold"), ("LS-I", "Italic"), ("LS-BI", "BoldItalic")]:
    pdfmetrics.registerFont(TTFont(name, f"/usr/share/fonts/truetype/liberation/LiberationSerif-{style}.ttf"))
pdfmetrics.registerFontFamily("LS", normal="LS", bold="LS-B", italic="LS-I", boldItalic="LS-BI")
INK = colors.HexColor("#14432F")
body = ParagraphStyle("body", fontName="LS", fontSize=11, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=body, fontName="LS-B", fontSize=15, leading=19, textColor=INK, spaceBefore=10, spaceAfter=7, alignment=0)
h2 = ParagraphStyle("h2", parent=h1, fontSize=12, leading=15, spaceBefore=6, spaceAfter=4)
cap = ParagraphStyle("cap", parent=body, fontSize=9.5, leading=12, alignment=TA_CENTER, spaceBefore=3, spaceAfter=9)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=11, alignment=0, spaceAfter=0)
bul = ParagraphStyle("bul", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=2, alignment=0)
center = ParagraphStyle("center", parent=body, alignment=TA_CENTER)
title = ParagraphStyle("title", parent=center, fontName="LS-B", fontSize=21, leading=27, textColor=INK)

S, count = [], {"fig": 0, "tab": 0}


def P(text):
    S.append(Paragraph(text, body))


def bullets(items):
    for i in items:
        S.append(Paragraph(i, bul, bulletText="•"))
    S.append(Spacer(1, 4))


def H(text, level=1):
    S.append(CondPageBreak(3.2 * cm))
    S.append(Paragraph(text, h1 if level == 1 else h2))


def table(rows, caption, widths=None, left=1):
    count["tab"] += 1
    data = [[Paragraph(f"<b>{c}</b>" if i == 0 else str(c), cell) for c in r] for i, r in enumerate(rows)]
    n = len(rows[0])
    widths = widths or [4.2 * cm] + [(16 - 4.2) / (n - 1) * cm] * (n - 1)
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.9, INK), ("LINEBELOW", (0, 0), (-1, 0), 0.6, INK),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F2")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    block = [Paragraph(f"<b>Table {count['tab']}.</b> {caption}", cap), t, Spacer(1, 9)]
    S.append(KeepTogether(block) if len(rows) < 30 else block[0])
    if len(rows) >= 30:
        S.extend(block[1:])


def figure(path, caption, width=16, maxh=19):
    count["fig"] += 1
    w, h = PILImage.open(path).size
    wcm, hcm = width, width * h / w
    if hcm > maxh:
        wcm, hcm = maxh * w / h, maxh
    S.append(KeepTogether([Image(str(path), width=wcm * cm, height=hcm * cm),
                           Paragraph(f"<b>Figure {count['fig']}.</b> {caption}", cap)]))


def f3(x):
    return f"{x:.3f}"


def sg(x):
    return f"{x:+.3f}"


def pipeline_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = ["Original CSV\n15,000 × 32\n(read only)", "Cleaning\n(type conversion\nonly)", "Targets T1, T2\n+ past-only\nfeatures",
             "Chronological\nsplit, gap and\ntarget-time purge", "Pipeline fitted\non training rows\n(impute, scale, model)",
             "Choose on\nvalidation folds,\nthen test once"]
    fig, ax = plt.subplots(figsize=(11, 1.7))
    for i, s in enumerate(steps):
        ax.text(i * 2, 0, s, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.5", fc="#E8F0EA", ec="#14432F"))
        if i:
            ax.annotate("", xy=(i * 2 - 0.85, 0), xytext=(i * 2 - 1.15, 0), arrowprops=dict(arrowstyle="->", color="#14432F"))
    ax.set_xlim(-1, 11)
    ax.set_ylim(-1, 1)
    ax.axis("off")
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


class Doc(BaseDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2") and f.getPlainText() != "Contents":
            text = f.getPlainText()
            key = f"s{abs(hash(text))}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, 0 if f.style.name == "h1" else 1, closed=False)
            if f.style.name == "h1":
                self.notify("TOCEntry", (0, text, self.page, key))


def footer(canvas, doc):
    if doc.page > 1:
        canvas.setFont("LS", 9)
        canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))


def build():
    pipeline_figure()
    chk, sp, rule = D["checks"], D["split"], D["label_rule"]
    s1, s2 = SEL["T1"], SEL["T2"]
    k1, k2 = ("T1", s1["scenario"], s1["model"]), ("T2", s2["scenario"], s2["model"])
    t1, t2, b1, b2 = TEST.loc[k1], TEST.loc[k2], BOOT.loc[k1], BOOT.loc[k2]
    base = lambda t, m: TEST.loc[(t, "none", m)].f1_macro
    pre = pd.DataFrame(D["preprocessing"])
    ab = pre[pre.scheme == "temporal"].groupby(["config", "target"]).delta.mean()
    rfw = pre[(pre.scheme == "temporal") & (pre.target == "T2") & (pre.model == "rf") & (pre.config == "CW_balanced")].iloc[0]
    eff = pd.DataFrame(D["effects"]).set_index(["target", "evaluation", "effect_of"])
    cc = pd.DataFrame(D["comparison_counts"]).set_index(["target", "kind"])
    st = pd.DataFrame(D["stability"])
    conf = pd.DataFrame(D["confidence"])

    # ---------------- title, abstract, contents
    S.extend([Spacer(1, 2.5 * cm), Paragraph("[University name] · [Department]", center), Paragraph("Master 1 Computer Science · Academic year 2026–2027", center),
              Spacer(1, 2.2 * cm), Paragraph("Precision Agriculture Monitoring<br/>Using Machine Learning Models", title), Spacer(1, 0.6 * cm),
              Paragraph("Predicting the future environmental condition of a sensor node: a comparative study", center), Spacer(1, 3.5 * cm),
              Paragraph("Mini-project, Part 1: technical report", center), Spacer(1, 1.5 * cm),
              Paragraph("Student(s): [name(s)]<br/>Pair (binôme): BXX<br/>Instructor: [name]<br/>Date: December 2026", center), PageBreak()])
    S.append(Paragraph("Abstract", h1))
    P(f"This work studies whether the environmental condition of an agricultural sensor node (five classes) can be predicted for a <i>future</i> reading. "
      f"The dataset contains 15,000 readings and 32 columns. Two forecasting targets are built: the class at the next reading of the same sensor (T1) and about 24 hours later (T2). "
      f"Eleven classification models and four simple baselines are compared under four feature scenarios, using chronological validation as the main evidence and stratified and grouped cross-validation as supplementary checks. "
      f"On the chronological test, the model selected for T1 (decision tree, scenario A_noP) reaches macro-F1 {f3(t1.f1_macro)}, compared with {f3(base('T1','stratified_random'))} for stratified random guessing. "
      f"The model selected for T2 (Gaussian naive Bayes, A_noP) reaches {f3(t2.f1_macro)} (95% interval {f3(b2.ci_lower)}–{f3(b2.ci_upper)}), compared with {f3(base('T2','persistence'))} for persistence. "
      "The conclusion is mainly negative: no method tried found usable information about the next reading in the current measurements, and only a weak signal was found, apparently related to the time of day, about the reading one day later. No spatial generalisation is claimed.")
    P("<b>Keywords:</b> precision agriculture, multi-class classification, time series, data leakage, chronological validation.")
    S.append(Spacer(1, 8))
    S.append(Paragraph("Contents", h1))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("toc", fontName="LS", fontSize=10.5, leading=13.5)]
    S.extend([toc, PageBreak()])

    # ---------------- 1-2
    H("1. Introduction")
    P("Precision agriculture uses connected sensors to follow soil and weather conditions. Classification models can turn these measurements into a field condition that signals possible stress. "
      "A warning is most useful when it arrives <i>before</i> the condition occurs. The project therefore treats the task as forecasting: from the measurements available now, predict the condition of a later reading. "
      "The classes are Optimal, Dry_Stress, Adverse, High_Humidity and Heat_Stress.")
    P("The assignment asks for a comparative study along three axes: predictive performance under a common protocol, robustness across data partitions, and stability of explanations. "
      "The project objectives are:")
    bullets(["audit the dataset and document every data decision;", "build future-prediction targets and features that use only past and present information;",
             "compare the mandatory models and baselines under identical folds;", "measure the effect of label-generating inputs and proxy variables;",
             "report robustness, error patterns, explanation stability and limitations honestly."])
    H("2. Problem statement")
    P("<b>Main question.</b> Using sensor measurements available at time <i>t</i>, how well can a machine learning model predict the environmental condition of the same sensor at a later time?")
    P("The assignment requires secondary questions RQ1–RQ4; their wording below is ours:")
    bullets(["<b>RQ1.</b> Do learned models forecast better than simple baselines?", "<b>RQ2.</b> What is the effect of the label-generating inputs and of proxy features?",
             "<b>RQ3.</b> Do random and chronological evaluation lead to different conclusions?", "<b>RQ4.</b> Are feature-importance explanations stable?"])

    # ---------------- 3
    H("3. State of the art")
    P("Machine learning is widely used in agriculture; Liakos et al. [1] review applications in crop, livestock, water and soil management. "
      "For crop yield prediction, the systematic review of van Klompenburg et al. [2] analyses 50 studies and reports temperature, rainfall and soil type as the most used features and artificial neural networks as the most applied algorithm. "
      "For soil fertility, Sujatha and Jaidhar [3] review machine learning and deep learning approaches and note that many studies rely on costly laboratory measurements or regional satellite data. "
      "Open sensor datasets for related tasks also exist, for example the IoT soil-fertility dataset of Kashem and Shuvo [4]; it is not used here.")
    P("Two methodological points matter for this project. Data leakage, meaning the use of information that would not be available at prediction time, can make results look far better than they are [5]. "
      "For time-ordered data, the way cross-validation partitions are built affects what a score means [6]. This short review did not look systematically for results on this same dataset and forecasting task, so no numerical comparison with the literature is made.")

    # ---------------- 4-5
    H("4. Machine learning techniques")
    P("The assignment distributes the models among pairs of students; our pair number is not known, so all of the mandatory models were implemented.")
    table([["Model", "Principle", "Main settings (no tuning)"],
           ["Majority, stratified random", "Constant class; random draw with training class shares", "scikit-learn Dummy strategies"],
           ["Persistence, hour of day", "Repeat the current class; class shares per input hour", "added for forecasting"],
           ["Gaussian naive Bayes", "Class-conditional independent Gaussians", "var_smoothing 1e-9"],
           ["Decision tree", "Recursive threshold splits", "default depth, Gini"],
           ["Logistic regression", "Linear class probabilities", "L2, C=1, max_iter 1000"],
           ["KNN [7]", "Vote of the nearest training rows", "k=5, Euclidean"],
           ["SVM [8]", "Maximum-margin separation with a kernel", "RBF, C=1, sigmoid calibration"],
           ["Random forest [9], Extra Trees [10]", "Averaged randomised trees", "100 trees, sqrt features"],
           ["XGBoost [11], LightGBM [12]", "Gradient-boosted trees", "100 rounds, rate 0.1; depth 6 / 31 leaves"],
           ["MLP", "Feed-forward neural network", "(100,), ReLU, 200 iterations"],
           ["Stacking [13]", "Meta-model on base-model probabilities", "logistic, RF, KNN, NB; meta: logistic"]],
          "Models and baselines. B1–B4 are the assignment's baselines.", [4.6 * cm, 6 * cm, 5.4 * cm])
    H("5. Architecture")
    P("Figure 1 shows the pipeline. All steps that learn from data (imputation, scaling, resampling, the model itself) sit inside a scikit-learn or imbalanced-learn pipeline [14] fitted on the training rows of each fold only. "
      "Splits are saved to files and reused by every model. The random seed is 42.")
    figure(HERE / "figures/pipeline.png", "Processing and evaluation pipeline.")

    # ---------------- 6
    H("6. Dataset and features")
    H("6.1 Source and description", 2)
    P("The assignment names the Kaggle dataset <i>Precision Agriculture Monitoring Dataset</i> [15]. The file used has SHA-256 f7129d10…28beba2, 15,000 rows and 32 columns. "
      "The source page could not be opened from our environment: its license and the measurement units are <b>unverified</b> (units are read from column names). "
      "The columns are 20 candidate predictors (18 numeric, crop_type, growth_stage), 3 irrigation columns, 6 location and device columns, the sensor ID, the timestamp and the target. "
      "Readings run from 2024-01-01 00:00 to 2024-11-08 11:30 as one complete 30-minute stream over 30 sensors; for a single sensor the median gap between readings is 10.5 h and the largest is 134 h.")
    H("6.2 Data quality and preprocessing", 2)
    P(f"No missing values, duplicated rows, duplicated timestamps or values outside our assumed plausibility ranges were found. Cleaning therefore only converts types; no row is removed or altered, and the original file is kept read-only. "
      f"The classes are imbalanced (42.6% Optimal, 23.7% Dry_Stress, 22.4% Adverse, 7.3% High_Humidity, 4.0% Heat_Stress; ratio {chk['imbalance_ratio_max_over_min']:.1f}:1). "
      "Outliers were examined with IQR, z-score, Isolation Forest and LOF and kept, since extreme weather can be real. Median imputation stays in the pipeline although there is nothing to impute, so that the same code handles gaps in new data.")
    P(f"Two leakage facts were established. The irrigation columns are active exactly on the Dry_Stress rows, so they are excluded everywhere. "
      f"In addition, a threshold rule inferred on soil moisture, relative humidity and air temperature reproduces the <i>current</i> label on {100*rule['agreement']:.2f}% of development rows ({rule['exceptions']} exceptions in {rule['rows']:,}). "
      "This is a description of the data, not an official labelling rule.")
    figure(FIG / "eda/class_distribution.png", "Class distribution in the full dataset.", 11, 7)
    H("6.3 Target construction", 2)
    table([["", "T1 (primary)", "T2 (secondary)"],
           ["Definition", "Class at the next later reading of the same sensor", "Class at the same sensor's reading closest to t + 24 h, within ± 2 h"],
           ["Usable rows", "14,970 (99.8%)", "3,932 (26.2%)"],
           ["Why", "Uses nearly all rows; the natural 'next observation' question", "Fixed, practical one-day horizon"],
           ["Weakness", "Horizon differs from row to row (median 10.5 h)", "Few rows; rare classes very small"]],
          "The two forecasting targets.", [3 * cm, 6.5 * cm, 6.5 * cm])
    P("The current label cannot be the target of a forecast, and a fixed row shift would mix sensors and ignore uneven sampling; hence these two definitions. Rows with no eligible future reading are counted and left without a target. "
      "Because the label at <i>t</i> + 1 is not computed from readings at <i>t</i>, the three rule inputs are legitimate predictors for forecasting. This is our interpretation of the assignment's instruction to remove inputs from which the target is derived, so results are also reported without them.")
    H("6.4 Feature scenarios", 2)
    table([["Scenario", "Content", "Features"],
           ["A", "Label inputs + proxies + other variables", "20"], ["A_noP", "A without the four proxies", "16"],
           ["B", "A without the three label inputs", "17"], ["B_noP", "Without label inputs and without proxies", "13"]],
          "Feature scenarios. Label inputs: soil moisture, relative humidity, air temperature. Proxies: soil temperature, evapotranspiration, solar radiation, light intensity.",
          [3 * cm, 10 * cm, 3 * cm])
    P("Proxies can largely rebuild a removed label input (for example, soil temperature alone explains about 92% of the variance of air temperature), so removing only the inputs would not remove their information. The 2 × 2 design separates the two effects. "
      "The proxy list is a working choice taken from earlier analysis. Sensor ID, timestamp, coordinates, zone, device fields and irrigation columns are never predictors.")
    H("6.5 Feature engineering", 2)
    P("Optional temporal features are computed per sensor from readings at or before <i>t</i>: previous values (lags 1 and 2), 24-hour mean and standard deviation, 72-hour mean, hour of day as sine and cosine, hours since the previous reading and number of readings in 24 hours. "
      "A scenario never receives the history of a removed variable. A test confirms that deleting all later rows changes no feature. Because exploration showed little temporal dependence, these features are an experiment (C5), not the default.")

    # ---------------- 7
    H("7. Exploratory, temporal and spatial analysis")
    H("7.1 Exploratory analysis", 2)
    P("Air temperature, soil temperature, evapotranspiration, solar radiation and light intensity are strongly correlated (absolute correlation above 0.9 for several pairs). Twelve principal components are needed for 90% of the variance. "
      "For the <i>current</i> class, soil moisture separates best (Fisher ratio 1.21), while the overall silhouette is slightly negative. For the <i>future</i> class (development rows), the largest Fisher ratio is 0.001 for T1 and 0.17 for T2.")
    figure(FIG / "eda/fisher_ratios.png", "Fisher ratio of each variable for the current class and for the T1 and T2 future classes.", 14, 9)
    H("7.2 Temporal analysis", 2)
    P("The only clear temporal structure is the daily cycle: hour of day explains 95% of the variance of evapotranspiration and solar radiation, 85% of air temperature and 69% of relative humidity. Month explains less than 0.1% of any variable, and the monthly class mix shows no evidence of drift (chi-square p = 0.63). "
      "Class and hour are associated (Cramér's V 0.31). Once time-of-day means are removed, lag-1 autocorrelation is near zero and no lead or lag beyond the same time step stands out. These observations suggest that temporal validation is feasible, that lag features will add little, and that hour of day is the main source of forecasting information for T2.")
    figure(FIG / "temporal/seasonality_mesure.png", "Daily cycle of selected variables (mean and middle 50% by hour of day).", 15, 11)
    figure(FIG / "temporal/class_by_hour.png", "Class shares by hour of day.", 14, 8)
    H("7.3 Spatial analysis", 2)
    P("Each of the 30 sensors appears in all five field zones, no sensor has stable coordinates, and the median distance between two consecutive readings of one sensor is 119 km. Neither sensor ID nor zone label identifies a fixed physical place. "
      "<b>No spatial cross-validation is used and no spatial generalisation is claimed.</b> Grouped folds by sensor ID and by zone label are kept only as labelled hold-out experiments, because the workflow lists them.")
    figure(FIG / "spatial/sensor_zone_heatmap.png", "Readings per sensor and zone: every sensor reports from every zone.", 12, 9)

    # ---------------- 8
    H("8. Experimental protocol")
    table([["Part", "Input timestamps", "Rows", "T1", "T2"],
           ["Development", "2024-01-01 to before 2024-09-06", "11,952", "11,948", "3,161"],
           ["Gap", "2024-09-06 (24 h)", "48", "–", "–"],
           ["Test", "2024-09-07 to 2024-11-08 11:30", "3,000", "2,970", "760"]],
          "Chronological split: rows and rows with a usable target.", [3 * cm, 6.5 * cm, 2 * cm, 2.25 * cm, 2.25 * cm])
    P("Inside development, five expanding chronological folds give the validation scores. A training row is kept only if its target was observed before the validation or test block begins (purge by target time), because a 24-hour gap alone does not guarantee this. "
      "Supplementary schemes on development rows are stratified 10-fold × 3 (the assignment's main scheme [15]), stratified 5-fold and grouped 5-fold. Random folds mix past and future, so they are <i>not</i> evidence of forecasting ability.")
    P("<b>Selection rule</b> (written before any result): for each target, the learned model and scenario with the highest mean macro-F1 over the chronological validation folds, under the reference preprocessing C1 (median imputation; standard scaling for logistic regression, KNN, SVM, MLP and stacking). The test was scored after the choice was saved. "
      f"In total {D['n_units']} experiment units were run. Metrics: macro-F1 (main), balanced accuracy, accuracy, weighted-F1, per-class precision, recall and F1, specificity, AUC-ROC, PR-AUC, confusion matrices, time and model size.")
    table([["Official requirement (assignment / workflow)", "Our assumption or choice"],
           ["Stratified 10-fold × 3 as main scheme; macro-F1; seed 42", "Chronological results are the main evidence for forecasting; 10 × 3 reported alongside"],
           ["Remove inputs from which the target is derived", "For future targets these inputs are kept in A and removed in B"],
           ["Temporal and spatial CV only with reliable metadata", "Temporal used; spatial rejected"],
           ["Leak-free pipelines; test set isolated", "Latest 20% as test, 24 h gap, target-time purge"],
           ["Standard hyperparameters and grids listed", "Standard values only; grids not searched (planned for Part 2)"],
           ["Test evaluation placed in Part 2 by the workflow", "Run now, once, at the request of the project plan"]],
          "Official requirements and our decisions. None of our choices has been approved by the instructor.", [8 * cm, 8 * cm])

    # ---------------- 9
    H("9. Quantitative results")
    H("9.1 Chronological validation", 2)
    rows = [["Model"] + [f"T1 {s}" for s in SC] + [f"T2 {s}" for s in SC]]
    for m in BASE + MODELS:
        key = "none" if m in BASE else None
        rows.append([NAME[m]] + [f3(MC.loc[(t, key or s, m)].f1_macro_temporal) if (not key or s == "A") else "" for t in ("T1", "T2") for s in SC])
    table(rows, "Mean macro-F1 over the five chronological validation folds (baselines do not use features).", [3.6 * cm] + [1.55 * cm] * 8)
    P(f"The selection rule picks the decision tree with A_noP for T1 ({f3(s1['val_f1_macro_mean'])}) and naive Bayes with A_noP for T2 ({f3(s2['val_f1_macro_mean'])}). "
      f"Persistence, which is a baseline and therefore not eligible, is already at {f3(MC.loc[('T1','none','persistence')].f1_macro_temporal)} and {f3(MC.loc[('T2','none','persistence')].f1_macro_temporal)}.")
    H("9.2 Chronological test", 2)
    for t, k in (("T1", k1), ("T2", k2)):
        rows = [["Model", "Accuracy", "Bal. acc.", "Macro F1", "Weighted F1", "Precision", "Recall", "AUC", "PR-AUC"]]
        for m in BASE + MODELS:
            r = TEST.loc[(t, "none" if m in BASE else k[1], m)]
            rows.append([NAME[m]] + [f3(r[c]) for c in ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro", "auc_roc", "pr_auc")])
        table(rows, f"{t} test results, scenario {k[1]} (macro precision and recall). Selected model: {NAME[k[2]]}.", [3.2 * cm] + [1.6 * cm] * 8)
    P(f"The 95% interval of the selected model (resampling whole days) is {f3(b1.ci_lower)}–{f3(b1.ci_upper)} for T1 and {f3(b2.ci_lower)}–{f3(b2.ci_upper)} for T2. Its difference from stratified random is {sg(b1.delta_vs_stratified_random)} "
      f"({sg(b1.delta_vs_stratified_random_lower)} to {sg(b1.delta_vs_stratified_random_upper)}) for T1 and {sg(b2.delta_vs_stratified_random)} ({sg(b2.delta_vs_stratified_random_lower)} to {sg(b2.delta_vs_stratified_random_upper)}) for T2: both intervals include zero. "
      f"Higher T2 test scores exist (MLP with A: {f3(TEST.loc[('T2','A','mlp')].f1_macro)}), but that model was not chosen on validation and is not presented as a winner.")
    figure(FIG / "ml/confusion_matrix.png", "Confusion matrices of the two selected models on the chronological test.", 14.5, 13.5)
    H("9.3 Feature scenarios and targets", 2)
    ev = "f1_macro_temporal"
    table([["Effect of adding", "T1 mean", "T1 range", "T2 mean", "T2 range"]] + [
        [lab] + [x for t in ("T1", "T2") for x in (sg(eff.loc[(t, ev, key)]["mean"]), f"{sg(eff.loc[(t, ev, key)]['min'])} to {sg(eff.loc[(t, ev, key)]['max'])}")]
        for lab, key in [("Proxies (label inputs present)", "proxies (label inputs kept)"), ("Proxies (label inputs absent)", "proxies (label inputs removed)"),
                         ("Label inputs (proxies present)", "label inputs (proxies kept)"), ("Label inputs (proxies absent)", "label inputs (proxies removed)")]],
          "Change in chronological validation macro-F1 across the 11 models.", [5 * cm, 2 * cm, 3.5 * cm, 2 * cm, 3.5 * cm])
    P("For T1 the feature set makes no practical difference. For T2 each group helps mainly when the other is missing, which is consistent with both carrying the same information. Individual models differ: naive Bayes does clearly better without the proxies, probably because strongly correlated inputs violate its independence assumption. "
      "T2 models show some ranking ability (AUC-ROC up to about 0.70), T1 models do not (about 0.50).")
    H("9.4 Chronological against supplementary evaluation", 2)
    rows = [["Model (scenario A)", "Chrono. validation", "Chrono. test", "Strat. 5-fold", "Strat. 10×3", "Unseen sensor ID", "Unseen zone label"]]
    for t in ("T1", "T2"):
        for m in ["persistence", "hour_of_day", "tree", "knn", "rf", "xgboost", "mlp", "nb"]:
            r = MC.loc[(t, "none" if m in BASE else "A", m)]
            rows.append([f"{t} {NAME[m]}"] + [f3(r[c]) for c in ("f1_macro_temporal", "test_f1_macro", "f1_macro_stratified_5fold", "f1_macro_stratified_10fold", "f1_macro_group_sensor", "f1_macro_group_zone")])
    table(rows, "Macro-F1 under different evaluation schemes (all columns except the test use development rows).", [4.3 * cm] + [1.95 * cm] * 6)
    figure(FIG / "ml/cv_results_comparison.png", "Macro-F1 of all models under four schemes.", 16, 11)
    P("The schemes give very similar scores. With near-zero autocorrelation and no drift, random folds gain little from mixing time. This is a property of this dataset and should not be generalised.")

    # ---------------- 10
    H("10. Statistical tests")
    P("Following the assignment, scores are first averaged within each of the three repetitions of the 10-fold scheme (Table 11). With three paired values the two-sided Wilcoxon test cannot give p below 0.25, so pairwise decisions use the recommended alternative: a paired permutation test on the 30 fold scores (10,000 permutations) with Holm correction, and a practical threshold of 0.02. "
      "These tests are exploratory: folds are not independent and the scheme is random, not chronological.")
    rows = [["Model (scenario A)", "T1 mean ± sd", "T1 95% CI", "T2 mean ± sd", "T2 95% CI"]]
    for m in MODELS:
        row = [NAME[m]]
        for t in ("T1", "T2"):
            r = L1.loc[(t, "A", m)]
            row += [f"{r.f1_macro_mean:.3f} ± {r.f1_macro_std:.3f}", f"{r.f1_macro_ci_lower:.3f} to {r.f1_macro_ci_upper:.3f}"]
        rows.append(row)
    table(rows, "Macro-F1 over the three repetition means (Student t interval, 2 degrees of freedom).", [4 * cm] + [3 * cm] * 4)
    fr = D["friedman"]
    P(f"A Friedman test on these repetition scores rejects equal performance of the 11 models (T1: χ² = {fr['T1']['chi2']:.1f}, p = {fr['T1']['p']:.4f}; T2: χ² = {fr['T2']['chi2']:.1f}, p = {fr['T2']['p']:.4f}), with limited power and reliability at three repetitions. "
      "Differing models do not imply useful models, as the next table shows.")
    rows = [["Comparison (learned model against …)", "T1 better", "T1 worse", "T2 better", "T2 worse", "Tests per target"]]
    for lab, k in [("majority", "vs_majority"), ("logistic regression", "vs_logreg"), ("stratified random", "vs_stratified_random"), ("persistence", "vs_persistence"), ("another feature scenario*", "scenario")]:
        a, b = cc.loc[("T1", k)], cc.loc[("T2", k)]
        rows.append([lab, int(a.better), int(a.worse), int(b.better), int(b.worse), int(a["n"])])
    table(rows, "Number of comparisons that are both significant after Holm correction and at least 0.02 apart. *Better/worse refers to the first scenario of each pair (A vs A_noP, B vs B_noP, A vs B, A_noP vs B_noP).", [5.5 * cm] + [2.1 * cm] * 5)

    # ---------------- 11
    H("11. Ablation analysis")
    P("The assignment assigns up to two ablation factors to each pair; without a pair number we varied preprocessing factors on a subset of models instead, on validation folds only. These results did not enter the model selection.")
    rows = [["Variant (compared with)", "Models", "T1 mean change", "T2 mean change"]]
    for lab, cfg, mods in [("KNN instead of median imputation (lag features)", "C2_knn_impute", "3"), ("No scaling (standard)", "C3_no_scaling", "4"),
                           ("Robust scaling (standard)", "C3_robust", "4"), ("1–99% clipping (none)", "C4_clip", "5"), ("Lag and rolling features (none)", "C5_temporal", "5"),
                           ("Hour sine/cosine (none)", "H_hour", "5"), ("Balanced class weights (none)", "CW_balanced", "4"), ("SMOTE [16] (none)", "SMOTE", "2")]:
        rows.append([lab, mods, sg(ab.loc[(cfg, "T1")]), sg(ab.loc[(cfg, "T2")])])
    table(rows, "Mean change in chronological validation macro-F1.", [8 * cm, 2 * cm, 3 * cm, 3 * cm])
    P(f"Rebalancing gives the largest gain. For T2, random forest rises from {f3(rfw.f1_macro_reference)} to {f3(rfw.f1_macro)} with class weights. These variants were not evaluated on the test set and are candidates for Part 2. "
      "For T1, rebalancing also raises macro-F1, but balanced accuracy stays near 0.20 (chance): predictions are only spread over more classes. Hour features help T2, in line with the temporal analysis.")

    # ---------------- 12
    H("12. Error analysis")
    P(f"T1: the selected tree reaches F1 {t1.f1_Optimal:.2f} on Optimal, {t1.f1_Dry_Stress:.2f} on Dry_Stress, {t1.f1_Adverse:.2f} on Adverse, {t1.f1_High_Humidity:.2f} on High_Humidity and {t1.f1_Heat_Stress:.2f} on Heat_Stress. Every true class is spread over the predictions roughly in the same way (Figure 7), as random guessing would do.")
    rows = [["Class", "T1 precision", "T1 recall", "T1 F1", "T2 precision", "T2 recall", "T2 F1", "Test rows T1 / T2"]]
    for c in CLS:
        rows.append([c] + [f"{r[f'{m}_{c}']:.3f}" for r in (t1, t2) for m in ("precision", "recall", "f1")] + [f"{sp['targets']['T1']['test_class_counts'][c]:,} / {sp['targets']['T2']['test_class_counts'][c]}"])
    table(rows, "Per-class test performance of the selected models.", [3 * cm] + [1.7 * cm] * 6 + [2.8 * cm])
    P("T2: naive Bayes finds about half of the High_Humidity and Heat_Stress rows, at a precision near 0.2, and almost never finds Dry_Stress or Adverse. Adverse and Dry_Stress rows are mostly predicted as Optimal or High_Humidity.")
    P(f"Its probabilities are not reliable: rows predicted with confidence above 0.8 are correct less often ({conf.iloc[-1].share_correct:.0%}, {int(conf.iloc[-1]['rows'])} rows) than rows with confidence between 0.4 and 0.6 ({conf.iloc[1].share_correct:.0%}). Calibration was not studied.")
    table([["Case", "row_id", "Input time", "True", "Predicted", "Confidence"]] + [
        [e["kind"], e["row_id"], str(pd.to_datetime(e["timestamp"], unit="ms" if isinstance(e["timestamp"], int) else None))[:16], e["y_true"], e["y_pred"], f"{e['confidence']:.3f}"] for e in D["examples"]],
          "Examples of T2 test predictions, chosen by a fixed rule (highest and lowest confidence).", [3.8 * cm, 1.4 * cm, 3 * cm, 2.9 * cm, 2.9 * cm, 2 * cm])

    # ---------------- 13
    H("13. Qualitative analysis: explanations and their stability")
    P("Permutation importance (10 repeats, scored by macro-F1) was computed on each chronological validation fold for random forests (A and B) and the selected models. SHAP was not run.")
    figure(FIG / "ml/feature_importance.png", "Random forest permutation importance, top ten features. Note the much smaller scale for T1.", 14.5, 12.5)
    rows = [["Model", "Mean Spearman between folds", "Mean top-10 overlap between folds"]]
    for r in st.itertuples():
        t, s, _, m = r.model_id.split("__")
        rows.append([f"{t} {NAME[m]}, {s}", f"{r.spearman_between_folds:.2f}", f"{r.top10_overlap_between_folds:.0%}"])
    table(rows, "Stability of importance rankings. The assignment's thresholds are Spearman above 0.8 and overlap above 70%.", [7 * cm, 4.5 * cm, 4.5 * cm])
    P("<b>No explanation meets the stability thresholds.</b> For T1 the importances are indistinguishable from noise. For the T2 random forests the leading variables (evapotranspiration, solar radiation, temperatures) follow the daily cycle; this is compatible with a time-of-day signal but does not prove it, and it is not a causal statement. With only 13 to 20 features, a top-10 overlap is also high by chance.")

    # ---------------- 14-16
    H("14. Discussion")
    P(f"<b>RQ1, models against baselines.</b> Not in a useful way. On T1 the selected model equals random guessing. On T2 the selected model is close to persistence ({f3(t2.f1_macro)} against {f3(base('T2','persistence'))}) and its interval against stratified random includes zero. "
      f"Over all {D['n_learned_per_target']} learned model and scenario pairs per target, {D['above_random']['T1']} (T1) and {D['above_random']['T2']} (T2) have a test interval entirely above stratified random.")
    P("<b>RQ2, label inputs and proxies.</b> No effect on T1. A small effect on T2, where either group can replace the other.")
    P("<b>RQ3, evaluation scheme.</b> Conclusions are the same under random, grouped and chronological evaluation.")
    P("<b>RQ4, explanation stability.</b> Explanations are unstable and should not be used to draw agronomic conclusions.")
    P("<b>Trade-offs.</b> Accuracy is misleading here: always answering Optimal gives about 0.42 accuracy, more than several learned models, with macro-F1 0.12. Logistic regression, SVM and stacking do exactly this on T1. "
      "Complex models bring no benefit over simple ones, while costing more to train (Appendix B). The sensible recommendation is not to deploy any of these forecasters, and to collect data with real temporal dependence first.")
    H("15. Limitations")
    bullets(["<b>Data.</b> Little or no predictive signal for the future class. Near-independent readings around a fixed daily cycle and scattered coordinates <i>suggest</i> simulated data; this is unverified. Source license and units are unverified. Less than one year of data.",
             f"<b>Protocol.</b> No hyperparameter search, early stopping, feature selection or calibration. The test set has now been seen, so later tuning must rely on validation only. The T2 test set is small ({sp['targets']['T2']['test_class_counts']['Heat_Stress']} Heat_Stress rows). Statistical tests use random folds.",
             f"<b>Models.</b> The MLP reached its iteration limit in {D['mlp_warnings']} of {D['mlp_folds']} fold fits. Stacking uses four base models. Timings were measured with other jobs running.",
             "<b>Scope.</b> No spatial generalisation: the metadata cannot support it. The pair-specific ablation, SHAP and local-explanation aggregation required of some pairs were not done."])
    H("16. Conclusion and future work")
    P("A leak-controlled forecasting pipeline was built and applied to 11 models, 4 baselines and 4 feature scenarios. On this dataset none of the methods tried could predict the next reading's condition, and the condition about a day later could be predicted only weakly. Reporting this is more useful than the much higher scores that classifying the <i>current</i> label from its own inputs would suggest.")
    P("Future work: tune hyperparameters and rebalancing on validation folds; calibrate probabilities; add the hour of day to the default T2 features; report any new test figure as a second use of the test set; and above all obtain data with fixed sensor positions, regular per-sensor sampling and a documented labelling process.")

    # ---------------- references
    H("References")
    refs = ['K. G. Liakos, P. Busato, D. Moshou, S. Pearson, D. Bochtis, "Machine learning in agriculture: a review", Sensors 18(8), 2674, 2018. doi:10.3390/s18082674',
            'T. van Klompenburg, A. Kassahun, C. Catal, "Crop yield prediction using machine learning: a systematic literature review", Computers and Electronics in Agriculture 177, 105709, 2020.',
            'M. Sujatha, C. D. Jaidhar, "Machine learning-based approaches to enhance the soil fertility: a review", Expert Systems with Applications 240, 2024. doi:10.1016/j.eswa.2023.122557',
            'M. A. Kashem, M. H. Shuvo, "A dataset of soil fertility using IoT devices for crop recommendation in the context of Bangladesh", IEEE DataPort, 2025. doi:10.21227/kpyp-ky32',
            'S. Kaufman, S. Rosset, C. Perlich, "Leakage in data mining: formulation, detection, and avoidance", ACM Transactions on Knowledge Discovery from Data, 2012. doi:10.1145/2382577.2382579',
            'C. Bergmeir, J. M. Benítez, "On the use of cross-validation for time series predictor evaluation", Information Sciences 191, 192–213, 2012.',
            'T. Cover, P. Hart, "Nearest neighbor pattern classification", IEEE Transactions on Information Theory 13(1), 21–27, 1967.',
            'C. Cortes, V. Vapnik, "Support-vector networks", Machine Learning 20, 273–297, 1995.',
            'L. Breiman, "Random forests", Machine Learning 45, 5–32, 2001. doi:10.1023/A:1010933404324',
            'P. Geurts, D. Ernst, L. Wehenkel, "Extremely randomized trees", Machine Learning 63, 3–42, 2006.',
            'T. Chen, C. Guestrin, "XGBoost: a scalable tree boosting system", Proc. KDD, 2016. doi:10.1145/2939672.2939785',
            'G. Ke et al., "LightGBM: a highly efficient gradient boosting decision tree", Advances in Neural Information Processing Systems 30, 2017.',
            'D. H. Wolpert, "Stacked generalization", Neural Networks 5(2), 241–259, 1992.',
            'F. Pedregosa et al., "Scikit-learn: machine learning in Python", Journal of Machine Learning Research 12, 2825–2830, 2011.',
            'Course material: "Precision agriculture monitoring using machine learning models", Master 1 mini-project assignment, 2026–2027, with its Part 1 workflow and CSV schemas. Dataset link given there: kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset',
            'N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, "SMOTE: synthetic minority over-sampling technique", Journal of Artificial Intelligence Research 16, 321–357, 2002.']
    for i, r in enumerate(refs, 1):
        S.append(Paragraph(f"[{i}] {r}", ParagraphStyle("ref", parent=body, fontSize=10, leading=12.5, leftIndent=18, firstLineIndent=-18, alignment=0, spaceAfter=3)))

    # ---------------- appendices
    S.append(PageBreak())
    H("Appendix A. Reproduction")
    ver = json.loads(pd.read_csv(ROOT / "results/experiments.csv", nrows=1).library_versions[0])
    table([["Component", "Version"]] + [[k, v] for k, v in ver.items()], "Software versions.", [6 * cm, 6 * cm])
    P("Commands, from the project root with the CSV in data/raw/: <font face='Courier' size=8.5>pip install -r requirements.txt; python src/run_phase2.py; python src/run_phase3.py; python src/make_splits.py; python src/ml_run.py 2 (about 2 hours on 2 cores); python src/ml_test.py; python src/ml_report.py; python reports/final/report_data.py; python reports/final/build_report.py</font>")
    H("Appendix B. Detailed tables")
    rows = [["Model", "T1 fit (s)", "T1 predict (s)", "T1 size (MB)", "T2 fit (s)", "T2 predict (s)", "T2 size (MB)"]]
    for m in MODELS:
        rows.append([NAME[m]] + [f"{TEST.loc[k[0], k[1], m][c]:.2f}" for k in (k1, k2) for c in ("fit_time_sec", "inference_time_sec", "model_size_mb")])
    table(rows, "Cost of the final test models, scenario A_noP (rough timings).", [4 * cm] + [2 * cm] * 6)
    rows = [["Model"] + [f"T1 {s}" for s in SC] + [f"T2 {s}" for s in SC]]
    for m in MODELS:
        rows.append([NAME[m]] + [f3(TEST.loc[(t, s, m)].f1_macro) for t in ("T1", "T2") for s in SC])
    table(rows, "Test macro-F1 for every model and scenario (reported for completeness, not used for selection).", [3.6 * cm] + [1.55 * cm] * 8)
    for suffix, t in (("", "T1"), ("_T2", "T2")):
        d = pd.read_csv(ROOT / f"splits/temporal_fold_summary{suffix}.csv")
        table([["Fold", "Train end", "Validation start", "Validation end", "Train rows", "Validation rows"]] +
              [[r.fold_id, str(r.train_end)[:16], str(r.validation_start)[:16], str(r.validation_end)[:16], r.n_train, r.n_validation] for r in d.itertuples()],
              f"{t} chronological validation folds.", [1.2 * cm, 3.4 * cm, 3.4 * cm, 3.4 * cm, 2.2 * cm, 2.4 * cm])
    H("Appendix C. Additional figures")
    figure(FIG / "eda/correlation_pearson.png", "Pearson correlation between numeric variables.", 14, 12)
    figure(FIG / "temporal/acf_pacf.png", "Autocorrelation and partial autocorrelation.", 15, 17)
    for t in ("T1", "T2"):
        figure(FIG / f"ml/confusion_matrix_all_models_{t}.png", f"{t}: confusion matrices of all models, scenario {SEL[t]['scenario']}, chronological test.", 16, 14)

    doc = Doc(str(HERE / "GroupXX_Report.pdf"), pagesize=A4, title="Precision Agriculture Monitoring Using Machine Learning Models",
              author="Binôme BXX", leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.2 * cm, bottomMargin=2 * cm)
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, leftPadding=0, rightPadding=0, id="f")], onPage=footer)])
    doc.multiBuild(S)


if __name__ == "__main__":
    build()
