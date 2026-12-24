// Build GroupXX_Presentation.pptx from the same numbers as the report.
//   python reports/final/report_data.py && node presentation/build_slides.js [apply_theme.js]
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(ROOT, "results/tables/report/report_data.json")));
const fig = (p) => path.join(ROOT, "results/figures", p);
const test = (t, s, m) => D.test.find((r) => r.target === t && r.scenario === s && r.model === m);
const boot = (t, s, m) => D.boot.find((r) => r.target === t && r.scenario === s && r.model === m);
const mc = (t, s, m) => D.model_comparison.find((r) => r.target === t && r.scenario === s && r.model === m);
const f3 = (x) => x.toFixed(3);
const s1 = D.selection.T1, s2 = D.selection.T2;
const NAME = { nb: "Naive Bayes", tree: "Decision tree" };

const THEME = { name: "Field", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1C2B22", lt1: "FFFFFF", dk2: "14432F", lt2: "EDF3EE", accent1: "14432F", accent2: "5B8C5A",
    accent3: "C9822B", accent4: "7A6F9B", accent5: "3C7A89", accent6: "A23E48", hlink: "14432F", folHlink: "14432F" } };
const H = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITLE", background: { color: H.dk2 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.7, w: 11.5, h: 2.0, fontSize: 40, bold: true, color: C.background1, align: "left", valign: "bottom" }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 4.1, w: 11.5, h: 1.8, fontSize: 18, color: C.background2, align: "left", valign: "top" }, text: "" } }] });
pres.defineSlideMaster({ title: "CONTENT", background: { color: H.lt1 }, slideNumber: { x: 12.4, y: 6.95, fontSize: 11, color: "6B7A70" }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 30, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } }] });

function slide(title, notes, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
function text(s, t, x, y, w, h, o = {}) {
  s.addText(t, Object.assign({ x, y, w, h, isTextBox: true, fontSize: 16, color: C.text1, valign: "top", margin: 0 }, o));
}
function bullets(s, items, x, y, w, h, size = 17) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, isTextBox: true, fontSize: size, color: C.text1, valign: "top", paraSpaceAfter: 10, margin: 0 });
}
function card(s, x, y, w, h, head, bodyText, size = 15) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.08, objectName: "card " + head });
  text(s, head, x + 0.25, y + 0.2, w - 0.5, 0.45, { fontSize: 20, bold: true, color: C.text2 });
  text(s, bodyText, x + 0.25, y + 0.8, w - 0.5, h - 0.95, { fontSize: size });
}
function table(s, rows, x, y, w, colW, size = 14) {
  const data = rows.map((r, i) => r.map((c, j) => ({ text: String(c), options: {
    bold: i === 0, color: i === 0 ? C.background1 : C.text1, fill: { color: i === 0 ? C.accent1 : (i % 2 ? C.background1 : C.background2) },
    align: j ? "center" : "left" } })));
  s.addTable(data, { x, y, w, colW, fontSize: size, border: { pt: 0.5, color: "C9D5CC" }, rowH: 0.36, valign: "middle" });
}
const chartStyle = () => ({ catAxisLabelFontSize: 13, valAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelColor: "333333", valAxisLabelColor: "333333", valGridLine: { color: "DDDDDD", size: 0.5 }, catGridLine: { style: "none" } });

["Context", "Method", "Results", "Conclusion"].forEach((t) => pres.addSection({ title: t }));

// 1
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Context" });
s.addText("Precision agriculture monitoring using machine learning models", { placeholder: "title" });
s.addText("Can we predict the future condition of a sensor node?\nMaster 1 Computer Science mini-project, Part 1\n[Student name(s)] · Binôme BXX · December 2026", { placeholder: "body" });
s.addNotes("Introduce yourselves. The question is forecasting, not describing the present. State early that the answer is mostly negative and that the talk shows why we trust it.");

// 2
s = slide("Problem and motivation", "A warning is useful before the problem occurs. Classifying the present from its own inputs would give high scores and be of little use.", "Context");
card(s, 0.6, 1.6, 3.9, 3.6, "Context", "Sensors measure soil and weather. A model can turn the readings into one of five conditions: Optimal, Dry_Stress, Adverse, High_Humidity, Heat_Stress.", 17);
card(s, 4.7, 1.6, 3.9, 3.6, "Our question", "Using only what is known at time t, what will the condition of the same sensor be at a later reading?", 17);
card(s, 8.8, 1.6, 3.9, 3.6, "Why not the present", `An inferred threshold rule on three inputs already reproduces ${(100 * D.label_rule.agreement).toFixed(2)}% of current labels (development rows). Predicting the present would mostly relearn that rule.`, 17);
text(s, "Secondary questions: better than simple baselines? effect of proxy and label inputs? random vs chronological evaluation? stable explanations?", 0.6, 5.6, 12.1, 0.8, { fontSize: 17, italic: true, color: C.accent1 });

// 3
s = slide("Dataset", "Source and license could not be verified online. No missing values or duplicates. Irrigation columns are excluded because they are active exactly on Dry_Stress rows.", "Context");
bullets(s, ["15,000 readings, 32 columns, 30 sensors", "2024-01-01 to 2024-11-08, one reading every 30 min across all sensors", "Per sensor: median gap 10.5 h", "No missing values or duplicates", "3 irrigation columns excluded (leakage)", "Source license and units unverified"], 0.6, 1.6, 5.4, 4.8);
const share = [42.6, 23.7, 22.4, 7.3, 4.0];
s.addChart(pres.ChartType.bar, [{ name: "Share of rows (%)", labels: ["Optimal", "Dry stress", "Adverse", "High humidity", "Heat stress"], values: share }],
  Object.assign({ x: 6.3, y: 1.5, w: 6.4, h: 4.9, chartColors: [H.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 13, dataLabelFontFace: "+mn-lt", showTitle: true, title: "Class share (%), imbalance 10.6 : 1", titleFontSize: 14, titleFontFace: "+mn-lt", showLegend: false }, chartStyle()));

// 4
s = slide("Future-prediction approach: two targets", "T1 uses nearly every row but the horizon varies. T2 has a fixed one-day horizon but keeps only about a quarter of the rows. Sorting and matching are done per sensor.", "Method");
card(s, 0.6, 1.6, 5.95, 3.3, "T1 · next reading (primary)", "Class at the next later reading of the same sensor.\n\n14,970 usable rows (99.8%).\nHorizon varies, median 10.5 h.", 18);
card(s, 6.75, 1.6, 5.95, 3.3, "T2 · about 24 h ahead (secondary)", "Class at the same sensor's reading closest to t + 24 h, within ± 2 h.\n\n3,932 usable rows (26.2%).\nRare classes become very small.", 18);
bullets(s, ["Features use readings at or before t only", "A training row is kept only if its target was observed before the next block starts"], 0.6, 5.3, 12.1, 1.3);

// 5
s = slide("Methodology: a leak-controlled pipeline", "Everything that learns is fitted on training rows only, inside one pipeline. Splits are saved and reused. The selection rule was written before any result.", "Method");
["Clean\ntype conversion only", "Build targets\nand past-only features", "Split by time\ngap and purge", "Fit pipeline\non training rows", "Select on validation\nthen test once"].forEach((t, i) => {
  s.addShape(pres.ShapeType.roundRect, { x: 0.6 + i * 2.48, y: 2.0, w: 2.15, h: 1.5, fill: { color: C.background2 }, line: { color: C.accent2, width: 1 }, rectRadius: 0.08, objectName: "step " + (i + 1) });
  text(s, t, 0.68 + i * 2.48, 2.0, 1.99, 1.5, { fontSize: 15, align: "center", valign: "middle" });
  if (i < 4) s.addShape(pres.ShapeType.rightArrow, { x: 2.8 + i * 2.48, y: 2.62, w: 0.23, h: 0.26, fill: { color: C.accent2 }, line: { type: "none" }, objectName: "arrow " + (i + 1) });
});
bullets(s, ["Median imputation; standard scaling only for scale-sensitive models", "Seed 42; same saved folds for every model", "Main metric macro-F1, because accuracy hides the rare classes"], 0.6, 4.3, 12.1, 2.2);

// 6
s = slide("Four feature scenarios", "Removing only the three label inputs is not enough: proxies can rebuild them. The two-by-two design separates the effects. The proxy list is our working choice.", "Method");
table(s, [["", "With proxies", "Without proxies"], ["With label inputs", "A (20 features)", "A_noP (16)"], ["Without label inputs", "B (17)", "B_noP (13)"]], 1.6, 1.7, 10.1, [3.7, 3.2, 3.2], 20);
card(s, 0.6, 3.8, 5.95, 2.5, "Label inputs", "Soil moisture, relative humidity, air temperature. Legitimate at time t for a later label, but tested both ways.", 17);
card(s, 6.75, 3.8, 5.95, 2.5, "Proxies", "Soil temperature, evapotranspiration, solar radiation, light intensity. They carry much of the same information.", 17);

// 7
s = slide("Experimental setup", "Chronological results are the evidence for forecasting. Random folds are the assignment's main scheme and are reported as supplementary. No tuning was done.", "Method");
table(s, [["Part", "Dates (2024)", "T1 rows", "T2 rows"], ["Development (5 folds)", "01-01 to 09-05", "11,948", "3,161"], ["Gap (24 h)", "09-06", "–", "–"], ["Test (used once)", "09-07 to 11-08", "2,970", "760"]], 0.6, 1.6, 7.4, [2.6, 2.2, 1.3, 1.3], 15);
card(s, 8.3, 1.6, 4.4, 4.7, "Compared", "11 models: naive Bayes, decision tree, logistic regression, KNN, SVM, random forest, Extra Trees, XGBoost, LightGBM, MLP, stacking.\n\n4 baselines: majority, stratified random, persistence, hour of day.", 16);
bullets(s, ["Supplementary: stratified 10×3 and 5-fold; unseen sensor ID and zone label", `${D.n_units} experiment units run`, "Standard hyperparameters, no search"], 0.6, 3.6, 7.4, 2.7);

// 8
s = slide("Time of day is the only clear structure", "No monthly drift, near-zero autocorrelation once the daily cycle is removed. The future class is almost unrelated to current readings for T1. No spatial validation: every sensor appears in all five zones and coordinates are not stable.", "Results");
s.addImage({ path: fig("temporal/class_by_hour.png"), x: 0.6, y: 1.55, w: 8.2, h: 8.2 * imgRatio(fig("temporal/class_by_hour.png")), altText: "Class shares by hour of day" });
bullets(s, ["Class mix changes with the hour (Cramér's V 0.31)", "No monthly drift (p = 0.63)", "Best separation of the future class: 0.001 (T1), 0.17 (T2), Fisher ratio", "Spatial metadata unusable: no spatial claim"], 9.2, 1.7, 3.5, 4.8, 16);

// 9
s = slide("Main result: close to simple baselines", "The selected models were fixed on validation before the test. T1 equals random guessing. T2 is level with persistence; its difference from stratified random includes zero.", "Results");
const cats = ["Majority", "Stratified random", "Persistence", "Hour of day", "Selected model"];
s.addChart(pres.ChartType.bar, ["T1", "T2"].map((t) => ({ name: t === "T1" ? `T1 (${NAME[s1.model]})` : `T2 (${NAME[s2.model]})`, labels: cats,
  values: ["majority", "stratified_random", "persistence", "hour_of_day"].map((m) => +f3(test(t, "none", m).f1_macro)).concat(+f3(test(t, D.selection[t].scenario, D.selection[t].model).f1_macro)) })),
  Object.assign({ x: 0.6, y: 1.45, w: 8.6, h: 5.2, chartColors: [H.accent2, H.accent3], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt", showLegend: true, legendPos: "t", legendFontSize: 13, legendFontFace: "+mn-lt", showTitle: true, title: "Chronological test, macro-F1", titleFontSize: 14, titleFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 0.3 }, chartStyle()));
const b1 = boot("T1", s1.scenario, s1.model), b2 = boot("T2", s2.scenario, s2.model);
card(s, 9.5, 1.6, 3.2, 4.9, "95% interval", `Selected T1:\n${f3(b1.ci_lower)} to ${f3(b1.ci_upper)}\n\nSelected T2:\n${f3(b2.ci_lower)} to ${f3(b2.ci_upper)}\n\nBoth use scenario ${s1.scenario}. Neither is clearly above random guessing by class share.`, 16);

// 10
s = slide("Where the errors are", "T1 spreads each true class the same way, like random guessing. T2 naive Bayes finds about half of High humidity and Heat cases but with precision near 0.2, and misses Dry stress and Adverse.", "Results");
const cm = path.join(__dirname, "figures/confusion_selected.png");
s.addImage({ path: cm, x: 0.5, y: 1.55, w: 8.6, h: 8.6 * imgRatio(cm), altText: "Row-normalised confusion matrices of the two selected models" });
const x0 = 9.4;
const t1 = test("T1", s1.scenario, s1.model);
bullets(s, ["T1: predictions do not depend on the true class", `T2: about half of High humidity and Heat_Stress found, precision near 0.2`, "T2: Dry_Stress and Adverse almost never found",
  `Accuracy misleads: always "Optimal" scores ${f3(test("T1", "none", "majority").accuracy)} on T1, the selected tree ${f3(t1.accuracy)}`], x0, 1.7, 12.7 - x0, 4.8);

// 11
s = slide("Feature scenarios and models", "Validation values only; the test is not used to compare. For T1 the scenario does not matter. For T2 either proxies or label inputs help when the other group is absent.", "Results");
const models = [["nb", "Naive Bayes"], ["tree", "Decision tree"], ["knn", "KNN"], ["logreg", "Logistic regression"], ["rf", "Random forest"], ["xgboost", "XGBoost"], ["lightgbm", "LightGBM"], ["mlp", "MLP"]];
const rows = [["Validation macro-F1", "T1 A", "T1 A_noP", "T1 B", "T1 B_noP", "T2 A", "T2 A_noP", "T2 B", "T2 B_noP"]];
models.forEach(([m, n]) => rows.push([n].concat(["T1", "T2"].flatMap((t) => ["A", "A_noP", "B", "B_noP"].map((sc) => f3(mc(t, sc, m).f1_macro_temporal))))));
table(s, rows, 0.6, 1.5, 12.1, [2.5].concat(Array(8).fill(1.2)), 14);
text(s, "SVM, stacking and Extra Trees are in the report. T1: feature set makes no practical difference. T2: small effects, the two groups largely replace each other.", 0.6, 5.3, 12.1, 0.9, { fontSize: 16, italic: true, color: C.accent1 });

// 12
s = slide("Robustness and explanations", "Random and chronological scores agree because there is no time dependence here. Explanations are not stable: rankings change between folds. Class weighting is a candidate for Part 2 and was not run on the test.", "Results");
const sch = [["Macro-F1 (scenario A)", "Chrono. validation", "Chrono. test", "Random 10×3"]];
[["T1", "tree", "T1 tree"], ["T1", "mlp", "T1 MLP"], ["T2", "tree", "T2 tree"], ["T2", "mlp", "T2 MLP"]].forEach(([t, m, n]) => { const r = mc(t, "A", m); sch.push([n, f3(r.f1_macro_temporal), f3(r.test_f1_macro), f3(r.f1_macro_stratified_10fold)]); });
table(s, sch, 0.6, 1.6, 7.0, [2.5, 1.5, 1.5, 1.5], 14);
const sp = D.stability.map((r) => r.spearman_between_folds), ov = D.stability.map((r) => r.top10_overlap_between_folds);
card(s, 8.0, 1.6, 4.7, 4.7, "Explanations are unstable", `Permutation importance across folds:\nrank correlation ${Math.min(...sp).toFixed(2)} to ${Math.max(...sp).toFixed(2)} (needed > 0.8)\ntop-10 overlap ${Math.round(100 * Math.min(...ov))}% to ${Math.round(100 * Math.max(...ov))}% (needed > 70%)\n\nNo agronomic conclusion should be drawn from them.`, 17);
const rf = D.preprocessing.find((r) => r.target === "T2" && r.model === "rf" && r.config === "CW_balanced" && r.scheme === "temporal");
bullets(s, ["Random folds do not inflate scores on this data", `Lead for Part 2: class weights raise T2 random forest validation macro-F1 from ${f3(rf.f1_macro_reference)} to ${f3(rf.f1_macro)}`], 0.6, 4.0, 7.0, 2.3, 16);

// 13
s = slide("Limitations", "Be direct about these. The simulated-data remark is an observation, not a verified fact.", "Conclusion");
card(s, 0.6, 1.6, 3.9, 4.7, "Data", "Little or no signal for the future class.\n\nReadings look simulated (unverified).\n\nLicense and units unverified.\n\nLess than one year.", 17);
card(s, 4.7, 1.6, 3.9, 4.7, "Protocol", "No tuning, calibration or feature selection.\n\nTest set already seen once.\n\nSmall T2 test (31 Heat_Stress rows).\n\nStatistical tests use random folds.", 17);
card(s, 8.8, 1.6, 3.9, 4.7, "Scope", "No spatial generalisation.\n\nSHAP not run.\n\nMLP often hit its iteration limit.\n\nPair-specific ablation not assigned.", 17);

// 14
s = slide("Conclusion", "Close with the message: a careful protocol shows that the data does not support forecasting. Then invite questions.", "Conclusion");
bullets(s, ["Next reading (T1): not predictable by any method tried", "About 24 h ahead (T2): weak signal, apparently time of day; not clearly better than simple baselines", "Feature scenarios: no effect on T1, small on T2", "Do not deploy these forecasters"], 0.6, 1.6, 7.3, 4.6, 20);
card(s, 8.3, 1.6, 4.4, 4.6, "Next steps", "Tune and rebalance on validation folds.\n\nCalibrate probabilities.\n\nCollect data with fixed sensor positions, regular sampling and a documented labelling process.", 18);

function imgRatio(p) { const b = fs.readFileSync(p); return b.readUInt32BE(20) / b.readUInt32BE(16); }

(async () => {
  const out = path.join(__dirname, "GroupXX_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  const tool = process.argv[2];
  if (tool) await require(path.resolve(tool)).applyTheme(out, THEME);
  console.log("written", out, tool ? "(theme applied)" : "(default theme colours)");
})();
