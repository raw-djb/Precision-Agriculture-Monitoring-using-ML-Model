# Machine learning experiments (Phase 4, executed 2026-12-22)

All numbers come from the saved result files. Macro-F1 is the main metric. No instructor approval exists for any design choice.

## 1. Question
Predict the `environmental_condition` (5 classes) of a **future** reading of the same sensor.
T1 = next reading (primary). T2 = about 24 h ahead (±2 h, secondary).

## 2. Data split (details: `splits/split_summary.json`, `splits/temporal_fold_summary*.csv`)
| Part | Input timestamps | Rows | T1 supervised | T2 supervised |
|---|---|---|---|---|
| Development | from 2024-01-01 to before 2024-09-06 00:00 | 11,952 | 11,948 | 3,161 |
| Gap (24 h) | 2024-09-06 00:00 to before 2024-09-07 00:00 | 48 | not used | not used |
| Test | 2024-09-07 00:00 to 2024-11-08 11:30 | 3,000 | 2,970 | 760 |

Validation = 5 expanding chronological folds inside development. A training row is used only if its target was observed before the validation (or test) block starts.
Test classes: T1 Optimal 1232, Dry 727, Adverse 673, High humidity 214, Heat 124; T2 327, 166, 168, 68, 31.

**Supplementary** (not future prediction): stratified 10×3, stratified 5-fold, GroupKFold by sensor ID and by zone label. They run on development rows only. The group folds are not spatial validation.

## 3. Features, preprocessing, models
- Scenarios: A (20), A_noP (16, no proxies), B (17, no label inputs), B_noP (13). Irrigation columns, location metadata, IDs and timestamp are never predictors.
- Reference configuration C1: median imputation; standard scaling for logistic regression, KNN, SVM, MLP and stacking. Everything is fitted on training rows only.
- Models: naive Bayes, decision tree, logistic regression, KNN, SVM, random forest, Extra Trees, XGBoost, LightGBM, MLP, stacking (logreg, RF, KNN, NB).
- Baselines: majority, stratified random, persistence (current label), hour-of-day class frequencies.
- **No hyperparameter tuning.** Standard values from the assignment table (`results/hyperparameters.csv`). Tuning is Part 2 work.
- Grid: 628 units (`config/experiments.json`).

## 4. Selection
Rule, fixed before any result: highest mean macro-F1 over the chronological validation folds among learned C1 models. Saved in `results/tables/ml/selection.json` before the test was scored. Selected: **T1 decision tree, A_noP (0.207)**; **T2 naive Bayes, A_noP (0.250)**.

## 5. Results
### 5.1 Chronological test
| | T1 macro-F1 | T2 macro-F1 |
|---|---|---|
| Majority | 0.117 | 0.120 |
| Stratified random | 0.200 | 0.219 |
| Persistence | 0.204 | 0.258 |
| Hour of day | 0.117 | 0.241 |
| Selected model (95% CI) | 0.204 (0.188-0.219) | 0.261 (0.229-0.291) |
| Selected model accuracy | 0.290 | 0.374 |
| Selected model AUC-ROC | 0.502 | 0.655 |

Intervals resample whole days. Selected minus stratified random: T1 +0.004 (-0.021 to +0.029); T2 +0.043 (-0.001 to +0.089). **Neither selected model is clearly better than the simple baselines.**

The highest T2 test values are MLP A (0.287) and MLP B (0.274). They were not selected on validation and are not reported as winners.

Only 0 of 44 T1 models and 2 of 44 T2 models have a day-bootstrap interval of the difference from stratified random entirely above zero; 0 of 44 T2 models do against hour of day. (On T1 the hour-of-day table always predicts `Optimal`, so beating it means nothing.)

### 5.2 Why accuracy is not used
Always predicting `Optimal` gives 0.415 accuracy on T1, higher than the selected tree (0.290), with macro-F1 0.117. On T1, logistic regression, SVM and stacking do exactly this.

### 5.3 Per class
T1 tree: F1 0.41 Optimal, 0.25 Dry, 0.24 Adverse, 0.06 High humidity, 0.06 Heat. These follow the class frequencies, as random guessing would.
T2 naive Bayes: 0.58, 0.08, 0.08, 0.29, 0.28. It finds about half of High humidity and Heat cases (precision about 0.2) and rarely finds Dry or Adverse.
Tables: `per_class_test.csv`, `per_class_validation.csv`. Figures: `results/figures/ml/`.

### 5.4 Feature scenarios (mean change in macro-F1 over the 11 models, chronological validation)
| Effect of adding | T1 | T2 |
|---|---|---|
| proxies, label inputs present | -0.003 | +0.007 |
| proxies, label inputs absent | -0.001 | +0.030 |
| label inputs, proxies present | -0.002 | +0.002 |
| label inputs, proxies absent | +0.001 | +0.026 |

T1: the feature set makes no difference. T2: either group helps when the other is missing. Permutation importance of the random forest points to evapotranspiration, solar radiation and temperatures, which follow the daily cycle. This fits (but does not prove) that the weak T2 signal is mostly time of day. Per-model values differ (range in `proxy_and_label_input_effects_summary.csv`): naive Bayes does much better without proxies.

### 5.5 T1 versus T2
T2 has some ranking ability (AUC-ROC up to about 0.70); T1 has none (about 0.50). T2 has about a quarter as many rows, so its estimates are less precise. See `t1_vs_t2.csv`.

### 5.6 Chronological versus random cross-validation
Scores are very close (`chronological_vs_random_cv.csv`, `cv_results_comparison.png`). Random folds do not inflate results here, which agrees with the Phase 3 finding of near-zero autocorrelation and no monthly drift. It would not necessarily hold for other data.

### 5.7 Preprocessing experiments (validation only; not part of the selection)
- KNN imputation, clipping, robust scaling: small changes. No scaling: usually worse.
- Lag/rolling features (C5): little average gain (T1 +0.003, T2 +0.006 chronological).
- Hour-of-day features: T2 +0.025 on average; T1 none.
- Class weights / SMOTE, T2: random forest macro-F1 0.200 → 0.282 (weights) or 0.276 (SMOTE). This is the largest gain found, and these variants were **not** evaluated on the test.
- Class weights / SMOTE, T1: macro-F1 rises but balanced accuracy stays about 0.20 (chance). Predictions are only spread over more classes.

### 5.8 Statistical comparisons (`results/comparisons.csv`, 432 rows)
Permutation test on the 30 stratified 10×3 fold scores, Holm correction, practical threshold 0.02. Exploratory: folds are not independent, and this is random CV, not future prediction.
T1: no learned model is relevantly better than stratified random or persistence; no scenario difference is relevant. T2: 13 of 44 are relevantly better than stratified random (11 relevantly worse); none is relevantly better than persistence.

## 6. Limitations
1. Little predictive signal for T1; only weak for T2. The data look simulated (Phase 3 observation, unverified), so no field conclusion follows.
2. No tuning, early stopping, calibration study or feature selection.
3. MLP stopped at 200 iterations in most folds (420 fold fits warned); logistic regression in 20.
4. Stacking has 4 base models (no SVM).
5. The test has now been looked at. Part 2 tuning must use validation folds only, and any new test figure must be labelled as a second use.
6. T2 test is small (31 Heat cases).
7. Group folds are not spatial validation.
8. `binome_id` is the placeholder `BXX`. In `results.csv`, `stratified_5fold` is an added `cv_scheme` value, and train-split scores are not recorded.

## 7. Reproduce
```
pip install -r requirements.txt
python src/make_splits.py
python src/ml_run.py 2      # about 2 h on 2 cores; resumes from results/ml_cache
python src/ml_test.py       # keeps an existing selection.json
python src/ml_report.py
python -m pytest -q tests
```
Seed 42, one thread per model. Refits of four sampled experiments reproduce the saved predictions. Timings were measured with other jobs running and are only rough.

## 8. Files
| What | Where |
|---|---|
| Fold metrics / summaries | `results/tables/ml/{fold_metrics,compare_cv_results}.csv` (+ .json) |
| Comparison tables | `results/tables/ml/{model_comparison,scenario_comparison_*,t1_vs_t2,proxy_and_label_input_effects*,chronological_vs_random_cv,preprocessing_experiments}.csv` |
| Test | `results/tables/ml/{test_metrics,test_bootstrap_ci,test_predictions.csv.gz}` |
| Validation predictions | `results/predictions/fold_predictions_<scheme>.csv.gz` |
| Course schema files | `results/{results,hyperparameters,feature_importance,comparisons,experiments}.csv` |
| Models | `models/` (selected model and logistic regression reference, per target) |
