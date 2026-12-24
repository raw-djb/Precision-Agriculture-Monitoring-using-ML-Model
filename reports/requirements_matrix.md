# Requirements and decisions matrix (Phase 0, 2026-12-21)

**Sources** (page = physical PDF page)
- **A** = `Updated_Precision_Agriculture_Monitoring_mini_project.pdf` (17 p.), the assignment
- **W** = `Detailled_workfolw_Part1_Mini_project.pdf` (9 p.), the Part 1 workflow
- **S** = `All_files_CSV.pdf` (5 p.; p.5 is blank), the CSV schemas
- **M** = master instructions; **P** = previous `PROJECT_PROGRESS.md` (2026-12-19)

**Priority:** A, W and S override M's working decisions and all previous reports.
**Previous status:** "Not started" means P records no such file. "Claimed" means P reports it but it could not be inspected.

## 1. Scope, dataset, target

| ID | Requirement | Source | Previous status | Conflict | Final interpretation | Planned implementation |
|---|---|---|---|---|---|---|
| R01 | Multi-class classification of environmental stress states | A p2 | Target chosen provisionally | M asks for future prediction | Target column `environmental_condition`; the label to predict is its future value (T1) | Forecast-style classification; see D01 |
| R02 | Dataset: Kaggle `colabsss/precision-agriculture-monitoring-dataset` | A p1 | P says source "unverified" | P missed or lacked this URL | Source is stated by the assignment; page content and license still unverified (fetch failed) | Record URL; student records license from the page |
| R03 | Document source, license, units, missing values, duplicates | A p1 | Missing/duplicates claimed | None | Mandatory | `data_quality_report.csv`, data dictionary |
| R04 | Check class distribution and independence of observations | A p1 | Claimed | None | Mandatory | `class_distribution.csv`; autocorrelation and label persistence |
| R05 | Remove any input from which the target is derived | A p1; W p1 | Rule inferred, nothing removed | M keeps scenario A (with those inputs) | For future prediction, readings at time t do not define the label at t+1, so they are legitimate predictors. Irrigation columns excluded anyway | Scenarios A, A_noP, B, B_noP (D03) |
| R06 | Spatial/temporal CV removed if metadata absent or unreliable | A p1, p5, p7 | Spatial judged unreliable (claimed) | W p5 lists GroupKFold by sensor and zone | No spatial generalisation claim. Run group hold-outs only as labelled experiments (D08) | `spatial_group_decision.md` |
| R07 | Preserve original; permanent `row_id` | W p1, p8 | Hash recorded; no `row_id` file | None | `row_id` zero-based, `source_file_line = row_id + 2` (M) | Phase 1; verify SHA-256 |

## 2. Data preparation outputs (W p1)

| ID | Output | Required content | Previous | Planned |
|---|---|---|---|---|
| R08 | `data_clean.csv` | row_id, timestamp, target, retained raw predictors; no imputation, scaling, learned clipping, selection, resampling | Not started | Phase 1 |
| R09 | `data_metadata.csv` | row_id, sensor_node_id, field_zone, latitude, longitude, audit columns | Not started | Phase 1, includes irrigation columns |
| R10 | `cleaning_decisions.csv` | column/row rule, action, reason, evidence, fixed or learned | Not started | Phase 1 |
| R11 | `dataset_manifest.json` | filename/version, row count, columns, target, row_id definition, timestamp frequency, script version | Not started | Phase 1 |
| R12 | `Exploratory_Data.csv` | Numeric descriptive statistics; full schema S p1 (IQR, z, Isolation Forest, LOF, correlation, VIF, target association) | Not started | Phase 2 |
| R13 | `class_distribution.csv` | count and % per class | Not started | Phase 1 |
| R14 | `data_quality_report.csv` | missing, duplicates, dtypes, invalid values, timestamp checks | Not started | Phase 1 |

## 3. EDA and temporal/spatial analysis

| ID | Requirement | Source | Previous | Conflict / note | Planned |
|---|---|---|---|---|---|
| R15 | Univariate stats incl. skewness, kurtosis; histograms, boxplots, barplots | A p2; W p1 | Not saved | None | Phase 2 |
| R16 | Outliers: IQR, z-score, Isolation Forest, LOF | A p2; S p1 | Not started | Diagnostic only, no removal | Phase 2 |
| R17 | Duplicates on all columns and key variables | A p2; S p1 | Claimed none | Key = timestamp, node, zone | Phase 1 |
| R18 | Pearson/Spearman, \|r\|>0.9, VIF, PCA/t-SNE/UMAP; Fisher ratio, silhouette, overlap | A p2-3 | Not started | None | Phase 2 |
| R19 | Timestamp checks, 30-min verification, no artificial rows | A p3; W p1 | Claimed regular globally | A p4 allows regularising "if necessary"; not necessary for the global stream | Phase 3; `timestamp_checks.png` |
| R20 | ACF, PACF, Ljung-Box, ADF (KPSS), seasonality, monthly drift | A p3; W p2 | Not started | None | `acf_pacf.png`, `seasonality_mesure.png`, `target_drift_mesure.png`, `date_per_hour.png` |
| R21 | `Exploratory_temporal.csv` | S p1-2; W p1-2 | Not started | **One filename, three contents** (timestamp checks, tests, per-node schema) | Use S schema for this name; put timestamp checks in `timestamp_checks.csv` (D10) |
| R22 | Lead-lag within ±6 h, future lags flagged | A p3; W p2 | Not started | None | `lead_lag_analysis.csv`, `lead_lag_plot.png` |
| R23 | Spatial diagnostics and sensor/zone cross-tab | W p2 | Claimed (30 sensors, each in 5 zones) | Must be reproduced | `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv`, `spatial_group_decision.md` |

## 4. Splits and validation

| ID | Requirement | Source | Conflict / note | Final interpretation | Planned |
|---|---|---|---|---|---|
| R24 | Chronological final test, 24 h gap, locked until the end | W p2-3; A p5 | None | Later period is the test set | `dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json` (D05) |
| R25 | Stratified 10-fold × 3 on development data is the **main scheme (mandatory)** | A p5, p12 | **M says chronological is primary** | A wins: 10×3 is reported as the mandatory main scheme. Chronological results are the evidence for the future-prediction claim (D02) | `splits_stratified.csv/.json`, `stratified_class_counts.csv`, `stratified_cv_config.json` |
| R26 | StratifiedKFold 5 folds | W p5 | W p3 says 10×3 "if following the diagram" | Run both; 5-fold for the Step 11 comparison | Extra split file and `cv_scheme=stratified_5fold` |
| R27 | TimeSeriesSplit, 5 folds, gap 48 | W p3, p5 | A 48-row gap may not cover the T1/T2 horizon | 48 rows is the minimum; also purge training rows whose target time reaches the validation period (D05) | `splits_temporal.csv/.json`, `temporal_fold_summary.csv`, `temporal_class_counts.csv`, `temporal_cv_config.json` |
| R28 | GroupKFold 5 folds by `sensor_node_id` and by `field_zone` | W p3, p5 | A p1 (R06); W p3 forbids fabricated groups | Labelled "unseen sensor ID" / "unseen zone label" only | `splits_spatial.csv/.json`, `spatial_cv_config.json` |
| R29 | Same saved folds for all models and configurations | A p5; W p6 | None | Mandatory | Load folds from disk |

## 5. Preprocessing, modelling, evaluation

| ID | Requirement | Source | Conflict / note | Final interpretation / plan |
|---|---|---|---|---|
| R30 | All learned steps inside sklearn/imblearn Pipeline, fit on train fold only | A p3; W p4 | None | Mandatory; tested by leakage checks |
| R31 | Imputation (median/KNN/mode) | A p3; W p6 (C2) | No missing values (claimed); M forbids injected missingness | Keep imputer in pipeline; report C2 as having no effect or not applicable |
| R32 | One-hot for < 10 categories | A p3-4 | None | Apply to retained categoricals |
| R33 | Scaling only for scale-sensitive models; none/Standard/Robust | A p4; W p6 | None | C3 |
| R34 | Feature selection only inside CV | A p4 | A_noP/B_noP proxy lists were chosen on all rows | Re-derive proxy flags on development data only (D03) |
| R35 | Rebalancing when imbalance > 1:3 and affects metrics | A p4 | Claimed ratio about 10.6:1 | Compare no weighting, class weights, train-only resampling |
| R36 | Outlier treatment compared, not automatic removal | A p4; W p6 | W text says PM2.5 (copy-paste error, W p5, p6) | C4; read PM2.5 as this project's variables |
| R37 | Per-sensor lags/rolling from past only; `hour_sin/cos`; lag-1, lag-2 (A lists more) | A p4-5; W p4 | A p5 suggests "time since irrigation" | No irrigation-derived features (label proxy). C5; `temporal_features.py/.csv`, `temporal_feature_manifest.json` |
| R38 | Mandatory models: Dummy, LogReg, SVM, RF, boosting, Extra Trees, MLP, Stacking, KNN, Naive Bayes, LightGBM; baselines B1-B4 | A p2, p13 | W p5-7 says "assigned" models; assignment is split across 15 pairs (A p11-12) | **Pair number unknown.** Default: all 11 (D09) |
| R39 | Standard hyperparameters and grids; macro-F1 selection | A p5-7 | Table on A p6-7 is **misaligned** (e.g. RF rows printed under XGBoost, LightGBM rows under Naive Bayes) | Read by parameter meaning; record each value used |
| R40 | Metrics: accuracy, macro-F1, weighted-F1, balanced accuracy, per-class P/R/F1, confusion matrix, AUC-ROC, PR-AUC, times, model size | A p8; W p6-7 | None | All logged; calibration optional (A p8), not planned, listed as limitation |
| R41 | `fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv`, `confusion_matrix.png`, `cv_results_comparison.png` | W p7 | None | Part 1 |
| R42 | Preprocessing configurations C1-C5, one change at a time | W p5-6 | None | E1-E5 |
| R43 | Leakage checks (row identity, overlaps, ordering, group isolation, fit-on-train) | W p8 | None | Automated tests |

## 6. Standard logs and Part 2

| ID | Requirement | Source | Note | Planned |
|---|---|---|---|---|
| R44 | `results.csv`, `hyperparameters.csv`, `feature_importance.csv`, `comparisons.csv`, `experiments.csv` with exact columns; UTF-8, comma, decimal point; `results/BXX-YY/` | S p2-4; A p5, p16 | `binome_id` unknown (placeholder `BXX`) | Schema validator |
| R45 | Ablation: max 2 factors per model | A p13-14 | Part 2 per W p9 | Later |
| R46 | Statistics on repetition scores; Wilcoxon, Holm, permutation; Δ ≥ 0.02 | A p9-10 | Centralised to pair 15 (A p7, p11); only 3 repetitions, limited power | Later |
| R47 | Permutation importance (≥10 repeats), SHAP on 1-2 models, stability ρ>0.8, top-10 >70% | A p7-8 | SHAP conditional | Later |
| R48 | Training-size curves | A p7 | Pairs 11-12 only | Only if assigned |

## 7. Submission and deadlines

| ID | Requirement | Source | Conflict / note | Interpretation |
|---|---|---|---|---|
| R49 | Folder `GroupXX_Data_Analysis/` (README, requirements.txt, Report, Presentation, Source_Code, Data, Results) | W p8-9 | W's content list uses `src/`, `report/`; A p15 wants `src/` and a Git repo | Follow W's tree at packaging time (D11) |
| R50 | Report in English, PDF, 10-15 pages, 15 set sections | A p15 | W p8 also mentions DOCX if requested | Final deliverable |
| R51 | 15-minute presentation, PPTX/PDF | A p16; W p9 | Absence = 0/20 (A p16) | Final deliverable |
| R52 | Versions pinned; `random_state=42` | A p10-11, p15 | None | `requirements.txt` |
| R53 | **Part 1 due 24 December 2026** | W p9 | 3 days from today | Controls priorities |
| R54 | Final part (A-E) due "14 Janvier 2026" | W p9 | Year is impossible; read as 2027 | Confirm |
| R55 | Presentation dates: 10 Nov, 8 Dec, **22 Dec 2026** | A p16 | Differs from W p9's schedule; 22 Dec is tomorrow | **Student must confirm whether a presentation is due** |
