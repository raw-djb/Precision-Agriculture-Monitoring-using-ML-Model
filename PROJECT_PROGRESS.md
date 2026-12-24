# PROJECT_PROGRESS.md — Precision Agriculture Monitoring Using Machine Learning Models

Master 1 Computer Science mini-project. Source of truth for continuity.
Last updated: **2026-12-22, end of Phase 5**. **Part 1 deadline: 24 December 2026** (workflow p9).

## Current phase status

| Phase (proposed plan) | Status |
|---|---|
| 0 Inspection and planning | Complete |
| 1 Dataset audit and methodology | **Complete** (real audit run at the start of Phase 2) |
| 2 Preprocessing, targets, features, Exploratory CSVs | **Complete** |
| 3 Temporal and spatial diagnostics, EDA figures | **Complete** |
| 4 Split files | **Complete** |
| 5 Pipelines, models, CV (C1-C5) | **Complete** (user's Phase 4; no tuning) |
| 6 Report, packaging | Report and slides **complete** (user's Phase 5); submission folder not built |
| Part 2 (W p9) | Not started |

Your phase prompts override this numbering.

## Phase 1 (2026-12-21)
**Completed:** ZIP inventory and review of the latest reports; audit code; scenario definitions; target rules; purge design; methodology; notebook; tests.
**Created:** `config/feature_scenarios.json`; `src/{config,data_checks,temporal,splits,features,plots,run_phase1_audit}.py`; `tests/{make_synthetic,test_phase1}.py`; `notebooks/01_dataset_audit.ipynb` (not executed on real data); `requirements.txt`; `reports/phase1_methodology.md`; `reports/progress/PHASE_1_REPORT.md`; `docs/previous/claude_output/` (copied).
**Modified:** this file; `previous_work_audit.md` and `methodology_decisions.md` (addenda).
**Commands:** `unzip`; one `curl` to Kaggle (403); `pip install nbformat nbclient ipykernel pytest ...`; `python3 -m pytest -q -p no:cacheprovider tests`; `python3 src/run_phase1_audit.py`; notebook run with nbclient on a temporary copy with made-up data.
**Test outcomes:** 9 passed; notebook ran on made-up data; runner stops without the CSV.
**Real metrics from this session:** none. Earlier-session figures are in `phase1_methodology.md` section 2 and are not reproduced.
**Warnings:** no results may be quoted as Phase 1 findings until the runner has run on the file with the recorded SHA-256. Plausibility ranges in `data_checks.py` are assumptions.

## Completed tasks (Phase 0)
- Read the assignment, workflow and CSV-schema PDFs; rendered the unclear pages.
- Built the requirements matrix, previous-work audit and methodology decisions.
- Created the project structure.

## Files
**Created:** `PROJECT_PROGRESS.md`, `reports/requirements_matrix.md`, `reports/previous_work_audit.md`, `reports/methodology_decisions.md`, `reports/progress/PHASE_0_REPORT.md`, `.gitkeep` files.
**Copied unchanged:** `docs/requirements/` (3 PDFs, master instructions), `docs/previous/PROJECT_PROGRESS_2026-12-19.md`.
**Modified:** none. **Reused:** findings from the old progress file, as unverified hypotheses.

## Commands executed
- `ls -laR`, `find` for `*.zip` / `*.csv` (no ZIP, no CSV among uploads)
- `pdfinfo`, `pdftotext -layout`, `pdfimages -list`, `sha256sum` on the uploads
- `pdftoppm` on schema p5 and assignment p6-7
- `python3 -I find.py` (scratch script) to locate citation pages
- `mkdir`, `cp`, `touch`, `chmod` to build this folder
- One WebFetch of the Kaggle link (refused: not on the session allowlist) and one web search (page not found)

## Tests and outcomes
No code exists yet, so no code tests. Checks: page citations located by script; all 5 source copies (3 PDFs, instructions, old progress) match their uploads by SHA-256; requirements matrix has 55 unique IDs.

## Important results and metrics
No metrics were computed. Data facts are inherited claims; see `reports/previous_work_audit.md` section 2.
Expected raw file hash: `f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2` (15,000 × 32).

## Methodological decisions
Full table: `reports/methodology_decisions.md`. In short: future prediction (T1, T2); stratified 10×3 reported as mandatory main scheme, chronological results as forecasting evidence; scenarios A/A_noP/B/B_noP; irrigation excluded; purge by target time; no spatial claim; seed 42; `source_file_line = row_id + 2`. No instructor approval exists for any of them.

## Phase 2 (2026-12-21)
**Completed:** real Phase 1 audit; cleaning; T1/T2; temporal features; scenario sets; preprocessor; Exploratory CSVs; validation; notebooks.
**Created:** `config/preprocessing.json`; `src/{preprocess,make_targets,temporal_features,pipeline,exploratory,validate,run_phase2}.py`; `tests/test_phase2.py`; `notebooks/02-05`; `data/raw/` CSV (copy, read-only); `data/processed/*`; `results/tables/*`, `results/tables/phase1/*`, `results/figures/phase1/*`; `reports/pipeline_documentation.md`; `reports/progress/PHASE_2_REPORT.md`; `README.md`.
**Modified:** `src/config.py`, `requirements.txt`, `phase1_methodology.md`, `PHASE_1_REPORT.md`, this file.
**Commands:** `python3 src/run_phase1_audit.py`; `pip install statsmodels`; `python3 src/run_phase2.py` (repeated); `python3 -m pytest -q -p no:cacheprovider tests`; `python3 src/validate.py`; notebooks 01-05 with nbclient.
**Tests:** 36 passed; 52 validation checks, 0 failed; repeat run identical; 1,200 hand-recomputed values, 0 mismatches.
**Results:** T1 14,970 usable; T2 3,932; persistence near chance for T1 (0.302 vs 0.296), slightly above for T2 (0.350 vs 0.294), development rows; per-sensor lag-1 autocorrelation near zero; no monthly class drift (p = 0.63). No model metrics exist.
**Decisions (assumptions):** cleaning changes types only; T2 kept as secondary; lags 1,2; windows 24 h and 72 h; engineered block optional (C5); median imputation default, no scaling or clipping by default; outliers kept.

## Phase 3 (2026-12-22)
**Completed:** general, temporal and spatial EDA; T1/T2 distribution; spatial decision; notebooks.
**Created:** `src/{plot_style,analysis_data,eda_general,eda_temporal,eda_spatial,run_phase3}.py`; `tests/test_phase3.py`; `notebooks/06-08`; `results/figures/{eda,temporal,spatial}/` (29); `results/tables/eda/`; `reports/eda_analysis.md`, `reports/spatial_group_decision.md`, `reports/progress/PHASE_3_REPORT.md`.
**Modified:** `src/plots.py` (axis labels; Phase 1 figures regenerated); this file; `methodology_decisions.md`. Data files unchanged.
**Commands:** `python3 src/run_phase3.py`; `python3 src/run_phase1_audit.py`; notebooks 06-08 with nbclient; `python3 -m pytest -q -p no:cacheprovider tests`; `python3 src/validate.py`.
**Tests:** 41 passed; 52 validation checks, 0 failed; figures reviewed visually.
**Results:** daily cycle is the only clear temporal structure; no monthly drift (p=0.63); class depends on hour (V=0.31); T1 future class nearly unrelated to current readings (max Fisher 0.001); T2 weakly related (0.17) through time of day; no sensor differences; spatial metadata unusable. No model metrics exist.
**Decisions (assumptions):** hour-of-day baseline; lags stay optional; no spatial validation claim.

## Phase 4 (2026-12-22)
**Completed:** split files; 11 models and 4 baselines on T1/T2, four scenarios, five validation schemes, preprocessing experiments (628 units); frozen selection; chronological test; comparison tables, figures, schema CSVs, saved models, notebook, documentation.
**Created:** `config/experiments.json`; `src/{make_splits,ml_models,ml_run,ml_test,ml_report}.py`; `tests/test_phase4.py`; `notebooks/09_ml_experiments.ipynb`; `splits/*`; `models/` (4); `results/{results,hyperparameters,feature_importance,comparisons,experiments}.csv`; `results/{tables/ml,figures/ml,predictions,ml_cache}/`; `reports/ml_experiments.md`; `reports/progress/PHASE_4_REPORT.md`.
**Modified:** `requirements.txt`, `README.md`, `methodology_decisions.md`, this file. **Reused:** processed data, targets, feature sets, preprocessor and boundaries from Phases 1-3 (unchanged).
**Commands:** `pip install xgboost lightgbm imbalanced-learn`; `python3 src/make_splits.py`; `python3 src/ml_run.py 2`; `python3 src/ml_test.py`; `python3 src/ml_report.py` (then `comparisons()` rerun alone); `python3 -m pytest -q -p no:cacheprovider tests`; `python3 src/validate.py`; notebook 09 with nbclient.
**Tests:** 62 passed (after fixing a bug in the new group-fold test); 52 validation checks, 0 failed; refits identical.
**Results (test macro-F1):** T1 selected tree/A_noP 0.204, stratified random 0.200, persistence 0.204. T2 selected naive Bayes/A_noP 0.261, persistence 0.258, hour of day 0.241. Scenarios do not matter for T1; small effects for T2. Random and chronological CV agree. Class weights/SMOTE raise T2 validation macro-F1 (RF 0.200 to 0.28), not tested on the test set.
**Decisions (assumptions):** selection = best chronological-validation macro-F1 among learned C1 models; no tuning; test used once; test intervals by day bootstrap.
**Warnings:** MLP often hits max_iter; `binome_id` = BXX; the test set has been consulted.

## Phase 5 (2026-12-22)
**Completed:** final report (PDF, 22 pages), presentation (14 slides, PPTX and PDF), sources, consistency check.
**Created:** `reports/final/`; `presentation/`; `results/tables/report/`; `reports/progress/PHASE_5_REPORT.md`.
**Modified:** this file, `requirements.txt`, `README.md`. **Reused:** all saved Phase 1-4 results and figures; no model refitted, selection and test results unchanged.
**Commands:** `python3 reports/final/report_data.py`; `python3 reports/final/build_report.py`; `node presentation/build_slides.js presentation/apply_theme.js`; pptx `validate.py`; LibreOffice PDF export; `python3 reports/final/verify_consistency.py`; `pytest`; `src/validate.py`.
**Tests:** consistency 139 checks, 0 failed; 62 tests passed; 52 validation checks, 0 failed.
**Results added:** importance rankings unstable (between-fold Spearman -0.16 to 0.46); Friedman rejects equal models on 10x3 repetition scores (limited power); T2 naive Bayes probabilities unreliable.
**Decisions (assumptions):** 15 official sections used; our own wording for RQ1-RQ4; placeholders for names and pair number.
**Warnings:** 6 classic references not re-checked online; slides not opened in PowerPoint.

## Unresolved issues and warnings
1. Pair number unknown (assigned models, `binome_id`).
2. Assignment p16 lists a presentation on 22 December 2026: confirm.
3. Kaggle license and units unverified.
4. Open: reference scenario (A recommended by report 08), test fraction (20% assumed).
5. PDF conflicts: CV scheme, spatial CV, `Exploratory_temporal.csv` name, PM2.5 wording, hyperparameter table, final-part year.
6. Model-output CSV schemas: files now produced (Phase 4); `binome_id` placeholder to replace.
7. No useful T1 signal and only weak T2 signal: the report must say so.

## Tasks not completed (needed for 24 December)
Submission folder (W p8 layout); student name/pair fields; Git repository (A p15). Optional/Part 2: tuning, calibration, feature selection.

(The "Files", "Commands", "Tests" and "Tasks not completed" notes above under Phase 0 describe the state at that time.)

## Project structure
```
precision_agriculture/
├── README.md  PROJECT_PROGRESS.md  requirements.txt
├── config/{feature_scenarios,preprocessing}.json
├── data/raw/ (original)  data/processed/ (clean, metadata, targets, features, manifests)
├── src/  tests/  notebooks/01-09
├── splits/  models/  presentation/  reports/final/
├── results/*.csv  results/{tables,figures,predictions,ml_cache}/
├── reports/ (matrix, audits, decisions, methodology, pipeline docs, progress/)
└── docs/requirements/  docs/previous/
```
Final layout (W p8): `GroupXX_Data_Analysis/{README.md, requirements.txt, Report/, Presentation/, Source_Code/, Data/, Results/{Figures,Tables}}`.

## NEXT SESSION / CONTINUATION INSTRUCTIONS
1. Read this file, `reports/progress/PHASE_5_REPORT.md`.
2. After any result change, run in order: `reports/final/report_data.py`, `build_report.py`, `node presentation/build_slides.js presentation/apply_theme.js`, `verify_consistency.py`. Re-read the hand-written sentences too.
3. Next: fill names and pair number, build the `GroupXX_Data_Analysis/` submission folder (W p8), deadline 24 December.
4. Do not choose anything from test results. Never claim instructor approval or report unexecuted results.

## History (preserved from earlier sessions)
2026-12-19, tasks 1-4: audit, decision table, clarification, methodology review. Full original text: `docs/previous/PROJECT_PROGRESS_2026-12-19.md` (tasks 1-2 were documented after the fact).

## Completion pass (2026-12-23): missing files added, nothing executed
**Completed:** inventory of the received ZIP (77 files); creation of the files that code, README and progress notes refer to but that were absent; Windows README.
**Created:** `config/{feature_scenarios,preprocessing,experiments}.json` (reconstructed, see `MISSING_FILES_REPORT.md` section 4); `tests/{conftest,test_phase1,test_phase2,test_phase3,test_phase4}.py`; `notebooks/01-09` (no outputs); `package.json`; `requirements-notebooks.txt`; `.gitignore`; empty folders with `.gitkeep`; `data/raw/PUT_DATASET_HERE.txt`; `docs/*/PLACE_*.txt`; `MISSING_FILES_REPORT.md`.
**Modified:** `README.md` (rewritten, original notes kept in section 11); this file (this section only).
**Not run:** no script, notebook, test, training or build. The dataset is not in the ZIP. New code and config are untested.
**Known differences to earlier sessions:** `experiments.json` gives 608 units (documented: 628); column order and two statistical settings (`lof_neighbors`, `ljung_box_lag`) are guesses. After the first full run, execute `python reports/final/verify_consistency.py` and compare with the earlier results.
**Next:** put the dataset in `data/raw/`, follow README sections 2-5, check section 9, then fill names/pair number and build the submission folder.
