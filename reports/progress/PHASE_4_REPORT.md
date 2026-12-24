# Phase 4 report: machine learning experiments (2026-12-22)

**Status: complete.**

## Done
- Split files for T1 and T2 (`splits/`).
- 628 validation units executed (11 models, 4 baselines, 4 scenarios, 5 schemes, preprocessing experiments).
- Selection frozen from chronological validation, then one test evaluation of C1 models and baselines.
- Tables, figures, course schema CSVs, saved models, notebook 09 (executed; reads saved results and refits one experiment).

## Checks actually run
- `python -m pytest -q tests`: 62 passed (first run: 4 failures in the new group-fold test, a test bug looking for `field_zone` in the wrong table; fixed).
- `python src/validate.py`: 52 checks, 0 failed.
- Refit of saved experiments gives identical predictions.
- Raw CSV SHA-256 unchanged (f7129d10...beba2).

## Main results
Selected T1: tree, A_noP, test macro-F1 0.204 (stratified random 0.200, persistence 0.204).
Selected T2: naive Bayes, A_noP, test macro-F1 0.261 (persistence 0.258, hour of day 0.241).
No learned model is shown to beat the simple baselines in a way that would justify using it. Full analysis: `reports/ml_experiments.md`.

## Changes made after first results
- Added comparisons against stratified random and persistence (majority and logistic regression alone are weak references). Selection rule and test results unchanged.
- `comparisons.csv` moved to `results/`.

## Not done
Hyperparameter tuning, calibration, feature selection, report, presentation, submission folder. Pair number unknown.
