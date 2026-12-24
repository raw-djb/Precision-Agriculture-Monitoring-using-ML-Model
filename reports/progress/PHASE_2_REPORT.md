# Phase 2 report: preprocessing and feature engineering (2026-12-21)

**Status: complete for the requested scope. No model experiments.**

## Done
Cleaning (type conversion only), T1/T2 targets, past-only features, four scenarios, train-only preprocessor, both Exploratory CSVs, validation, notebooks 02-05, documentation.

## Results
- `data_clean.csv`: 15,000 rows, no row removed or changed.
- T1: 14,970 usable (30 `no_later_reading`). T2: 3,932 (10,991 `no_reading_in_window`, 77 `series_ended`).
- Within a sensor, lag-1 autocorrelation is near zero (median across sensors: at most about 0.05 for any variable). Lag features may add little; test this, do not assume it.
- The merged stream shows strong daily cycles (air temperature lag-1 autocorrelation 0.84). Time of day matters for some variables.
- Class mix by month: no evidence of drift (chi-square p = 0.63). This differs from report 08's expectation of monthly drift.

## Tests and checks
- `python3 -m pytest -q tests`: **36 passed**.
- `src/validate.py`: **52 checks, 0 failed**.
- Two full runs gave identical CSV/JSON hashes.
- 1,200 feature values (300 rows) recomputed independently: 0 mismatches.
- Notebooks 01-05 executed on the real data; figures viewed.

## Not done (needed for 24 December)
Split files (dev/gap/test, stratified, temporal, group); spatial diagnostics and decision; ACF/PACF, seasonality, drift, hour and lead-lag plots and `lead_lag_analysis.csv`; timestamp check plot/CSV; histograms, boxplots, PCA/t-SNE, class separability; model comparison (Step 11); report and presentation.
