# Exploratory and temporal analysis (Phase 3, 2026-12-22)

All numbers come from `src/run_phase3.py` on the original file (SHA-256 `f7129d10…`). Figures: `results/figures/{eda,temporal,spatial}/`. Tables: `results/tables/eda/`.

## 1. Findings
| Topic | Result | Evidence |
|---|---|---|
| Structure | 15,000 rows; 18 numeric + 2 categorical predictors; no missing values | `numeric_summary.csv` |
| Classes | 42.6 / 23.7 / 22.4 / 7.3 / 4.0 %; ratio 10.6:1 | `eda/class_distribution.png` |
| Outliers | IQR flags 14.6% of rainfall (zero-heavy); flagged values kept | `outlier_shares.png` |
| Correlation | \|r\|>0.9 among air/soil temperature, evapotranspiration, solar, light | `high_correlation_pairs.csv` |
| Separability (current) | soil moisture best (Fisher 1.21); silhouette overall -0.05 | `fisher_ratios.csv` |
| Separability (future) | T1: max Fisher 0.001; T2: max 0.17 (development rows) | same |
| PCA | 12 components for 90% variance | `pca_explained_variance.csv` |
| Sensors | no variable differs after Bonferroni; sensor × class p=0.67 | `sensor_differences_tests.csv` |
| Time axis | complete 30-min merged stream; per sensor median 10.5 h, max 134 h | `timestamp_checks.csv` |
| Daily cycle | hour explains 95% of ET and solar, 85% air temp, 79% soil temp, 69% humidity | `cycle_strength.csv` |
| Months | month explains <0.1% of any variable; class vs month p=0.63 | `target_drift_mesure.png` |
| Hour vs class | Cramér's V 0.31 | `class_by_hour.png` |
| Dependence | lag-1 near zero for all variables once time-of-day means are removed | `temporal_tests.csv` |
| Lead-lag | after removing time of day, only same-time relations (\|r\|≤0.02 at other lags) | `lead_lag_analysis.csv` |
| Trends | 27/540 raw p<0.05; 0 after FDR | `sensor_trends.csv` |
| T1 / T2 | 14,970 / 3,932 usable | `target_distribution.csv` |
| Spatial | every sensor in all 5 zones; no stable coordinates | `spatial_group_decision.md` |

## 2. Interpretation
- **T1:** the next reading's time is unknown at prediction time and its class barely depends on the current one. Expect results near simple baselines.
- **T2:** the target is about 24 h after the input, so hour of day carries information. Add an hour-of-day baseline (training rows only) and compare models against it, not only against the majority class.
- **Lag features:** little support; keep them as the C5 experiment, not the default.
- **Validation:** temporal validation is feasible and necessary (assignment 5.2 decision gate).
- **Data origin:** near-independent readings around a fixed daily cycle and coordinates scattered at random suggest simulated data. This is an observation, not a verified fact.

These are expectations from descriptive analysis. No model has been trained.

## 3. Method notes and limits
- General EDA uses all rows; do not use it to select features (workflow p1). Future-target separability and transition tables use development rows. Test class counts are shown for reporting only.
- ACF/PACF, ADF, KPSS and Ljung-Box run on the merged stream, where neighbouring rows are different sensors. KPSS p-values are capped at 0.1.
- Removing the hour-of-day mean is a diagnostic computed on all rows, not a model feature.
- Units are read from column names; the source does not document them.
- UMAP was not run (PCA and t-SNE cover the requirement "PCA/t-SNE/UMAP").
- Less than one year of data: no yearly seasonality.
- `Exploratory_temporal.csv` follows the All_files schema; test statistics not in that schema are in `temporal_tests.csv`, and timestamp checks in `timestamp_checks.csv`.
