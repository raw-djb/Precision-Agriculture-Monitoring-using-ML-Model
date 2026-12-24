# Pipeline documentation (Phase 2)

## Run
```
pip install -r requirements.txt
python src/run_phase1_audit.py     # audit
python src/run_phase2.py           # cleaning -> targets -> features -> EDA tables -> validation
python -m pytest -q tests
```
Or run notebooks `01` to `05` in order. Settings: `config/preprocessing.json`, `config/feature_scenarios.json`, `src/config.py`. All paths are relative to the project.

## Outputs
| File | Content |
|---|---|
| `data/processed/data_clean.csv` | row_id, timestamp, target, 20 raw predictors |
| `data/processed/data_metadata.csv` | row_id, source line, sensor, zone, location, device fields, 3 irrigation columns |
| `data/processed/cleaning_decisions.csv`, `dataset_manifest.json` | rules and provenance |
| `data/processed/targets_T1.csv`, `targets_T2.csv`, `target_metadata.json` | targets and exclusion reasons |
| `data/processed/temporal_features.csv`, `temporal_feature_manifest.json`, `feature_sets.json` | engineered features and scenario lists |
| `data/processed/validation_report.json` | 52 checks |
| `results/tables/Exploratory_Data.csv` (33 columns), `Exploratory_temporal.csv` (18) | schemas of All_files_CSV p1-2 |
| `results/tables/class_distribution.csv`, `data_quality_report.csv` | workflow p1 |

## Using the data later
`pipeline.load_xy(scenario, "T1"|"T2", temporal=False|True)` returns X, y, info in time order and refuses forbidden columns.
`pipeline.build_preprocessor(columns, imputer=, scaler=, clip=)` returns an **unfitted** transformer; place it in a sklearn Pipeline so it learns from training rows only. It provides the C1-C4 options; C5 is `temporal=True`.
Before fitting on any split, purge by target time (`splits.purge`).

## Feature counts
| Scenario | Base | Engineered (optional) |
|---|---|---|
| A | 20 | 94 |
| A_noP | 16 | 74 |
| B | 17 | 79 |
| B_noP | 13 | 59 |

Engineered = lag-1, lag-2, 24 h mean and std, 72 h mean of each numeric variable in the scenario, plus hour_sin, hour_cos, hours_since_prev, n_readings_24h. Hour features are in all scenarios; they correlate with temperature, so treat them as a possible weak proxy in B and B_noP.

## Leakage controls
Irrigation columns, labels and horizon are never predictors; history stays within one sensor and at or before t; a scenario never gets history of a removed variable; removing the future changes no feature (tested at three cut points). Past readings from earlier evaluation periods are assumed available at prediction time.

## Caveats
- Exploratory tables use all rows and are descriptions only.
- In `Exploratory_Data.csv`, fields that do not apply to a column are blank. The Isolation Forest share is set by `contamination=0.01`; LOF is unreliable on heavily repeated values (noted per row). Very large VIFs come from near-exact relations (ET formula, solar/light).
- Per-node `acf_lag24` means 24 records (about 10 days), not 24 hours.
- `results.csv`, `hyperparameters.csv`, `feature_importance.csv`, `comparisons.csv` and `experiments.csv` need model runs and were not created.
