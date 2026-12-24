# Phase 1 methodology: future-prediction design (2026-12-21)

No instructor approval. "Implemented" means coded, tested and, since Phase 2, run on the real dataset.

## 1. Targets (implemented in `src/temporal.py`)
| | T1 (primary) | T2 (secondary) |
|---|---|---|
| Definition | class at the next strictly later reading of the same sensor | class at the same sensor's reading closest to t+24 h, within ±2 h |
| Horizon | varies per row | 22-26 h |
| Equal distance to t+24 h | not applicable | earlier reading |
| No candidate | `no_later_reading` | `series_ended` or `no_reading_in_window` |
| Same sensor and time, different labels | `ambiguous_label`, not used | same |
| Same sensor and time, same label | lowest `row_id` represents it | same |

Rows without a target are counted, never filled. Targets live in a separate table, so they cannot enter the feature matrix through a scenario list. The horizon (`horizon_h`) is for reporting by bucket only, never a predictor. A row at the same timestamp is never "the future".

## 2. Feasibility (measured 2026-12-21 on the original file)
| Measure | T1 | T2 |
|---|---|---|
| Usable rows of 15,000 | 14,970 (99.8%) | 3,932 (26.2%) |
| Median horizon (h) | 10.5 | 24.0 |
| Development / test supervised rows (preview) | 11,948 / 2,970 | 3,161 / 760 |
| Rarest class in test | 124 | 31 |
| Persistence on development (chance) | 0.302 (0.296) | 0.350 (0.294) |

**Decision (assumption):** T1 primary; T2 kept as secondary. Every temporal fold has all five classes, but the smallest validation class has only 16 rows in T2, so its per-class scores will be very uncertain.

## 3. Feature scenarios (`config/feature_scenarios.json`)
L3 = label inputs, P4 = proxies, R13 = the rest. A = L3+P4+R13 (20); A_noP = L3+R13 (16); B = P4+R13 (17); B_noP = R13 (13). No count was changed. The column lists come from reports 04 and 08; presence in the real file is checked at run time.

## 4. Leakage
| Risk | Control |
|---|---|
| Irrigation columns encode Dry_Stress | excluded from all scenarios and from lags |
| Label inputs L3 | legitimate at time t for a later label (interpretation; a strict reading of A p1 would remove them), so report B too |
| Proxies of L3 | compare with and without; evidence recomputed on development rows |
| Future measurements, next-reading time | past-only features; horizon excluded |
| Current class as a feature | off; used only as a persistence baseline |
| Target seen across a split boundary | purge by target time |
| Learned preprocessing | fit on training rows only (Phase 5) |

The inferred threshold rule is re-checked on development rows as a description only. It is not the official labelling method.

## 5. Evaluation design (preview only; no split files yet)
1. Final test: latest 20% of rows by time (assumption). Preceded by a 24 h gap.
2. Training rows are kept only if their target time is earlier than the next block's start.
3. Inside development: 5 expanding folds cut on distinct timestamps, same gap and purge.
4. Supplementary: stratified 10-fold × 3 (the assignment's mandatory main scheme, A p5) and stratified 5-fold (W p5), development rows only; sensor-ID and zone GroupKFold as labelled experiments.

**Limits of random CV here:** neighbouring times and the same sensor sit on both sides; a training row can come from after the validation row; a validation target can be the label of a training row's own reading. These scores are reference values, not evidence of forecasting ability. **No spatial generalisation is claimed.**

## 6. Per-sensor temporal features (design; built in a later phase)
Sort by sensor, time, row_id. Use readings at or before t of the same sensor only: previous values (lag-1, lag-2), hours since the previous reading, time-based rolling windows, hour sin/cos. No backward fill, centred windows or interpolation. Missing history stays missing and is imputed inside the training fold. Acceptance test: deleting all later rows must not change any feature.
