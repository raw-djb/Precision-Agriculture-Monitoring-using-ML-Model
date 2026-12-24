# Methodology decisions (Phase 0, 2026-12-21)

None of these has instructor approval. Status: **REQUIRED** (stated in the PDFs), **WORKING** (from your master instructions), **ASSUMPTION** (chosen here, change freely).

| ID | Decision | Status | Justification |
|---|---|---|---|
| D01 | Primary task: predict `environmental_condition` of the next reading of the same sensor (T1). Secondary: reading about 24 h later (±2 h), T2, only if coverage is adequate | WORKING | Master instructions. A p2 says "classification"; W p2 and p5 allow a future objective |
| D02 | Report stratified 10-fold × 3 as the mandatory main scheme (A p5) and chronological results as the evidence for future prediction. Never present random-CV scores as forecasting performance (W p3) | ASSUMPTION | Original PDFs outrank "chronological primary". This changes your working decision: please note it |
| D03 | Keep scenarios A, A_noP, B, B_noP. Fix exact column lists in Phase 1, with proxy evidence recomputed on development rows only | WORKING + ASSUMPTION | Shows the effect of label inputs and proxies. A p4 forbids selection on the complete data |
| D04 | Exclude the three irrigation columns from predictors (including lags); keep them in metadata | WORKING | P reports irrigation status equals the Dry_Stress label |
| D05 | Chronological test is the latest block (proposed 20%), then a 24 h gap. In every chronological split, drop training rows whose **target timestamp** reaches the next block | ASSUMPTION (size), REQUIRED (gap, W p2) | T2 can reach 26 h ahead and T1 gaps vary per sensor, so a 48-row gap alone may let training labels overlap validation |
| D06 | Build targets per sensor, sorted by time. Rows with no valid future reading are excluded from that target and counted. The horizon length is kept for audit, not as a predictor | ASSUMPTION | The time of the next reading may not be known when predicting |
| D07 | Current readings, current label and past values of the same sensor may be predictors for T1/T2 only where the scenario allows them. Add a persistence baseline (next = current class). Current label as a feature is **off** by default | ASSUMPTION | The current label is built from the label inputs, so it would undo scenario B. Persistence is the honest bar to beat |
| D08 | Run GroupKFold by sensor ID and by zone as labelled hold-out experiments. No spatial generalisation claim | ASSUMPTION | Reconciles W p5 with A p1 and W p3 |
| D09 | Until your pair number is known, plan all 11 mandatory models and B1-B4 | ASSUMPTION | Covers any assignment; narrow later |
| D10 | `Exploratory_temporal.csv` follows the S schema; timestamp checks go to `timestamp_checks.csv`. `acf_lag24` means 24 records, and per-sensor records are irregular, so this is noted in each row | ASSUMPTION | Resolves the filename clash (W p1-2) |
| D11 | Work in the layout in `PROJECT_PROGRESS.md`; assemble `GroupXX_Data_Analysis/` (W p8) at packaging | ASSUMPTION | Keeps scripts runnable with relative paths |
| D12 | Seed 42 for everything; repetition seeds for 10×3 derive from it via `RepeatedStratifiedKFold(random_state=42)` | REQUIRED / WORKING | A p10-11, p15 |
| D13 | Fit all learned steps on training rows only; test set used once | REQUIRED | A p3, p5; W p4, p8 |
| D14 | Code and report in English | REQUIRED for report (A p15) | |

## Open questions (none blocks Phase 1 except 1)

1. **Dataset CSV:** please attach it. Phase 1 cannot run without it.
2. `claude output.zip`: attach if available, especially `reports/04_methodology_review.md` (exact feature lists).
3. Your pair (binôme) number: sets assigned models, `binome_id` and report scope.
4. Is there a presentation on 22 December (A p16)?
5. Kaggle page: what license and units does it show?

## Phase 1 updates (2026-12-21)
- D05: test fraction 20% coded as `TEST_FRACTION`; gap 24 h plus target-time purge.
- D06: tie, duplicate and missing-target rules fixed (`phase1_methodology.md` section 1).
- D03: column lists now confirmed against reports 04/08.
- Still open: T2 go/no-go, reference scenario (A recommended by report 08), test fraction, pair number.

## Phase 3 updates (2026-12-22)
- D15 (assumption): add an hour-of-day baseline, fitted on training rows, for T2 (and report it for T1).
- D08 applied: no spatial GroupKFold as spatial evidence; see `spatial_group_decision.md`.
- Lag features remain optional (C5): Phase 3 found little support for them.

## Addendum: Phase 4 (2026-12-22, assumptions, not instructor-approved)
| Decision | Reason |
|---|---|
| Selection by mean chronological-validation macro-F1, learned C1 models only | fixed in `config/experiments.json` before results |
| No hyperparameter tuning; standard table values | workflow p9 puts tuning in Part 2 |
| Chronological test scored once | requested in the Phase 4 instructions, although workflow p9 places test evaluation in Part 2 |
| SVM probabilities by sigmoid calibration inside training rows | needed for AUC/PR-AUC |
| Stacking with logreg, RF, KNN, NB | run time; SVM left out |
| Day-block bootstrap for test intervals | rows of one day are related |
| Extra baseline comparisons added after first results | majority and logreg are too weak as references |
