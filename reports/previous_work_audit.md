# Previous work audit (Phase 0, 2026-12-21)

## 1. What was actually available

| Item | Status |
|---|---|
| Assignment, workflow and CSV-schema PDFs | Received and read in full |
| Previous `PROJECT_PROGRESS.md` (2026-12-19) | Received; copy in `docs/previous/` |
| Master instructions | Received; copy in `docs/requirements/` |
| `claude output.zip` | **Not received** |
| `precision_agriculture_dataset.csv` | **Not received** |
| `reports/01`-`04`, `scripts/`, `reports/audit_artifacts/` named in the progress file | **Not received** |

No ZIP structure can be listed, and no previous script, report or JSON file was inspected. Nothing about their contents or correctness is asserted here. The latest methodology report according to the progress file is `reports/04_methodology_review.md`; reports 03-04 prevail over 01-02 (stated there).

## 2. Claims in the progress file (none re-verified, because the dataset is absent)

| Claim | Reuse | Phase 1 check |
|---|---|---|
| 15,000 × 32; SHA-256 `f7129d10…28beba2` | Use as integrity target | Hash and shape |
| 5 classes: Optimal 42.55%, Dry_Stress 23.71%, Adverse 22.41%, High_Humidity 7.29%, Heat_Stress 4.03% | Provisional | Recount |
| No missing values or duplicates; 30-min global stream; per-sensor median gap ≈10.5 h | Provisional | Recompute |
| 30 sensors, each in all 5 zones; coordinates unstable | Provisional | Cross-tab |
| `irrigation_status = On` ⇔ `Dry_Stress` | Basis for exclusion | Cross-tab all three irrigation columns |
| Threshold rule on moisture, humidity, air temperature reproduces 14,997/15,000 labels (14,991 natural comparators) | Descriptive finding only; chosen on all rows, undocumented | Re-run from a saved script |
| `evapotranspiration_mm` exact function of four columns; other proxies | Hypotheses | Re-test on development data only |
| Random Forest macro-F1 ≈0.998 and ≈0.463 | **Do not use**: the progress file says the code was not saved or re-run | Re-measure |

## 3. Completed, incomplete, duplicated, questionable

- **Completed (claimed):** four audit tasks and their reports.
- **Incomplete:** all preprocessing, `row_id` file, clean data, metadata, manifests, quality report, splits, models.
- **Duplicated / superseded:** reports 01-02 (retroactive) are superseded by 03-04.
- **Needs correction:**
  1. Source marked "unverified" although the assignment gives a Kaggle link (A p1). The license is still unverified.
  2. Task definition listed as pending; M now sets future prediction (T1, T2).
  3. CV conflict recorded only as 5 vs 10 folds. The larger conflict is M's "chronological primary" against A p5's mandatory stratified 10×3.
  4. Sensor GroupKFold is mentioned, but W p5 also requires GroupKFold by `field_zone`.
  5. Proxy lists were derived from all 15,000 rows, including future test rows.
  6. The old "I APPROVE PREPROCESSING" gate is superseded by M rule 12; the current gate is your phase prompt.

## 4. Reuse, correct, missing

- **Reuse:** dataset hash, findings as hypotheses, leakage concern, irrigation exclusion, per-sensor lag rule, no spatial claim, no artificial imputation.
- **Correct:** the six items above.
- **Missing:** everything in matrix rows R08-R44, plus report and presentation.
- **Feature lists:** M gives only sizes (A 20, A_noP 16, B 17, B_noP 13). The sizes fit this reading: B = A minus the three label inputs; `_noP` = minus four proxies (evapotranspiration, soil temperature, solar radiation, light intensity, the old "B2" set). This is an **inference**. The exact lists are in the missing report 04.

## 5. Addendum (Phase 1, 2026-12-21): the ZIP arrived
19 files, in `docs/previous/claude_output/`. It has no CSV. This replaces the "not received" rows in section 1 for the ZIP and reports.
- **Latest methodology:** report 08 (supersedes 07). Its progress file is newer than the one first uploaded.
- **Read:** progress file and report 08 in full; report 04 in part; parts of report 03 and of the audit_02 script and output; review_08 script and output. **Not reviewed:** reports 01, 02, 06, 07 and the other scripts and tables.
- **Confirmed:** the Phase 0 inference about the A/A_noP/B/B_noP contents matches report 08.
- **Reused:** column lists, row_id rule, target options, purge rule, rule comparators, 33/18-column schemas (checked against the schema text).
- **Corrected:** report 08 recommends A as reference; still your choice. Earlier proxy and rule evidence used all rows; the new code uses development rows.
- **Scripts not re-run** (no CSV).
