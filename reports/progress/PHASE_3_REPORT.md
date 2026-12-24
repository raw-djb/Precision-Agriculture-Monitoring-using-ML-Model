# Phase 3 report: EDA and temporal analysis (2026-12-22)

**Status: complete for the requested scope.**

## Done
General, temporal and spatial analysis; 29 figures; summary CSV/JSON; spatial decision; notebooks 06-08 (executed, no errors); `reports/eda_analysis.md`.

## Main results
See `reports/eda_analysis.md`. In short: the only clear temporal structure is the daily cycle; T1 looks very hard; T2 is partly a time-of-day problem; spatial metadata cannot support spatial validation.

## Checks
- 41 tests passed; 52 Phase 2 validation checks, 0 failed.
- Figures reviewed by eye; fixed overlapping labels, unreadable heatmap numbers, a "p = 0" title and near-zero lead-lag rows described as "strongest".

## Not done (needed for 24 December)
Split files (dev/gap/test, stratified, temporal, conditional group splits); model comparison (workflow Step 11); report; presentation; submission folder.
