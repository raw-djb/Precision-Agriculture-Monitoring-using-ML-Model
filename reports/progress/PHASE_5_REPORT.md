# Phase 5 report: final report and presentation (2026-12-22)

**Status: complete, except personal fields that only the student can fill.**

## Deliverables
| Item | File |
|---|---|
| Report (PDF, 22 pages; about 14 of main text) | `reports/final/GroupXX_Report.pdf` |
| Report source | `reports/final/{report_data,build_report,verify_consistency}.py` |
| Presentation (14 slides, speaker notes) | `presentation/GroupXX_Presentation.pptx` (+ exported `.pdf`) |
| Presentation source | `presentation/build_slides.js`, `apply_theme.js` |
| Numbers used | `results/tables/report/` |

The report follows the 15 sections of the assignment (A p15) and includes the items of the Phase 5 request.

## New analysis in this phase (from saved outputs; no model refitted)
Repetition-level mean, sd and 95% CI; Friedman test; stability of permutation importance; T2 confidence bands and examples; slide confusion figure. The selection and test results are unchanged.

## Checks actually run
- `verify_consistency.py`: 139 checks, 0 failed. A deliberately altered copy reported 30 failures, so the check can fail. It covers the PDF test tables, the slide scenario table and main chart, decimals on slides, selected prose numbers and the spatial wording. It does not check every sentence or every PDF table.
- Report pages and slides reviewed visually; wording reviewed by the author (no independent reviewer).
- PPTX package validation passed. Not opened in Microsoft PowerPoint.
- `pytest`: 62 passed; `validate.py`: 52 checks, 0 failed; raw CSV hash unchanged.

## References
Web-checked: Liakos 2018, Sujatha and Jaidhar 2024, Kashem and Shuvo 2025, Kaufman 2012 (DOI link), Bergmeir and Benítez 2012, van Klompenburg 2020, Chawla 2002 (search links). Breiman and Chen DOIs are from the assignment. The other classic references (Cover, Cortes, Geurts, Ke, Wolpert, Pedregosa) are from background knowledge, **not** re-checked online.

## Student must do
1. Fill: university, department, names, instructor, pair number (title page, slide 1, `BXX` in CSVs and file names).
2. Read the report and be able to defend it; check the 6 unverified references.
3. Confirm the assignment's 22 December presentation date (A p16).
4. Rehearse: 14 slides for 15 minutes.

## Not done
Tuning, calibration, SHAP, training-size curves, pair-specific ablation; submission folder in the W p8 layout; Git repository (A p15).
