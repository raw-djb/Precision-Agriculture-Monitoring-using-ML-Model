# MISSING_FILES_REPORT.md

Date: 2026-12-23. Task: complete the missing files of the binôme ZIP `precision_agriculture_phase5_sources.zip`.

## Status statement
- **Nothing was executed or tested.** No project script, notebook, test, training, installation or build was run. I only listed, unzipped, read and copied files, and used one small text substitution to correct two lines inside new test files.
- **The original dataset is NOT included** and no substitute dataset was created. `data/raw/` contains only `PUT_DATASET_HERE.txt`.
- All new code and configuration was written by reading the existing sources. It is untested and may contain errors.

## 1. What the ZIP contained (77 files, all preserved unchanged)
README, PROJECT_PROGRESS, requirements.txt, 25 modules in `src/` (+ their `__pycache__`), 14 report/progress Markdown files, `reports/final/` (PDF report, 3 build scripts, 1 figure), `presentation/` (PPTX, PDF, 2 JS scripts, 1 figure), 7 files in `results/tables/report/`.

## 2. Created files (new)
| File | Why it was needed |
|---|---|
| `config/feature_scenarios.json` | read by `src/config.py` (`load_scenarios`), used by 8 modules. **Reconstructed.** |
| `config/preprocessing.json` | read by `src/config.py` (`preprocessing_config`). **Reconstructed.** |
| `config/experiments.json` | read by `ml_run.py`, `ml_test.py`, `ml_report.py`. **Partly reconstructed.** |
| `tests/conftest.py`, `tests/test_phase1.py` ... `test_phase4.py` | `pytest` commands in README/PROGRESS/reports refer to `tests/`; the folder was absent. |
| `notebooks/01_dataset_audit.ipynb` ... `09_ml_experiments.ipynb` | notebooks named in README/PROGRESS were absent. Written without outputs (never executed). |
| `package.json` | `presentation/build_slides.js` requires `pptxgenjs`; no dependency file existed. |
| `requirements-notebooks.txt` | `jupyterlab` is needed to open the notebooks; not in `requirements.txt` (left unchanged). |
| `.gitignore` | keeps caches, virtual environment and `ml_cache` out of Git. |
| Folders with `.gitkeep`: `data/processed`, `splits`, `models`, `results/tables`, `results/figures`, `results/predictions`, `results/ml_cache` | scripts and docs expect them. |
| `data/raw/PUT_DATASET_HERE.txt` | tells you where the dataset goes. |
| `docs/requirements/PLACE_PDFS_HERE.txt`, `docs/previous/PLACE_OLD_PROGRESS_HERE.txt` | folders named in `PROJECT_PROGRESS.md`; nothing reads them. |
| `MISSING_FILES_REPORT.md` | this file |

## 3. Modified files (only these two)
| File | Change |
|---|---|
| `README.md` | Rewritten as a Windows guide (sections 1-10). The three original notes are kept in section 11. |
| `PROJECT_PROGRESS.md` | One section appended at the end ("Completion pass 2026-12-23"). Earlier text untouched. |

Everything else is byte-for-byte as in the ZIP.

## 4. Reconstructed files: what is guessed (please read)
The three JSON files were not in the ZIP, so the pipeline could not start. I rebuilt them from the code that reads them and from `reports/pipeline_documentation.md`, `reports/ml_experiments.md`, `build_report.py` and the audit reports.

| Item | Source | Confidence |
|---|---|---|
| Scenario groups L3 / P4 / R13, A=20, A_noP=16, B=17, B_noP=13, 3 leakage columns, 6 metadata columns, 2 identifiers (sums to the 32 original columns) | code + reports | high |
| Lags 1,2; windows 24 h and 72 h; std 24 h (give the documented 94/74/79/59 engineered counts) | docs | high |
| Isolation Forest contamination 0.01 | `pipeline_documentation.md` | high |
| Column **order** inside each scenario | reports 04/08 order | **low** (may differ from the original; can change column order in CSVs and, rarely, tie-breaks in tree models) |
| `lof_neighbors` = 20, `ljung_box_lag` = 10 | not documented; library defaults chosen | **low** (can change LOF counts and Ljung-Box p-values) |
| `scaler` "none", `imputer` "median", no clipping | docs ("median imputation default, no scaling or clipping by default") | medium |
| `experiments.json`: targets, 5 schemes, 4 baselines, 4 scenarios, 11 models | code + docs | high |
| `experiments.json`: `preprocessing_experiments` | only the **number of models** per variant is documented (C2=3, C3 no scaling=4, C3 robust=4, C4=5, C5=5, hour=5, class weights=4, SMOTE=2) | **low**: which models/scenarios is my choice (all on scenario A). Result: **608 units instead of the documented 628**. |

Consequences: the C1 results (selection, test) do not depend on the preprocessing variants, but the preprocessing-ablation table, the unit count printed in the report (`n_units`) and possibly some Exploratory numbers can differ from the delivered PDF/PPTX. After running everything, run `python reports/final/verify_consistency.py` to see which statements no longer match, and correct the config files if you still have the originals.

## 5. Files you must provide or generate yourself
| What | How |
|---|---|
| **`data/raw/precision_agriculture_dataset.csv`** (original dataset, SHA-256 `f7129d10...beba2`) | **manual** (README step 2) |
| `data/processed/*`, `splits/*`, `results/*` (tables, figures, predictions, ml_cache), `models/*` | generated by the pipeline (README section 5). They were not in the ZIP, so **nothing can be rebuilt (report data, slides) before you run the pipeline**. |
| Optional: the three assignment PDFs and `PROJECT_PROGRESS_2026-12-19.md` | copy into `docs/` if you want them in the submission |
| Student names, group/pair number | replace placeholders `GroupXX`, `BXX` in the report, slides and `binome_id` |
| Optional for rebuilding the report: Liberation Serif fonts, Node.js | see README section 5 |

## 6. Unresolved issues and inconsistencies (reported, not changed)
1. **Hard-coded Linux font path** in `reports/final/build_report.py` (line 42). The PDF cannot be rebuilt on Windows without editing it. Existing PDF/PPTX are included.
2. **Previously reported test and notebook details are not reproducible from this ZIP**: PROGRESS mentions `tests/make_synthetic.py` and "62 tests", "52 validation checks", "628 units". The old test files were not included. My tests are new and their count is different. I deliberately did **not** recreate `make_synthetic.py`: it generated made-up data, which would be a substitute dataset. My tests therefore skip when the real files are missing.
3. `reports/pipeline_documentation.md` (Phase 2 text) still says the five course CSV files "were not created"; they are created later by `ml_report.py`. Stale statement, left unchanged.
4. `PROJECT_PROGRESS.md` says the submission folder in the workflow layout (`GroupXX_Data_Analysis/{Report, Presentation, Source_Code, Data, Results/...}`) is not built. This project keeps its own layout; building the submission folder is still open.
5. `PROJECT_PROGRESS.md` mentions a pptx `validate.py` (an external helper, not in the ZIP) and a LibreOffice PDF export; neither is needed to run the project.
6. Placeholders remain: `binome_id = BXX`, `GroupXX`, unknown pair number; Kaggle licence and units are unverified (already listed in PROGRESS).
7. `requirements.txt` pins exact versions (e.g. pandas 3.0.5, xgboost 3.5.0). I could not check that they install on your machine; use Python 3.13.
8. `src/*.py` write some text files without an explicit encoding; on Windows set `PYTHONUTF8=1` (README section 4).
9. The `__pycache__` folders from Python 3.13 are kept as found (harmless).
10. The documentation says 11 models are the whole assignment; the group's actual assigned models are unknown (PROGRESS issue 1).
