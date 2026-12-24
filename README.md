# Precision Agriculture Monitoring (Master 1 mini-project, Part 1)

Target column: `environmental_condition` (future value per sensor: T1 = next reading of the same sensor, T2 = about 24 h later).
Status and decisions: `PROJECT_PROGRESS.md`. Files added to complete this ZIP: `MISSING_FILES_REPORT.md`.

> **This ZIP does not contain the dataset.** You must add `precision_agriculture_dataset.csv` yourself (step 2).
> **Nothing in this ZIP was executed or tested by the person who completed the missing files.** Run the commands below and check the results yourself (section 9).

---

## 1. What to install (Windows 10/11)

| Software | Needed for | Notes |
|---|---|---|
| **Python 3.13** (64-bit) from python.org | everything | During setup tick **"Add python.exe to PATH"** and **"py launcher"**. `requirements.txt` pins versions (pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1 ...) that need a recent Python. 3.13 is the version the project was built with. |
| **Notepad++ / VS Code** (optional) | reading files | |
| **Node.js LTS** (optional) | only to rebuild the slides | The finished slides are already in `presentation/`. |
| **Git** (optional) | submission repository | |

Open the project in a terminal: in File Explorer open the folder `precision_agriculture`, click the address bar, type `cmd`, press Enter. **Every command below is run from this folder** (the "project root", where `README.md` is). Keep the folder path short and without OneDrive, for example `C:\precision_agriculture`.

## 2. Put the original dataset in place (manual step)

Copy your file to exactly:

```
precision_agriculture\data\raw\precision_agriculture_dataset.csv
```

Do not open and re-save it in Excel. The scripts check its SHA-256 (`f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2`, 15,000 rows x 32 columns) and stop if it is different. To check it yourself:

```
certutil -hashfile data\raw\precision_agriculture_dataset.csv SHA256
```

## 3. Create and activate a virtual environment

```
py -3.13 -m venv .venv
.venv\Scripts\activate
```

(PowerShell: `.venv\Scripts\Activate.ps1`. If PowerShell says scripts are disabled, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or simply use `cmd`.)
The prompt now starts with `(.venv)`. Repeat the `activate` line every time you open a new terminal.

## 4. Install the requirements

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To use the notebooks also run:

```
pip install -r requirements-notebooks.txt
python -m ipykernel install --user --name python3
```

Tell Python to read and write text files as UTF-8 (avoids Windows encoding errors). Run this in every new terminal, or set it once with `setx PYTHONUTF8 1` and reopen the terminal:

```
set PYTHONUTF8=1
```

(PowerShell: `$env:PYTHONUTF8 = "1"`.)

## 5. Execution order (scripts)

Run in this order, from the project root, with the environment active. Each step needs the previous ones.

| Step | Command | What it does | Time |
|---|---|---|---|
| 1 | `python src/run_phase1_audit.py` | audit of the raw file, target feasibility, split preview, proxy and leakage evidence | minutes |
| 2 | `python src/run_phase2.py` | cleaning, targets T1/T2, temporal features, Exploratory CSVs, 52 validation checks | minutes |
| 3 | `python src/run_phase3.py` | general, temporal and spatial EDA (figures and tables) | minutes |
| 4 | `python src/make_splits.py` | all split files in `splits/` | seconds |
| 5 | `python src/ml_run.py 2` | all validation experiments (the number is the CPU cores used). **Resumable**: if you stop it, run the same command again | about 2 hours on 2 cores |
| 6 | `python src/ml_test.py` | freezes the model selection, then scores the chronological test **once** | minutes |
| 7 | `python src/ml_report.py` | comparison tables, course CSV files, figures | minutes |
| 8 | `python -m pytest -q -p no:cacheprovider tests` | automatic tests | minutes |

Optional: `python src/validate.py` repeats the validation checks of step 2 on its own.

### Report and slides (optional; already built in this ZIP)

The finished files are `reports/final/GroupXX_Report.pdf`, `presentation/GroupXX_Presentation.pptx` and `presentation/GroupXX_Presentation.pdf`. Rebuilding them is only needed if your results change:

```
python reports/final/report_data.py
python reports/final/build_report.py
npm install
node presentation/build_slides.js presentation/apply_theme.js
python reports/final/verify_consistency.py
```

Notes: `build_report.py` reads the font files `/usr/share/fonts/truetype/liberation/LiberationSerif-*.ttf` (a Linux path), so on Windows it fails unless you edit that path in line 42 of the script to your copy of the Liberation Serif fonts. `npm install` uses `package.json` (installs `pptxgenjs`). `verify_consistency.py` compares the PDF and slides with the saved result files.

## 6. Execution order (notebooks)

The notebooks call the same functions as the scripts, show the tables and figures, and contain checks. Start Jupyter from the project root and open the `notebooks` folder:

```
jupyter lab
```

Run **top to bottom** (menu *Run > Run All Cells*), in this order:

| # | Notebook | Equivalent script | Needs |
|---|---|---|---|
| 1 | `01_dataset_audit.ipynb` | `src/run_phase1_audit.py` | dataset |
| 2 | `02_cleaning.ipynb` | `src/preprocess.py` (part of `run_phase2.py`) | dataset |
| 3 | `03_targets.ipynb` | `src/make_targets.py` | notebook 2 |
| 4 | `04_temporal_features.ipynb` | `src/temporal_features.py` | notebook 2 |
| 5 | `05_exploratory_tables_and_validation.ipynb` | `src/exploratory.py`, `src/validate.py` | notebooks 2-4 |
| 6 | `06_eda_general.ipynb` | `src/eda_general.py` | notebooks 2-5 |
| 7 | `07_eda_temporal.ipynb` | `src/eda_temporal.py` | notebooks 2-5 |
| 8 | `08_eda_spatial.ipynb` | `src/eda_spatial.py` | notebooks 2-5 |
| 9 | `09_ml_experiments.ipynb` | `src/make_splits.py`, `ml_run.py`, `ml_test.py`, `ml_report.py` | notebooks 2-5 |

Notebook 9 does **not** start the 2-hour training by default (`RUN_TRAINING = False`). Either run step 5 of section 5 first, or change that line to `True`.
To run one notebook without opening Jupyter: `jupyter nbconvert --to notebook --execute --inplace notebooks/01_dataset_audit.ipynb` (change the file name for the others).

## 7. Where the files are saved

| Folder / file | Content | Made by |
|---|---|---|
| `results/tables/phase1/`, `results/figures/phase1/` | audit tables and figures, `run_info.json` | step 1 |
| `data/processed/data_clean.csv`, `data_metadata.csv`, `cleaning_decisions.csv`, `dataset_manifest.json` | cleaned data and provenance | step 2 |
| `data/processed/targets_T1.csv`, `targets_T2.csv`, `target_metadata.json` | future targets | step 2 |
| `data/processed/temporal_features.csv`, `temporal_feature_manifest.json`, `feature_sets.json` | engineered features, scenario lists | step 2 |
| `data/processed/validation_report.json` | validation checks | step 2 |
| `results/tables/Exploratory_Data.csv` (33 columns), `Exploratory_temporal.csv` (18), `class_distribution.csv`, `data_quality_report.csv` | workflow tables | step 2 |
| `results/figures/eda/`, `results/figures/temporal/`, `results/figures/spatial/` | EDA figures | step 3 |
| `results/tables/eda/` | EDA tables (spatial diagnostics, lead-lag, tests ...) | step 3 |
| `reports/spatial_group_decision.md` | spatial decision text | step 3 |
| `splits/` | dev/gap/test index, temporal, stratified and group folds, `*_config.json`, `split_summary.json` | step 4 |
| `results/ml_cache/` | one file per finished experiment unit | step 5 |
| `results/tables/ml/` | `selection.json`, test metrics, fold metrics, comparison tables | steps 6-7 |
| `models/` | selected models (joblib) | step 6 |
| `results/results.csv`, `hyperparameters.csv`, `feature_importance.csv`, `comparisons.csv`, `experiments.csv` | course CSV schema files | step 7 |
| `results/predictions/` | validation predictions | step 7 |
| `results/figures/ml/` | model figures, confusion matrices | step 7 |
| `reports/final/GroupXX_Report.pdf`, `presentation/GroupXX_Presentation.pptx` / `.pdf` | final report and slides | included |
| `reports/*.md`, `reports/progress/` | methodology and phase reports | included |

## 8. What to submit

The workflow PDF asks for one folder per group (`README.md`, `requirements.txt`, report, presentation, source code, data, results). Replace `GroupXX` in the file names with your group name and add the names and pair number (placeholders `GroupXX` and `BXX` are still in the report, slides and `binome_id`). See `PROJECT_PROGRESS.md`, section "Tasks not completed".

## 9. How to check that everything worked

1. Step 1: `results/tables/phase1/run_info.json` contains `"matches_recorded_original": true` and `"unchanged_after_run": true`.
2. Step 2 ends with a line like `NN checks, 0 failed` (the previous author recorded 52 checks and 0 failed on the real data; I did not verify that).
3. `python -m pytest -q -p no:cacheprovider tests` ends with `passed`. **Skipped** tests mean that a previous step has not been run yet; failures must be fixed.
4. `results/tables/Exploratory_Data.csv` has 33 columns and `Exploratory_temporal.csv` has 18.
5. `splits/split_summary.json` exists and its `dataset_sha256` equals the hash in section 2.
6. `results/tables/ml/selection.json` is older than `results/tables/ml/test_metrics.csv` (selection frozen before the test).
7. The figure folders under `results/figures/` contain `.png` files that open.
8. The number of experiment units printed by `ml_run.py` is 608 with the `config/experiments.json` in this ZIP (see `MISSING_FILES_REPORT.md`: the original grid had 628 units).

## 10. Common errors and solutions

| Message | Cause and fix |
|---|---|
| `'python' is not recognized` | Python not on PATH. Reinstall with "Add python.exe to PATH", or use `py -3.13` instead of `python`. |
| `running scripts is disabled on this system` (PowerShell) | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `cmd`. |
| `No matching distribution found for pandas==3.0.5` (or numpy / scikit-learn) | Python is too old. Install Python 3.13 and recreate `.venv`. |
| `Dataset not found: put it at data/raw/...` | Do step 2 (exact name and folder). |
| `STOP: input differs from the recorded original file` / `file hash ... differs` | The CSV was edited or is another version. Use the unedited original. |
| `ModuleNotFoundError: No module named 'config'` (or `preprocess` ...) | Run scripts from the project root as `python src/<name>.py`; in notebooks use the first cell. |
| `UnicodeDecodeError` / `charmap codec` | `set PYTHONUTF8=1` (section 4), then run again. |
| `FileNotFoundError: ... config\...json` | Make sure the folder `config` (three JSON files) is present. |
| `FileNotFoundError: ... data\processed\...` / `splits\...` | A previous step has not been run. Follow section 5 in order. |
| Tests show `s` (skipped) | The files they need are not created yet. Run the earlier steps. |
| `ml_run.py` is slow or the window was closed | Normal (about 2 h). Run the same command again: finished units are skipped. Use a larger number than 2 only if you have more cores. |
| Notebook 9 stops with `experiment units are missing` | Run `python src/ml_run.py 2`, or set `RUN_TRAINING = True`. |
| `Kernel not found` / no `Python 3` kernel | `python -m ipykernel install --user --name python3`, restart Jupyter. |
| `jupyter` is not recognized | Activate `.venv` and install `requirements-notebooks.txt`. |
| `TTFError ... LiberationSerif` when building the report | Linux font path in `build_report.py` (section 5). Use the PDF already in `reports/final/` or edit line 42. |
| `Cannot find module 'pptxgenjs'` | Run `npm install` in the project root (needs Node.js). |
| `MemoryError` or very slow t-SNE | Close other programs; 8 GB RAM is advised. |
| `PermissionError` when writing | Close Excel or any program that has the file open; avoid OneDrive folders. |

## 11. Original notes kept from the previous README

- Python 3.13 was used. Commands and outputs: `reports/pipeline_documentation.md`. Status: `PROJECT_PROGRESS.md`.
- Machine learning experiments (Phase 4): `python src/make_splits.py`, `python src/ml_run.py 2`, `python src/ml_test.py`, `python src/ml_report.py`. Explanation and results: `reports/ml_experiments.md`.
- Report and presentation (Phase 5): `python reports/final/report_data.py`, `python reports/final/build_report.py` (needs Liberation Serif fonts), `node presentation/build_slides.js presentation/apply_theme.js` (needs Node with pptxgenjs), `python reports/final/verify_consistency.py`.
