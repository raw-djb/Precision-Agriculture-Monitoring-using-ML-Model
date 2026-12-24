# Precision Agriculture Monitoring Using Machine Learning

**Master 1 Mini-Project — Part 1**

A reproducible machine learning pipeline for monitoring agricultural environmental conditions, analyzing sensor data, and predicting future environmental states.

---

## 1. Project Overview

This project investigates how machine learning can be used to monitor agricultural environments using historical sensor measurements.

The workflow covers:

- Dataset auditing and data-quality assessment.
- Exploratory Data Analysis (EDA).
- Temporal feature engineering.
- Future environmental-condition prediction.
- Leakage-aware preprocessing and validation.
- Comparison of machine learning models and preprocessing strategies.
- Reproducible experiment management and reporting.

The project uses environmental sensor measurements to study patterns in agricultural conditions and evaluate the feasibility of predicting future environmental states.

## 2. Objectives

The main objectives are to:

1. Understand the structure, quality, and limitations of the dataset.
2. Analyze environmental variables and their relationships.
3. Investigate temporal patterns and class distributions.
4. Construct prediction targets based on future sensor observations.
5. Develop preprocessing pipelines that avoid data leakage.
6. Compare machine learning models under consistent validation protocols.
7. Evaluate generalization using chronological data splits.
8. Document experimental decisions and limitations.

## 3. Dataset

The project uses an agricultural environmental sensor dataset containing:

| Property | Description |
|---|---|
| Observations | 15,000 rows |
| Variables | 32 columns |
| Sensors | 30 |
| Target variable | `environmental_condition` |
| Classes | 5 |
| Data type | Environmental and sensor measurements |

The five environmental-condition classes are:

- `Optimal`
- `Dry_Stress`
- `Adverse`
- `High_Humidity`
- `Heat_Stress`

**Dataset location**

Place the original dataset at:

```text
data/raw/precision_agriculture_dataset.csv
```

The pipeline verifies the original dataset using its SHA-256 hash:

```text
f7129d10677bdce18b177529f482f497e1f37732800eb32ab2415083528beba2
```

The original dataset is not assumed to be included in the repository. Its availability and redistribution permissions should be checked before sharing it.

## 4. Prediction Targets

Two prediction targets are investigated:

| Target | Description | Role |
|---|---|---|
| T1 | Environmental condition at the next observation of the same sensor | Primary target |
| T2 | Environmental condition approximately 24 hours later | Secondary target |

T1 provides broader temporal coverage, while T2 investigates longer-term prediction feasibility.

Target construction and feature engineering are performed with attention to temporal ordering and information leakage.

## 5. Methodology

### Phase 1 — Dataset Audit

- Dataset integrity and structure verification.
- Missing-value and duplicate analysis.
- Target feasibility assessment.
- Class distribution analysis.
- Potential target leakage and proxy investigation.
- Temporal and spatial coverage assessment.

### Phase 2 — Data Preprocessing

- Data cleaning and preprocessing decisions.
- Target construction for T1 and T2.
- Temporal feature engineering.
- Feature-set definition.
- Data validation and consistency checks.

Learned preprocessing operations are designed to be fitted within training folds rather than on the complete dataset.

### Phase 3 — Exploratory Data Analysis

The EDA investigates:

- Univariate distributions.
- Relationships between environmental variables.
- Correlations and multivariate patterns.
- Class separability and imbalance.
- Temporal behavior.
- Spatial metadata reliability.
- Dimensionality reduction and clustering.

### Phase 4 — Machine Learning Experiments

The experimental framework investigates different:

- Prediction targets.
- Feature scenarios.
- Preprocessing configurations.
- Validation strategies.
- Machine learning algorithms.

The model implementations include:

- Logistic Regression.
- Random Forest.
- LightGBM.
- Support Vector Machine (SVM).

Additional configurations investigate scaling, imputation, class balancing, temporal features, and feature selection.

**Validation strategies**

- Repeated Stratified 10-Fold Cross-Validation (3 repetitions).
- Stratified 5-Fold Cross-Validation.
- Temporal validation.
- Group-based validation.

Macro F1-score is the primary evaluation metric because the target classes are imbalanced.

The chronological test set is kept separate from model development and validation.

### Phase 5 — Reporting and Presentation

The reporting workflow is designed to generate:

- Model comparison tables.
- Experiment summaries.
- Prediction outputs.
- Feature-importance results.
- Evaluation figures.
- Final project report and presentation.

The final testing and reporting stages depend on the required experiment outputs being available.

## 6. Data Splitting and Leakage Prevention

The dataset is divided chronologically into:

| Partition | Rows |
|---|---:|
| Development | 11,952 |
| Gap | 48 |
| Test | 3,000 |

A temporal gap is used to reduce leakage between development and test observations.

The project also generates stratified, temporal, and group-based validation splits.

Important safeguards include:

- Consistent validation folds across model comparisons.
- Temporal ordering for chronological evaluation.
- Purging observations whose target periods cross validation boundaries.
- Training-fold-only fitting of learned preprocessing.
- Exclusion of identified leakage-related variables from predictive features.
- Keeping the final test set separate from model selection.

Spatial generalization is treated cautiously because the available sensor-location metadata does not establish reliable stable sensor identities or zones.

## 7. Repository Structure

```text
Precision-Agriculture-Monitoring-using-ML-Model/
│
├── config/
│   └── Experiment and pipeline configurations
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── requirements/
│   └── previous/
│
├── manual_checks/
│
├── models/
│
├── notebooks/
│
├── presentation/
│   ├── build_slides.js
│   ├── apply_theme.js
│   ├── GroupXX_Presentation.pptx
│   └── GroupXX_Presentation.pdf
│
├── report/
│   └── GroupXX_Report.pdf
│
├── reports/
│   ├── final/
│   ├── eda_analysis.md
│   ├── methodology_decisions.md
│   ├── ml_experiments.md
│   ├── phase1_methodology.md
│   ├── pipeline_documentation.md
│   ├── previous_work_audit.md
│   ├── requirements_matrix.md
│   └── spatial_group_decision.md
│
├── results/
│   ├── figures/
│   ├── ml_cache/
│   ├── predictions/
│   └── tables/
│
├── splits/
│
├── src/
│   ├── run_phase1_audit.py
│   ├── run_phase2.py
│   ├── run_phase3.py
│   ├── make_splits.py
│   ├── ml_models.py
│   ├── ml_run.py
│   ├── ml_test.py
│   └── ml_report.py
│
├── tests/
│
├── .gitignore
├── README.md
├── requirements.txt
└── requirements-notebooks.txt
```

*Some generated files and optional artifacts are omitted from this overview.*

## 8. Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing, validation, and machine learning |
| LightGBM | Gradient boosting |
| Imbalanced-learn | Class imbalance handling |
| Joblib | Experiment caching and model persistence |
| Jupyter Notebook | Interactive analysis |
| Pytest | Automated testing |
| Node.js | Presentation generation |

## 9. Installation

### Requirements

- Python 3.13 (64-bit recommended).
- Git.
- Windows 10/11 or a compatible Python environment.
- Node.js LTS (only if rebuilding the presentation).

### Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Precision-Agriculture-Monitoring-using-ML-Model
```

### Create a virtual environment

```bash
py -3.13 -m venv .venv
```

Activate it in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For notebook support:

```bash
pip install -r requirements-notebooks.txt
python -m ipykernel install --user --name python3
```

For Windows UTF-8 compatibility:

```powershell
$env:PYTHONUTF8 = "1"
```

## 10. Running the Project

Run the pipeline from the repository root, in the following order.

### Step 1 — Dataset Audit

```bash
python src/run_phase1_audit.py
```

Checks dataset integrity, data quality, target feasibility, and potential leakage.

### Step 2 — Preprocessing and Feature Engineering

```bash
python src/run_phase2.py
```

Performs preprocessing, target construction, temporal feature engineering, and validation.

### Step 3 — Exploratory Data Analysis

```bash
python src/run_phase3.py
```

Generates exploratory tables, statistical analyses, and visualizations.

### Step 4 — Generate Data Splits

```bash
python src/make_splits.py
```

Creates development, gap, test, and cross-validation split files.

### Step 5 — Run Machine Learning Experiments

```bash
python src/ml_run.py 2
```

Runs the configured validation experiments using two CPU workers.

The experiment runner is resumable: completed experiment units are cached and skipped when the command is run again.

**Note:** This is a computationally intensive step. It should only be considered complete when the configured experiment grid has finished successfully.

### Step 6 — Evaluate on the Chronological Test Set

```bash
python src/ml_test.py
```

Freezes model selection and evaluates the selected models on the held-out chronological test set.

Run this only after the required validation experiments are complete.

### Step 7 — Generate ML Reports

```bash
python src/ml_report.py
```

Generates model comparison tables, experiment summaries, and reporting outputs.

Run this after the required testing and experiment outputs are available.

### Step 8 — Run Automated Tests

```bash
python -m pytest -q -p no:cacheprovider tests
```

Runs the project's automated test suite.

## 11. Notebooks

The `notebooks/` directory contains interactive notebooks covering the main stages of the project.

| Notebook | Topic |
|---|---|
| `01_dataset_audit.ipynb` | Dataset audit |
| `02_cleaning.ipynb` | Data cleaning |
| `03_targets.ipynb` | Target construction |
| `04_temporal_features.ipynb` | Temporal feature engineering |
| `05_exploratory_tables_and_validation.ipynb` | Exploratory tables and validation |
| `06_eda_general.ipynb` | General EDA |
| `07_eda_temporal.ipynb` | Temporal EDA |
| `08_eda_spatial.ipynb` | Spatial EDA |
| `09_ml_experiments.ipynb` | Machine learning experiments |

Start Jupyter using:

```bash
jupyter lab
```

Notebooks should be executed in their intended order because later notebooks depend on outputs generated by earlier stages.

## 12. Generated Outputs

| Directory | Description |
|---|---|
| `data/processed/` | Cleaned data, targets, engineered features, and metadata |
| `splits/` | Development, test, and validation split definitions |
| `results/tables/phase1/` | Dataset audit outputs |
| `results/tables/eda/` | Exploratory analysis tables |
| `results/tables/phase1/` | Phase 1 analysis tables |
| `results/figures/` | EDA and analysis visualizations |
| `results/ml_cache/` | Cached experiment results |
| `results/tables/ml/` | Machine learning evaluation and comparison tables |
| `results/predictions/` | Prediction outputs |
| `models/` | Saved trained models |
| `report/` | Final written report |
| `presentation/` | Project presentation |

Some directories are populated only after their corresponding workflow stages have been completed.

## 13. Current Project Status

The following summarizes the work completed and the remaining ML workflow.

| Component | Status |
|---|---|
| Dataset audit | Completed |
| Data preprocessing | Completed |
| Target construction | Completed |
| Temporal feature engineering | Completed |
| Exploratory Data Analysis | Completed |
| Data splitting | Completed and validated |
| Automated tests | 58 passed, 9 skipped in the last recorded run |
| Feature-selection implementation | Implemented and tested |
| Supplementary feature-selection experiments | Completed |
| Full configured ML experiment grid | Incomplete |
| Final chronological test evaluation | Not confirmed complete |
| Final ML comparison tables | Not confirmed complete |

The automated test result is from the last recorded execution and should be reproduced before final submission.

The repository distinguishes between completed preprocessing/EDA work and the remaining full ML evaluation workflow.

## 14. Important Research Considerations

Several limitations were identified during the analysis:

- The dataset contains imbalanced target classes.
- Environmental variables exhibit strong correlations.
- Temporal behavior is important for prediction.
- The longer-horizon T2 target has substantially lower usable coverage than T1.
- Spatial metadata does not currently support reliable sensor-level generalization.
- Prediction performance must be interpreted in light of temporal validation and potential leakage risks.

These limitations are considered when interpreting experimental results and drawing conclusions.

## 15. Reproducibility

To support reproducibility, the project includes:

- Centralized experiment configurations.
- Fixed random seeds.
- Saved validation split definitions.
- Dataset integrity checks.
- Reusable preprocessing and model pipelines.
- Cached experiment outputs.
- Automated tests.
- Methodology and implementation documentation.

The same validation splits are intended to be reused across model comparisons to ensure fair evaluation.

## 16. Team and Deliverables

**Project:** Precision Agriculture Monitoring Using Machine Learning  
**Course:** Master 1 Mini-Project — Part 1  
**Group:** GroupXX  
**Binôme:** BXX

Before final submission, replace the placeholders with the actual group information and verify that the report and presentation match the final experimental results.

---

*This repository is an academic machine learning project developed for the study of agricultural environmental monitoring and predictive modeling.*
