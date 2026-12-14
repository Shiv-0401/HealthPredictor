# HealthPredictor

A hospital readmission prediction system built on the UCI **"Diabetes 130-US
hospitals for years 1999–2008"** dataset. It predicts whether a diabetic
patient will be **readmitted within 30 days of discharge** — the outcome
hospitals are financially penalized for under CMS's Hospital Readmissions
Reduction Program — and profiles, cleans, and analyzes the underlying data
along the way.

This is a portfolio/research project, not a validated clinical tool. See
[Limitations and Ethical Considerations](#limitations-and-ethical-considerations)
before drawing any conclusions from it.

## Design

The web app is styled after clinical software and a bedside patient monitor. Input and analysis
pages sit on a cool clinical-mint background. The predict form reads like a sectioned patient
intake sheet. The result appears on a black monitor screen: a large IBM Plex Mono risk reading, a
sweeping green ECG trace (still when reduced motion is on) and the inputs as cyan and amber
readouts. Risk is always labelled in text (LOW / MODERATE / HIGH, plus an arrow tag on flagged
inputs), so it never depends on colour alone.

| Intake sheet | Bedside monitor result |
|---|---|
| ![Predict form](docs/screenshots/predict.png) | ![Result monitor](docs/screenshots/result.png) |

| Dashboard | SQL analysis |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Analysis](docs/screenshots/analysis.png) |

| Home | Phone (375px): intake, result, dashboard |
|---|---|
| ![Home](docs/screenshots/home.png) | ![Predict mobile](docs/screenshots/predict-mobile.png) ![Result mobile](docs/screenshots/result-mobile.png) ![Dashboard mobile](docs/screenshots/dashboard-mobile.png) |

Run the web app with `python3 app/app.py` (serves on port 5003).

## Dataset

**Source:** [UCI Machine Learning Repository, dataset 296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

101,766 inpatient encounters for diabetic patients across 130 US hospitals
(1999–2008), 50 columns per encounter: demographics, admission/discharge
details, diagnoses (ICD-9 codes), lab/procedure counts, 23 medication
columns, and the outcome column `readmitted` (`NO` / `>30` / `<30`).

Citation: Strack, B., DeShazo, J.P., Gennings, C., et al. (2014). *Impact of
HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical
Database Patient Records.* BioMed Research International, 2014.

## Methodology

The pipeline runs in five stages, each a standalone script in `src/` and
also walked through end-to-end in `notebooks/analysis.ipynb`:

### 1. Data loading (`src/data_loader.py`)
Downloads the dataset zip directly from UCI and extracts the two raw files
into `data/raw/`. Idempotent — re-running is a no-op if the files already
exist.

A load-time detail that matters for every downstream step: pandas'
`read_csv` treats strings like `"None"` as missing *by default*. This
dataset uses the literal string `"None"` as a real category for
`A1Cresult`/`max_glu_serum` ("test not performed"), not a missing-value
marker — its actual missing-value sentinel is `"?"`. `load_encounters_dataframe()`
reads with `keep_default_na=False, na_values=["?"]` so this distinction is
preserved everywhere the data is loaded.

### 2. Data quality profiling (`src/data_profiler.py`)
Completeness, value-range, duplicate, and consistency checks, plus a set of
anomaly flags. Full report: [`reports/data_quality_report.md`](reports/data_quality_report.md).

**Key findings:**
- `weight` is 96.9% missing — unusable as a feature.
- `medical_specialty` (49%) and `payer_code` (40%) are missing on a large
  minority of encounters.
- `examide` and `citoglipton` are constant (`"No"` for every encounter) —
  zero predictive signal.
- No exact duplicate rows; `encounter_id` is a valid, unique primary key.
- 1,652 encounters have a discharge disposition indicating death or
  hospice — these cannot be "readmitted" by definition and are excluded
  before modeling.

### 3. Descriptive SQL analysis (`src/sql_queries.py`)
Loads the encounters into a local SQLite database
(`data/cleaned/health_predictor.db`) and answers four questions with SQL.
Results saved as CSVs in `data/cleaned/`:

| Query | Output |
|---|---|
| Patient count by admission type | `patient_count_by_admission_type.csv` |
| Readmission rate by diagnosis category | `readmission_rate_by_diagnosis.csv` |
| Average length of stay by age group | `avg_length_of_stay_by_age_group.csv` |
| Top 10 medications prescribed | `top_10_medications.csv` |

Raw ICD-9 diagnosis codes (~900 distinct values) are bucketed into 9
clinical categories (`src/icd9_utils.py`, following the categorization used
in the dataset's original publication) via a Python function registered as
a SQLite user-defined function, so the bucketing logic is written once and
shared with the feature engineering step.

### 4. Feature engineering (`src/feature_engineer.py`)
Produces `data/cleaned/features.csv`, the model-ready matrix. Notable
decisions:

- **One row per patient.** Only each patient's *first* encounter is kept
  (~30% of rows are repeat encounters for the same patient). Letting one
  patient appear in both the train and test split would leak
  patient-specific signal across the split — this is a standard control in
  the readmission-prediction literature on this dataset, not just a
  convenience.
- **Engineered risk features:** `prior_utilization_score` (weighted prior
  outpatient/ER/inpatient visit count), `high_utilization_flag`,
  `polypharmacy_count`, A1c/glucose testing and abnormality flags, and
  diagnosis-category indicators.
- **Age** as both a continuous `age_midpoint` and a broader `age_group`.
- Categoricals one-hot encoded into a fully numeric matrix (86 features).

### 5. Model training and evaluation (`src/predictor.py`)
Trains **XGBoost** and **Logistic Regression** classifiers on an 80/20
train/test split, stratified on the target (a plain random split is
appropriate here — encounters are already one-per-patient, so there's no
patient-level leakage risk to guard against with a different split
strategy). Full report: [`reports/model_evaluation.md`](reports/model_evaluation.md).

### 6. Visualization (`src/visualizer.py`)
Generates four figures in `reports/figures/`: readmission rate by age
group, feature importance, ROC curve, and a missing-data heatmap.

## Findings

**Class imbalance is the central challenge.** Only 8.9% of encounters are
30-day readmissions — a model that always predicts "no" scores ~91%
accuracy while catching zero real readmissions. Both models are trained
with class-imbalance correction, and **AUC-ROC and recall matter far more
than accuracy** for this task.

| Model | AUC-ROC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| XGBoost | 0.649 | 0.225 | 0.142 | 0.535 | 0.670 |
| Logistic Regression | 0.641 | 0.217 | 0.137 | 0.535 | 0.656 |

An AUC-ROC around 0.65 is **consistent with published results on this
dataset** — 30-day readmission is a genuinely hard prediction problem, and
this is a realistic result, not an underperforming one. The small gap
between XGBoost and Logistic Regression suggests most of the recoverable
signal here is close to linear.

**What drives the prediction:** discharge circumstances
(`discharge_group_Transferred`, `discharge_group_Home`) and prior
utilization (`high_utilization_flag`, `number_inpatient`,
`prior_utilization_score`) dominate feature importance — a patient who has
already needed urgent or inpatient care recently, and how their current
stay ends, are more predictive than any single lab value or medication.

**From the SQL analysis:**
- Readmission risk rises steadily with age: 6.7% (Young) → 7.2%
  (Middle-aged) → 9.6% (Senior) → 10.5% (Elderly).
- **Diabetes** as the primary diagnosis has the highest 30-day readmission
  rate of any diagnosis category (13.0%) — unsurprising, since a diabetes
  primary diagnosis means diabetes itself, not a secondary complication,
  drove the admission.
- **Insulin** is prescribed in 53% of encounters, more than 2.5x the next
  most common medication (metformin, 20%).
- Average length of stay increases from 2.6 days (age 0–10) to 4.8 days
  (age 80–90).

## Limitations and Ethical Considerations

- **Not a validated clinical tool.** This is a research/portfolio project.
  An AUC-ROC of ~0.65 means the model is meaningfully better than chance
  but still wrong most of the time it flags someone as high-risk — it
  should never inform an actual clinical or staffing decision without
  substantially more validation, calibration, and clinical oversight.
- **Historical data (1999–2008).** Clinical practice, insurance structures,
  and hospital discharge processes have changed materially since this data
  was collected; a model trained on it reflects that era's patterns.
- **Race and gender are included as features.** They're kept here for
  transparency and because excluding a variable doesn't guarantee a model
  won't reconstruct it from correlated features — but any real deployment
  would need a fairness/disparate-impact audit across these groups before
  use, which this project does not perform.
- **Encounter-level, not patient-outcome-level.** "Readmitted" here means
  readmitted to *any* of the hospitals in this dataset, not "the patient's
  health outcome was bad" — a patient who wasn't readmitted might still
  have had a poor outcome elsewhere or without a hospital visit at all.

## Project Structure

```
HealthPredictor/
├── data/
│   ├── raw/              # diabetic_data.csv, IDS_mapping.csv (downloaded, untracked in git)
│   └── cleaned/          # SQLite db, SQL query CSVs, cleaned_data.csv, features.csv
├── src/
│   ├── data_loader.py     # download raw data; shared CSV-loading helper
│   ├── icd9_utils.py      # ICD-9 code -> clinical category mapping (shared)
│   ├── data_profiler.py   # data quality checks -> reports/data_quality_report.md
│   ├── sql_queries.py     # SQLite load + descriptive SQL -> data/cleaned/*.csv
│   ├── feature_engineer.py # cleaning + feature engineering -> data/cleaned/features.csv
│   ├── predictor.py       # train/evaluate XGBoost + Logistic Regression -> reports/model_evaluation.md
│   └── visualizer.py      # figures -> reports/figures/
├── notebooks/
│   └── analysis.ipynb    # full pipeline, executed, with narrative explanations
├── reports/
│   ├── data_quality_report.md
│   ├── model_evaluation.md
│   └── figures/
│       ├── readmission_rate_by_age_group.png
│       ├── feature_importance.png
│       ├── roc_curve.png
│       └── missing_data_heatmap.png
└── requirements.txt
```

## How to Run

Requires Python 3.12. All commands use the project's interpreter directly:

```bash
python3 -m pip install -r requirements.txt

python3 src/data_loader.py       # download raw data -> data/raw/
python3 src/data_profiler.py     # data quality report -> reports/data_quality_report.md
python3 src/sql_queries.py       # SQLite db + SQL query results -> data/cleaned/
python3 src/feature_engineer.py  # cleaned_data.csv + features.csv -> data/cleaned/
python3 src/predictor.py         # train + evaluate models -> reports/model_evaluation.md
python3 src/visualizer.py        # figures -> reports/figures/
```

Each script is idempotent and can be re-run independently as long as its
inputs already exist (e.g. `predictor.py` needs `features.csv`, which needs
`feature_engineer.py` to have already run). `visualizer.py` and
`predictor.py` both call `predictor.run_training_pipeline()`, which trains
fresh in a few seconds rather than depending on a pickled model file on
disk — there's nothing to go stale between them.

To run the full pipeline interactively with narrative explanations:

```bash
python3 -m jupyter lab notebooks/analysis.ipynb
```
