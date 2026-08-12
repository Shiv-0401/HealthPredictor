"""
feature_engineer.py

Cleans the raw encounters and engineers the feature set used to predict
30-day readmission. Produces two outputs in data/cleaned/:

  - cleaned_data.csv — one row per (patient's first) encounter, with
    engineered columns still in human-readable categorical form. Meant
    for EDA/plotting (visualizer.py, notebooks/analysis.ipynb).
  - features.csv — the same rows, fully numeric (categoricals one-hot
    encoded), ready to feed straight into a classifier (predictor.py).

Cleaning decisions (see reports/data_quality_report.md for the
data-quality findings that motivate them):
  - Keep only each patient's first encounter (by encounter_id, which
    increases monotonically with time in this dataset). Repeat
    encounters for the same patient aren't independent samples, and
    letting the same patient appear in both the train and test split
    later would leak patient-specific signal across the split.
  - Drop encounters whose discharge disposition indicates death or
    hospice — they cannot be readmitted by definition, so keeping them
    would bias the "NO" class.
  - Drop `weight` (96.9% missing), `examide`/`citoglipton` (constant,
    zero signal), and the raw identifier columns from the feature set.
  - `medical_specialty` and `payer_code` missingness is itself
    informative in this dataset (patients seen outside a specialty
    clinic, or without recorded insurance) — filled with "Unknown"
    rather than dropped, and medical_specialty's long tail (~73 values)
    is collapsed to the top 10 + "Other" to keep one-hot encoding sane.

Feature groups created:
  - Age: a numeric `age_midpoint` (from the 10-year bracket) and a
    broader `age_group` (Young/Middle-aged/Senior/Elderly).
  - Diagnosis: diag_1/diag_2/diag_3 ICD-9 codes bucketed into 9 clinical
    categories (src/icd9_utils.py).
  - Utilization/risk: prior-utilization score, polypharmacy count,
    insulin/A1c/glucose testing flags, and a high-utilization flag.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_encounters_dataframe
from src.icd9_utils import categorize_icd9

CLEANED_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "cleaned"))
CLEANED_DATA_PATH = os.path.join(CLEANED_DATA_DIR, "cleaned_data.csv")
FEATURES_PATH = os.path.join(CLEANED_DATA_DIR, "features.csv")

TERMINAL_DISCHARGE_IDS = {11, 19, 20, 21}

MEDICATION_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

# examide/citoglipton are constant ("No" for every encounter, per the
# data quality report) — zero predictive signal, drop from the model
# feature set (still counted in polypharmacy_count below since that's
# just "how many drugs is this patient on").
ZERO_VARIANCE_MEDICATIONS = {"examide", "citoglipton"}

AGE_BRACKET_MIDPOINTS = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35, "[40-50)": 45,
    "[50-60)": 55, "[60-70)": 65, "[70-80)": 75, "[80-90)": 85, "[90-100)": 95,
}


def _age_group(age_midpoint):
    if age_midpoint < 40:
        return "Young"
    if age_midpoint < 60:
        return "Middle-aged"
    if age_midpoint < 80:
        return "Senior"
    return "Elderly"


def _discharge_group(discharge_disposition_id):
    """Collapse the 26 remaining discharge_disposition_id values (after
    terminal-discharge encounters are dropped) into a few clinically
    meaningful buckets."""
    home_ids = {1}
    home_health_ids = {6, 8, 13}
    transferred_ids = {2, 3, 4, 5, 9, 10, 15, 16, 17, 22, 23, 24, 27, 28, 29, 30}
    left_ama_ids = {7}
    if discharge_disposition_id in home_ids:
        return "Home"
    if discharge_disposition_id in home_health_ids:
        return "Home Health Care"
    if discharge_disposition_id in transferred_ids:
        return "Transferred"
    if discharge_disposition_id in left_ama_ids:
        return "Left AMA"
    return "Other"


def _admission_source_group(admission_source_id):
    """Collapse admission_source_id into Referral / Transfer / Emergency / Other."""
    referral_ids = {1, 2, 3}
    transfer_ids = {4, 5, 6, 10, 18, 19, 22, 25, 26}
    emergency_ids = {7}
    if admission_source_id in referral_ids:
        return "Referral"
    if admission_source_id in transfer_ids:
        return "Transfer"
    if admission_source_id in emergency_ids:
        return "Emergency"
    return "Other"


def load_and_filter(df=None):
    """Load raw encounters and apply the row-level cleaning decisions:
    first encounter per patient only, terminal discharges dropped,
    unknown-gender rows dropped."""
    if df is None:
        df = load_encounters_dataframe()
    df = df.copy()

    before = len(df)
    df = df.sort_values("encounter_id").drop_duplicates(subset="patient_nbr", keep="first")
    print(f"[feature_engineer] Kept first encounter per patient: {before:,} -> {len(df):,} rows")

    before = len(df)
    df = df[~df["discharge_disposition_id"].isin(TERMINAL_DISCHARGE_IDS)]
    print(f"[feature_engineer] Dropped terminal (death/hospice) discharges: "
          f"{before:,} -> {len(df):,} rows")

    before = len(df)
    df = df[df["gender"] != "Unknown/Invalid"]
    print(f"[feature_engineer] Dropped unknown-gender rows: {before:,} -> {len(df):,} rows")

    return df.reset_index(drop=True)


def engineer_features(df):
    """Add every engineered column to a copy of the filtered dataframe.
    Returns the human-readable "cleaned_data" frame (categoricals still
    as labels, not yet one-hot encoded)."""
    df = df.copy()

    # --- Missing-value handling -------------------------------------
    df["race"] = df["race"].fillna("Unknown")
    df["payer_code"] = df["payer_code"].fillna("Unknown")

    df["medical_specialty"] = df["medical_specialty"].fillna("Unknown")
    top_specialties = df["medical_specialty"].value_counts().nlargest(10).index
    df["medical_specialty_grouped"] = df["medical_specialty"].where(
        df["medical_specialty"].isin(top_specialties), "Other"
    )

    # --- Age -----------------------------------------------------------
    df["age_midpoint"] = df["age"].map(AGE_BRACKET_MIDPOINTS)
    df["age_group"] = df["age_midpoint"].map(_age_group)

    # --- Diagnosis categories -------------------------------------------
    df["diag_1_category"] = df["diag_1"].apply(categorize_icd9)
    df["diag_2_category"] = df["diag_2"].apply(categorize_icd9)
    df["diag_3_category"] = df["diag_3"].apply(categorize_icd9)

    # --- Admission/discharge groupings -----------------------------------
    df["discharge_group"] = df["discharge_disposition_id"].map(_discharge_group)
    df["admission_source_group"] = df["admission_source_id"].map(_admission_source_group)

    # --- Utilization / risk-score features --------------------------------
    df["prior_utilization_score"] = (
        df["number_outpatient"] + 2 * df["number_emergency"] + 3 * df["number_inpatient"]
    )
    df["high_utilization_flag"] = (
        (df["number_inpatient"] > 0) | (df["number_emergency"] > 0)
    ).astype(int)

    df["polypharmacy_count"] = (df[MEDICATION_COLUMNS] != "No").sum(axis=1)
    df["med_change_flag"] = (df["change"] == "Ch").astype(int)
    df["on_insulin"] = (df["insulin"] != "No").astype(int)
    df["on_diabetes_med"] = (df["diabetesMed"] == "Yes").astype(int)

    df["a1c_tested"] = (df["A1Cresult"] != "None").astype(int)
    df["a1c_abnormal"] = df["A1Cresult"].isin({">7", ">8"}).astype(int)
    df["glucose_tested"] = (df["max_glu_serum"] != "None").astype(int)
    df["glucose_abnormal"] = df["max_glu_serum"].isin({">200", ">300"}).astype(int)

    # --- Target ----------------------------------------------------------
    df["readmitted_30d"] = (df["readmitted"] == "<30").astype(int)

    return df


CATEGORICAL_FEATURE_COLUMNS = [
    "race", "gender", "age_group", "diag_1_category", "diag_2_category", "diag_3_category",
    "discharge_group", "admission_source_group", "medical_specialty_grouped",
    "max_glu_serum", "A1Cresult",
]

NUMERIC_FEATURE_COLUMNS = [
    "age_midpoint", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
    "number_diagnoses", "prior_utilization_score", "high_utilization_flag",
    "polypharmacy_count", "med_change_flag", "on_insulin", "on_diabetes_med",
    "a1c_tested", "a1c_abnormal", "glucose_tested", "glucose_abnormal",
]

ID_COLUMNS = ["encounter_id", "patient_nbr"]
TARGET_COLUMN = "readmitted_30d"


def build_feature_matrix(cleaned_df):
    """One-hot encode the categorical columns and assemble the final
    numeric feature matrix (plus ID columns and the target)."""
    categorical_encoded = pd.get_dummies(
        cleaned_df[CATEGORICAL_FEATURE_COLUMNS], prefix=CATEGORICAL_FEATURE_COLUMNS
    )
    # pandas' bool dummies don't play well with every downstream consumer
    # (e.g. XGBoost's older sklearn wrapper) — store them as 0/1 ints.
    categorical_encoded = categorical_encoded.astype(int)

    features = pd.concat(
        [
            cleaned_df[ID_COLUMNS],
            cleaned_df[NUMERIC_FEATURE_COLUMNS],
            categorical_encoded,
            cleaned_df[[TARGET_COLUMN]],
        ],
        axis=1,
    )
    return features


def run_pipeline():
    filtered = load_and_filter()
    cleaned = engineer_features(filtered)

    os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
    cleaned.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"[feature_engineer] Saved human-readable cleaned data to {CLEANED_DATA_PATH} "
          f"({len(cleaned):,} rows, {cleaned.shape[1]} columns)")

    features = build_feature_matrix(cleaned)
    features.to_csv(FEATURES_PATH, index=False)
    print(f"[feature_engineer] Saved numeric feature matrix to {FEATURES_PATH} "
          f"({len(features):,} rows, {features.shape[1]} columns)")
    print(f"[feature_engineer] Target balance — readmitted_30d: "
          f"{features[TARGET_COLUMN].mean():.1%} positive")

    return cleaned, features


if __name__ == "__main__":
    run_pipeline()
