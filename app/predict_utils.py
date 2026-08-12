"""
predict_utils.py

Turns the small set of fields on the /predict form (age group, number of
diagnoses, number of medications, number of inpatient/emergency visits,
time in hospital, insulin usage, diabetes medication usage) into a full
86-column feature row matching what the saved model
(models/readmission_model.pkl) expects — the same column set produced by
src/feature_engineer.py's build_feature_matrix().

The form only asks about 8 of those ~20 underlying clinical fields; the
rest (race, gender, diagnosis category, discharge circumstances, A1c/
glucose testing, etc.) aren't something a user filling out a quick risk
form would know or be asked to guess. Those are filled with dataset-wide
defaults — the median for numeric fields, the most common category for
categorical ones — computed once from data/cleaned/cleaned_data.csv
(the human-readable pre-one-hot version of the training data) at import
time. Two engineered features that *are* fully determined by the form's
inputs (prior_utilization_score, high_utilization_flag) are recomputed
from the user's answers rather than defaulted, since defaulting them
would silently ignore what the user just told us.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_engineer import (
    CATEGORICAL_FEATURE_COLUMNS,
    CLEANED_DATA_PATH,
    NUMERIC_FEATURE_COLUMNS,
)

# Representative age_midpoint for each broad age_group, matching the
# bracket midpoints feature_engineer.py derives them from.
AGE_GROUP_MIDPOINTS = {"Young": 30, "Middle-aged": 50, "Senior": 70, "Elderly": 85}
AGE_GROUP_OPTIONS = list(AGE_GROUP_MIDPOINTS.keys())

_defaults_cache = None


def _compute_defaults():
    """Median (numeric) / mode (categorical) for every feature column,
    computed once from the cleaned training data and cached."""
    global _defaults_cache
    if _defaults_cache is not None:
        return _defaults_cache

    cleaned_df = pd.read_csv(CLEANED_DATA_PATH)

    numeric_defaults = {
        column: float(cleaned_df[column].median()) for column in NUMERIC_FEATURE_COLUMNS
    }
    categorical_defaults = {
        column: cleaned_df[column].mode(dropna=True).iloc[0] for column in CATEGORICAL_FEATURE_COLUMNS
    }

    _defaults_cache = {"numeric": numeric_defaults, "categorical": categorical_defaults}
    return _defaults_cache


def build_default_row(feature_columns):
    """A feature row (dict) filled entirely with dataset defaults —
    the starting point build_feature_vector() overrides with form input."""
    defaults = _compute_defaults()
    row = {column: 0 for column in feature_columns}

    for column, value in defaults["numeric"].items():
        if column in row:
            row[column] = value

    for prefix, value in defaults["categorical"].items():
        dummy_column = f"{prefix}_{value}"
        if dummy_column in row:
            row[dummy_column] = 1

    return row


def build_feature_vector(form, feature_columns):
    """
    Build a single-row DataFrame (columns = feature_columns, in order)
    from the /predict form's fields, defaulting everything the form
    doesn't ask about.

    `form` is expected to have: age_group, number_diagnoses,
    num_medications, number_inpatient, number_emergency, time_in_hospital,
    insulin ("yes"/"no"), diabetes_med ("yes"/"no").
    """
    row = build_default_row(feature_columns)

    age_group = form["age_group"]
    for option in AGE_GROUP_OPTIONS:
        dummy_column = f"age_group_{option}"
        if dummy_column in row:
            row[dummy_column] = 1 if option == age_group else 0
    row["age_midpoint"] = AGE_GROUP_MIDPOINTS[age_group]

    row["number_diagnoses"] = float(form["number_diagnoses"])
    row["num_medications"] = float(form["num_medications"])
    row["number_inpatient"] = float(form["number_inpatient"])
    row["number_emergency"] = float(form["number_emergency"])
    row["time_in_hospital"] = float(form["time_in_hospital"])

    row["on_insulin"] = 1 if form["insulin"] == "yes" else 0
    row["on_diabetes_med"] = 1 if form["diabetes_med"] == "yes" else 0

    # Recompute the two utilization-derived features from the (partly
    # user-provided, partly defaulted) inputs rather than leaving them
    # at their dataset-wide default, since they're deterministic
    # functions of fields the user just filled in.
    number_outpatient_default = _compute_defaults()["numeric"]["number_outpatient"]
    row["prior_utilization_score"] = (
        number_outpatient_default + 2 * row["number_emergency"] + 3 * row["number_inpatient"]
    )
    row["high_utilization_flag"] = int(row["number_inpatient"] > 0 or row["number_emergency"] > 0)

    return pd.DataFrame([row])[feature_columns]
