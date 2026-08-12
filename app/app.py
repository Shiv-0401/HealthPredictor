"""
app.py

Flask web interface for HealthPredictor. Lets a user explore the
project (landing page + dashboard of key stats/figures), browse the
descriptive SQL findings, and get a live 30-day readmission risk
prediction from the saved, calibrated XGBoost model.

Routes:
    GET  /            Landing page
    GET  /dashboard    Key stats + the 4 saved figures from reports/figures/
    GET  /predict      Risk-prediction form
    POST /predict      Runs the saved model, shows Low/Medium/High risk + probability
    GET  /analysis     The 4 SQL query results as tables
"""

import os
import sys

from flask import Flask, render_template, request, send_from_directory

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.predict_utils import AGE_GROUP_OPTIONS, build_feature_vector
from src.feature_engineer import CLEANED_DATA_PATH
from src.predictor import MODEL_PATH, classify_risk, load_model_bundle

app = Flask(__name__)

DATA_CLEANED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "cleaned"))
FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports", "figures"))

ANALYSIS_QUERIES = [
    {
        "title": "Patient Count by Admission Type",
        "filename": "patient_count_by_admission_type.csv",
        "description": "How encounters break down by how the patient was admitted "
                        "(Emergency, Elective, Urgent, etc.).",
    },
    {
        "title": "Readmission Rate by Diagnosis Category",
        "filename": "readmission_rate_by_diagnosis.csv",
        "description": "30-day and overall readmission rate grouped by the primary "
                        "diagnosis's clinical category.",
    },
    {
        "title": "Average Length of Stay by Age Group",
        "filename": "avg_length_of_stay_by_age_group.csv",
        "description": "Average, minimum, and maximum time in hospital per 10-year age bracket.",
    },
    {
        "title": "Top 10 Medications Prescribed",
        "filename": "top_10_medications.csv",
        "description": "The 10 most commonly actively-prescribed medications across all encounters.",
    },
]

# Cached at startup — the model bundle and dashboard stats don't change
# while the app is running, so there's no reason to hit disk on every request.
_model_bundle = None


def get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        _model_bundle = load_model_bundle()
    return _model_bundle


def get_dashboard_stats():
    # keep_default_na=False: several of this project's CSVs use plain-text
    # category labels like "None" (A1Cresult/max_glu_serum) or "NULL"
    # (an admission_type_id description, see IDS_mapping.csv) as real
    # values, not missing-data markers — pandas' default na_values would
    # silently turn them into NaN otherwise (see src/data_loader.py's
    # load_encounters_dataframe() for the same issue at the raw-data layer).
    cleaned_df = pd.read_csv(CLEANED_DATA_PATH, keep_default_na=False)
    bundle = get_model_bundle()
    return {
        "total_patients": len(cleaned_df),
        "readmission_rate_pct": round(100 * cleaned_df["readmitted_30d"].mean(), 1),
        "auc_roc": bundle["auc_roc"],
    }


@app.route("/", methods=["GET"])
def index():
    """Landing page explaining the project."""
    return render_template("index.html")


@app.route("/dashboard", methods=["GET"])
def dashboard():
    """Key stats and the 4 saved visualizations."""
    stats = get_dashboard_stats()
    figures = [
        {"filename": "readmission_rate_by_age_group.png", "title": "30-Day Readmission Rate by Age Group"},
        {"filename": "feature_importance.png", "title": "Top Model Features"},
        {"filename": "roc_curve.png", "title": "ROC Curve"},
        {"filename": "missing_data_heatmap.png", "title": "Missing Data Pattern"},
    ]
    return render_template("dashboard.html", stats=stats, figures=figures)


@app.route("/report-figures/<path:filename>", methods=["GET"])
def report_figures(filename):
    """Serves PNGs straight from reports/figures/ — kept out of app/static/
    so there's a single copy of each figure, not one per consumer."""
    return send_from_directory(FIGURES_DIR, filename)


@app.route("/predict", methods=["GET"])
def predict_form():
    """Risk-prediction input form."""
    return render_template("predict.html", age_group_options=AGE_GROUP_OPTIONS, form=None, error=None)


@app.route("/predict", methods=["POST"])
def predict_submit():
    """Runs the saved calibrated XGBoost model on the submitted patient details."""
    form = {
        "age_group": request.form.get("age_group", ""),
        "number_diagnoses": request.form.get("number_diagnoses", ""),
        "num_medications": request.form.get("num_medications", ""),
        "number_inpatient": request.form.get("number_inpatient", ""),
        "number_emergency": request.form.get("number_emergency", ""),
        "time_in_hospital": request.form.get("time_in_hospital", ""),
        "insulin": request.form.get("insulin", ""),
        "diabetes_med": request.form.get("diabetes_med", ""),
    }

    if form["age_group"] not in AGE_GROUP_OPTIONS:
        return render_template(
            "predict.html", age_group_options=AGE_GROUP_OPTIONS, form=form,
            error="Please choose an age group.",
        )

    try:
        numeric_fields = [
            "number_diagnoses", "num_medications", "number_inpatient",
            "number_emergency", "time_in_hospital",
        ]
        for field in numeric_fields:
            if float(form[field]) < 0:
                raise ValueError(f"{field} cannot be negative.")
        if form["insulin"] not in ("yes", "no") or form["diabetes_med"] not in ("yes", "no"):
            raise ValueError("Please answer the insulin and diabetes medication questions.")
    except (TypeError, ValueError) as exc:
        return render_template(
            "predict.html", age_group_options=AGE_GROUP_OPTIONS, form=form,
            error=str(exc) or "Please fill in every field with a valid, non-negative number.",
        )

    bundle = get_model_bundle()
    feature_vector = build_feature_vector(form, bundle["feature_columns"])
    probability = float(bundle["model"].predict_proba(feature_vector)[0][1])
    risk_tier = classify_risk(probability, bundle["risk_thresholds"])

    return render_template(
        "predict_result.html",
        form=form,
        probability_pct=round(probability * 100, 1),
        risk_tier=risk_tier,
    )


@app.route("/analysis", methods=["GET"])
def analysis():
    """The 4 SQL query results (data/cleaned/*.csv) as clean tables."""
    tables = []
    for query in ANALYSIS_QUERIES:
        path = os.path.join(DATA_CLEANED_DIR, query["filename"])
        # keep_default_na=False — see the comment in get_dashboard_stats().
        # This specific file is exactly where it bites: admission_type_id 6's
        # real description is the text "NULL" (from IDS_mapping.csv), which
        # a plain read_csv() would silently turn into NaN.
        df = pd.read_csv(path, keep_default_na=False)
        tables.append({
            "title": query["title"],
            "description": query["description"],
            "columns": [c.replace("_", " ").title() for c in df.columns],
            "rows": df.values.tolist(),
        })
    return render_template("analysis.html", tables=tables)


if __name__ == "__main__":
    app.run(debug=True, port=5003)
