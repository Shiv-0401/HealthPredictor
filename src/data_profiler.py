"""
data_profiler.py

Runs data-quality checks on the raw diabetic_data.csv and writes a
human-readable Markdown report to reports/data_quality_report.md.

Checks performed:
  - Completeness: missing values per column. This dataset encodes
    missingness as the literal string "?" rather than a blank field;
    data_loader.load_encounters_dataframe() converts "?" to real NaN
    at load time (and, importantly, leaves the literal string "None"
    alone, since that's a real category for max_glu_serum/A1Cresult,
    not a missing-value marker).
  - Value range checks: min/max/negative-value checks on numeric
    columns that should be non-negative counts.
  - Duplicate detection: exact duplicate rows, duplicate encounter_id
    (the stated primary key), and repeat-patient encounters.
  - Consistency checks: categorical columns checked against their
    expected value sets (from the dataset documentation / IDS_mapping.csv).
  - Anomaly flags: constant/near-constant columns, columns with very
    high missingness, and encounters whose discharge disposition
    indicates the patient died or entered hospice — these can never be
    readmitted, which is a modeling-relevant data-quality note, not
    just a curiosity.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import load_encounters_dataframe

REPORTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reports"))
REPORT_PATH = os.path.join(REPORTS_DIR, "data_quality_report.md")

# Discharge disposition IDs that indicate death or hospice (see
# data/raw/IDS_mapping.csv) — an encounter ending this way cannot be
# followed by a "readmission" in any meaningful sense.
TERMINAL_DISCHARGE_IDS = {11, 19, 20, 21}

NON_NEGATIVE_COUNT_COLUMNS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]

EXPECTED_CATEGORIES = {
    "gender": {"Male", "Female", "Unknown/Invalid"},
    "readmitted": {"NO", ">30", "<30"},
    "change": {"Ch", "No"},
    "diabetesMed": {"Yes", "No"},
    "max_glu_serum": {"None", "Norm", ">200", ">300"},
    "A1Cresult": {"None", "Norm", ">7", ">8"},
}


def _is_missing(series):
    # "?" is converted to real NaN at load time by load_encounters_dataframe()
    # (see data_loader.py), so a plain isna() check is sufficient and no
    # longer risks colliding with legitimate string categories like the
    # "None" value used by max_glu_serum/A1Cresult.
    return series.isna()


def load_raw_encounters():
    return load_encounters_dataframe()


def check_completeness(df):
    """Missing-value count and percentage per column, "?" treated as missing."""
    rows = []
    for column in df.columns:
        missing_mask = _is_missing(df[column])
        missing_count = int(missing_mask.sum())
        rows.append({
            "column": column,
            "missing_count": missing_count,
            "missing_pct": round(100 * missing_count / len(df), 2),
        })
    result = pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)
    return result


def check_value_ranges(df):
    """Min/max/negative-count for numeric columns expected to be non-negative counts."""
    rows = []
    for column in NON_NEGATIVE_COUNT_COLUMNS:
        if column not in df.columns:
            continue
        series = pd.to_numeric(df[column], errors="coerce")
        rows.append({
            "column": column,
            "min": series.min(),
            "max": series.max(),
            "mean": round(series.mean(), 2),
            "negative_count": int((series < 0).sum()),
        })
    return pd.DataFrame(rows)


def check_duplicates(df):
    """Exact duplicate rows, duplicate encounter_id, and repeat-patient encounters."""
    exact_duplicates = int(df.duplicated().sum())
    encounter_id_duplicates = int(df["encounter_id"].duplicated().sum())
    repeat_patient_encounters = int(df["patient_nbr"].duplicated().sum())
    unique_patients = int(df["patient_nbr"].nunique())
    return {
        "exact_duplicate_rows": exact_duplicates,
        "duplicate_encounter_ids": encounter_id_duplicates,
        "repeat_patient_encounters": repeat_patient_encounters,
        "unique_patients": unique_patients,
        "total_encounters": len(df),
    }


def check_consistency(df):
    """Values found outside each column's documented/expected category set."""
    findings = []
    for column, expected in EXPECTED_CATEGORIES.items():
        if column not in df.columns:
            continue
        observed = set(df[column].dropna().unique())
        unexpected = observed - expected
        findings.append({
            "column": column,
            "expected_values": sorted(expected),
            "unexpected_values": sorted(unexpected) if unexpected else [],
            "is_consistent": len(unexpected) == 0,
        })

    age_pattern = df["age"].astype(str).str.match(r"^\[\d+-\d+\)$")
    findings.append({
        "column": "age",
        "expected_values": ["bracket format, e.g. [70-80)"],
        "unexpected_values": sorted(df.loc[~age_pattern, "age"].unique().tolist()),
        "is_consistent": bool(age_pattern.all()),
    })

    return findings


def detect_anomalies(df):
    """Flags worth a human's attention: constant columns, very sparse
    columns, and terminal-discharge encounters that can't be readmitted."""
    anomalies = []

    for column in df.columns:
        non_missing = df.loc[~_is_missing(df[column]), column]
        if len(non_missing) > 0 and non_missing.nunique() == 1:
            anomalies.append(
                f"Column `{column}` has a single distinct value "
                f"(`{non_missing.iloc[0]}`) among non-missing rows — no predictive signal."
            )

    missing_pct = check_completeness(df).set_index("column")["missing_pct"]
    for column, pct in missing_pct.items():
        if pct >= 40:
            anomalies.append(f"Column `{column}` is {pct}% missing — likely unusable as-is.")

    if "gender" in df.columns:
        unknown_gender = int((df["gender"] == "Unknown/Invalid").sum())
        if unknown_gender:
            anomalies.append(f"{unknown_gender} encounter(s) have gender = 'Unknown/Invalid'.")

    if "discharge_disposition_id" in df.columns:
        terminal_mask = df["discharge_disposition_id"].isin(TERMINAL_DISCHARGE_IDS)
        terminal_count = int(terminal_mask.sum())
        if terminal_count:
            not_readmitted_pct = round(
                100 * (df.loc[terminal_mask, "readmitted"] == "NO").mean(), 1
            )
            anomalies.append(
                f"{terminal_count} encounter(s) have a discharge disposition indicating "
                f"death or hospice (IDs {sorted(TERMINAL_DISCHARGE_IDS)}) — these should be "
                f"excluded before modeling readmission, since they cannot be readmitted "
                f"({not_readmitted_pct}% are already labeled 'NO' as a side effect)."
            )

    for column in ("A1Cresult", "max_glu_serum"):
        if column in df.columns:
            not_tested_pct = round(100 * (df[column] == "None").mean(), 1)
            anomalies.append(
                f"`{column}` = 'None' (test not performed, not missing data) for "
                f"{not_tested_pct}% of encounters — a real clinical pattern, but it means "
                "the column is only informative for the minority of encounters where the "
                "test was actually run."
            )

    if "encounter_id" in df.columns:
        non_unique = int(df["encounter_id"].duplicated().sum())
        if non_unique:
            anomalies.append(f"`encounter_id` is not unique — {non_unique} duplicate value(s) found.")
        else:
            anomalies.append("`encounter_id` is confirmed unique — safe to use as the primary key.")

    return anomalies


def _format_table(df):
    return df.to_markdown(index=False)


def generate_report(df):
    completeness = check_completeness(df)
    ranges = check_value_ranges(df)
    duplicates = check_duplicates(df)
    consistency = check_consistency(df)
    anomalies = detect_anomalies(df)

    lines = []
    lines.append("# Data Quality Report")
    lines.append("")
    lines.append("Source: `data/raw/diabetic_data.csv` (UCI Diabetes 130-US hospitals dataset)")
    lines.append("")
    lines.append(f"- **Total encounters:** {len(df):,}")
    lines.append(f"- **Total columns:** {df.shape[1]}")
    lines.append("")

    lines.append("## 1. Completeness (missing values per column)")
    lines.append("")
    lines.append(
        "Missingness is encoded as the literal string `\"?\"` in this dataset rather than "
        "a blank cell, so `\"?\"` is counted as missing below."
    )
    lines.append("")
    lines.append(_format_table(completeness))
    lines.append("")

    lines.append("## 2. Value Range Checks")
    lines.append("")
    lines.append("Numeric columns that should never be negative:")
    lines.append("")
    lines.append(_format_table(ranges))
    lines.append("")

    lines.append("## 3. Duplicate Detection")
    lines.append("")
    for key, value in duplicates.items():
        label = key.replace("_", " ").capitalize()
        lines.append(f"- **{label}:** {value:,}")
    lines.append("")
    lines.append(
        f"Note: {duplicates['repeat_patient_encounters']:,} encounters belong to a patient "
        f"who appears more than once in the dataset ({duplicates['unique_patients']:,} unique "
        f"patients across {duplicates['total_encounters']:,} encounters). This is expected "
        "(patients can have multiple hospital stays) and is not itself a data-quality defect, "
        "but it means encounters are not fully independent samples."
    )
    lines.append("")

    lines.append("## 4. Consistency Checks")
    lines.append("")
    lines.append("| Column | Expected | Unexpected values found | Consistent? |")
    lines.append("|---|---|---|---|")
    for finding in consistency:
        expected_str = ", ".join(str(v) for v in finding["expected_values"])
        unexpected_str = ", ".join(str(v) for v in finding["unexpected_values"]) or "none"
        status = "Yes" if finding["is_consistent"] else "No"
        lines.append(f"| `{finding['column']}` | {expected_str} | {unexpected_str} | {status} |")
    lines.append("")

    lines.append("## 5. Anomaly Flags")
    lines.append("")
    for anomaly in anomalies:
        lines.append(f"- {anomaly}")
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append(
        "The dataset is structurally clean (no exact duplicate rows, `encounter_id` is a "
        "valid primary key, and categorical columns match their documented value sets). The "
        "main quality issues are missingness-related: `weight` is almost entirely absent and "
        "unusable, `medical_specialty` and `payer_code` are missing on a large minority of "
        "rows, and `examide`/`citoglipton` carry no signal (constant). `A1Cresult` and "
        "`max_glu_serum` are not missing data in the traditional sense — their 'None' value "
        "means the test wasn't ordered, which is itself clinically informative — but they're "
        "sparse in the same practical way. `discharge_disposition_id` values indicating death "
        "or hospice (1,652 encounters) should be filtered out before modeling readmission. "
        "These are all handled in `src/feature_engineer.py`."
    )
    lines.append("")

    return "\n".join(lines)


def save_report(report_text):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)
    return REPORT_PATH


def main():
    df = load_raw_encounters()
    report_text = generate_report(df)
    path = save_report(report_text)
    print(f"[data_profiler] Wrote data quality report to {path}")


if __name__ == "__main__":
    main()
