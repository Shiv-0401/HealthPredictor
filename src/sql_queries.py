"""
sql_queries.py

Loads the raw encounters into a SQLite database (data/cleaned/health_predictor.db)
alongside the three ID-mapping lookup tables from IDS_mapping.csv, then
runs SQL queries to answer four questions:

  1. Patient count by admission type
  2. Readmission rate by diagnosis category
  3. Average length of stay by age group
  4. Top 10 medications prescribed

Each result is saved as its own CSV in data/cleaned/.

Diagnosis codes (diag_1) are raw ICD-9 codes with ~900 distinct values —
too high-cardinality for a meaningful SQL GROUP BY, so they're bucketed
into 9 clinical categories (src/icd9_utils.py) via a Python function
registered with SQLite as a user-defined function, then queried with
ordinary SQL.
"""

import csv
import os
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import RAW_DATA_DIR, load_encounters_dataframe
from src.icd9_utils import categorize_icd9

CLEANED_DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "cleaned"))
DB_PATH = os.path.join(CLEANED_DATA_DIR, "health_predictor.db")
ID_MAPPING_PATH = os.path.join(RAW_DATA_DIR, "IDS_mapping.csv")

# 23 medication columns present in this dataset, each valued
# No / Steady / Up / Down.
MEDICATION_COLUMNS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]


def parse_id_mappings(path=ID_MAPPING_PATH):
    """
    Parse IDS_mapping.csv into {table_name: DataFrame(id, description)}.
    The file concatenates three lookup tables, each starting with its own
    header row and separated by a blank-ish row (an empty id/description
    pair) — there's no single consistent delimiter, so this is a small
    hand-rolled state machine rather than a single pd.read_csv call.
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))

    tables = {}
    current_name = None
    current_rows = []

    def flush():
        if current_name and current_rows:
            frame = pd.DataFrame(current_rows, columns=["id", "description"])
            frame["id"] = frame["id"].astype(int)
            frame["description"] = frame["description"].str.strip()
            tables[current_name] = frame

    for row in rows:
        is_separator = (not row) or (row[0].strip() == "" and (len(row) < 2 or row[1].strip() == ""))
        if is_separator:
            flush()
            current_name = None
            current_rows = []
            continue
        if current_name is None:
            current_name = row[0]
            continue
        current_rows.append(row[:2])
    flush()

    return tables


def build_database(db_path=DB_PATH):
    """Load diabetic_data.csv and the three ID-mapping tables into a
    fresh SQLite database. Returns the sqlite3.Connection."""
    os.makedirs(CLEANED_DATA_DIR, exist_ok=True)
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)

    encounters = load_encounters_dataframe()
    encounters.to_sql("encounters", conn, index=False)

    id_mappings = parse_id_mappings()
    for table_name, frame in id_mappings.items():
        frame.to_sql(table_name, conn, index=False)

    conn.create_function("icd9_category", 1, categorize_icd9)

    conn.execute("CREATE INDEX IF NOT EXISTS idx_encounters_admission_type ON encounters(admission_type_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_encounters_age ON encounters(age)")
    conn.commit()

    print(f"[sql_queries] Loaded {len(encounters):,} encounters and "
          f"{len(id_mappings)} ID-mapping tables into {db_path}")
    return conn


def query_patient_count_by_admission_type(conn):
    """How many encounters fall under each admission type (Emergency,
    Urgent, Elective, etc.)."""
    sql = """
        SELECT
            COALESCE(m.description, 'Unknown (id ' || e.admission_type_id || ')') AS admission_type,
            COUNT(*) AS patient_count
        FROM encounters e
        LEFT JOIN admission_type_id m ON e.admission_type_id = m.id
        GROUP BY admission_type
        ORDER BY patient_count DESC
    """
    return pd.read_sql_query(sql, conn)


def query_readmission_rate_by_diagnosis(conn):
    """Readmission rate (any readmission, and specifically <30-day
    readmission) grouped by the primary diagnosis's clinical category."""
    sql = """
        SELECT
            icd9_category(diag_1) AS diagnosis_category,
            COUNT(*) AS encounter_count,
            ROUND(100.0 * SUM(CASE WHEN readmitted IN ('<30', '>30') THEN 1 ELSE 0 END) / COUNT(*), 2)
                AS readmission_rate_pct,
            ROUND(100.0 * SUM(CASE WHEN readmitted = '<30' THEN 1 ELSE 0 END) / COUNT(*), 2)
                AS readmission_rate_30d_pct
        FROM encounters
        GROUP BY diagnosis_category
        ORDER BY encounter_count DESC
    """
    return pd.read_sql_query(sql, conn)


def query_avg_length_of_stay_by_age_group(conn):
    """Average (and median-ish via min/max) time_in_hospital per age bracket."""
    sql = """
        SELECT
            age AS age_group,
            COUNT(*) AS encounter_count,
            ROUND(AVG(time_in_hospital), 2) AS avg_length_of_stay_days,
            MIN(time_in_hospital) AS min_length_of_stay_days,
            MAX(time_in_hospital) AS max_length_of_stay_days
        FROM encounters
        GROUP BY age_group
        ORDER BY age_group
    """
    return pd.read_sql_query(sql, conn)


def query_top_10_medications(conn):
    """Rank the 23 medication columns by how many encounters have that
    medication actively prescribed (any value other than 'No')."""
    per_medication_queries = [
        f"SELECT '{column}' AS medication, "
        f"SUM(CASE WHEN \"{column}\" != 'No' THEN 1 ELSE 0 END) AS prescribed_count "
        f"FROM encounters"
        for column in MEDICATION_COLUMNS
    ]
    sql = f"""
        SELECT medication, prescribed_count,
               ROUND(100.0 * prescribed_count / (SELECT COUNT(*) FROM encounters), 2) AS prescribed_pct
        FROM ({" UNION ALL ".join(per_medication_queries)})
        ORDER BY prescribed_count DESC
        LIMIT 10
    """
    return pd.read_sql_query(sql, conn)


def save_query_results(conn):
    queries = {
        "patient_count_by_admission_type.csv": query_patient_count_by_admission_type,
        "readmission_rate_by_diagnosis.csv": query_readmission_rate_by_diagnosis,
        "avg_length_of_stay_by_age_group.csv": query_avg_length_of_stay_by_age_group,
        "top_10_medications.csv": query_top_10_medications,
    }
    saved_paths = []
    for filename, query_fn in queries.items():
        result = query_fn(conn)
        path = os.path.join(CLEANED_DATA_DIR, filename)
        result.to_csv(path, index=False)
        saved_paths.append(path)
        print(f"[sql_queries] Saved {filename} ({len(result)} rows)")
    return saved_paths


def main():
    conn = build_database()
    try:
        save_query_results(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
