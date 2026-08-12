"""
data_loader.py

Downloads the "Diabetes 130-US hospitals for years 1999-2008" dataset
from the UCI Machine Learning Repository (dataset id 296) and saves the
raw files to data/raw/, unmodified.

Source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008

The archive contains two files:
  - diabetic_data.csv — 101,766 encounters x 50 columns, one row per
    inpatient encounter for a diabetic patient.
  - IDS_mapping.csv — three small lookup tables (admission_type_id,
    discharge_disposition_id, admission_source_id -> human-readable
    description), concatenated with blank-line separators.

Re-running this script is a no-op if the raw files already exist,
unless `force=True` is passed.
"""

import io
import os
import zipfile

import pandas as pd
import requests

RAW_DATA_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "raw")
)

DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

ENCOUNTERS_FILENAME = "diabetic_data.csv"
ID_MAPPING_FILENAME = "IDS_mapping.csv"
REQUEST_TIMEOUT_SECONDS = 60


class DataLoaderError(Exception):
    """Raised when the UCI dataset can't be downloaded or extracted."""


def download_dataset(force=False):
    """
    Download the dataset zip from UCI and extract diabetic_data.csv and
    IDS_mapping.csv into data/raw/. Returns
    {"encounters_path": str, "id_mapping_path": str}.
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    encounters_path = os.path.join(RAW_DATA_DIR, ENCOUNTERS_FILENAME)
    id_mapping_path = os.path.join(RAW_DATA_DIR, ID_MAPPING_FILENAME)

    if not force and os.path.exists(encounters_path) and os.path.exists(id_mapping_path):
        print(f"[data_loader] Raw data already present at {RAW_DATA_DIR}, skipping download.")
        return {"encounters_path": encounters_path, "id_mapping_path": id_mapping_path}

    print(f"[data_loader] Downloading dataset from {DATASET_ZIP_URL} ...")
    try:
        response = requests.get(DATASET_ZIP_URL, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise DataLoaderError(f"Failed to download the UCI dataset zip: {exc}") from exc

    try:
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            names = archive.namelist()
            if ENCOUNTERS_FILENAME not in names or ID_MAPPING_FILENAME not in names:
                raise DataLoaderError(
                    f"Expected {ENCOUNTERS_FILENAME} and {ID_MAPPING_FILENAME} in the "
                    f"downloaded zip, found: {names}"
                )
            archive.extract(ENCOUNTERS_FILENAME, RAW_DATA_DIR)
            archive.extract(ID_MAPPING_FILENAME, RAW_DATA_DIR)
    except zipfile.BadZipFile as exc:
        raise DataLoaderError(f"Downloaded file is not a valid zip archive: {exc}") from exc

    print(f"[data_loader] Saved {ENCOUNTERS_FILENAME} and {ID_MAPPING_FILENAME} to {RAW_DATA_DIR}")
    return {"encounters_path": encounters_path, "id_mapping_path": id_mapping_path}


def load_encounters_dataframe(path=None):
    """
    Read diabetic_data.csv the way every module in this project should:
    with pandas' default NA-string sniffing turned OFF.

    By default, pandas.read_csv treats strings like "None", "NA", and
    "NULL" as missing and silently converts them to NaN at parse time.
    That collides with this dataset, which uses the literal string
    "None" as a real, documented category for max_glu_serum/A1Cresult
    ("test not performed") — not a missing-value marker. This dataset's
    *only* missing-value sentinel is the literal string "?". Reading
    with keep_default_na=False and na_values=["?"] preserves "None" as
    an ordinary string and treats only "?" as missing.
    """
    path = path or os.path.join(RAW_DATA_DIR, ENCOUNTERS_FILENAME)
    if not os.path.exists(path):
        raise DataLoaderError(f"{path} not found. Run `python3 src/data_loader.py` first.")
    return pd.read_csv(path, keep_default_na=False, na_values=["?"], low_memory=False)


if __name__ == "__main__":
    paths = download_dataset()
    print(f"[data_loader] Encounters: {paths['encounters_path']}")
    print(f"[data_loader] ID mapping: {paths['id_mapping_path']}")
