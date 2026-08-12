"""
icd9_utils.py

Groups the raw ICD-9 diagnosis codes in diag_1/diag_2/diag_3 into a
small set of clinically meaningful categories. Shared by sql_queries.py
(diagnosis-level SQL aggregation) and feature_engineer.py (the
diagnosis-category feature), so the two stay consistent.

Raw ICD-9 codes in this dataset are ~900 distinct values (e.g. "250.83",
"V27", "E909") — too high-cardinality to use directly as a categorical
feature or a meaningful SQL GROUP BY key. Codes are bucketed into the
9 categories used in the dataset's original publication (Strack et al.,
2014, "Impact of HbA1c Measurement on Hospital Readmission Rates"),
based on standard ICD-9 chapter ranges:

    Diabetes        250.xx
    Circulatory     390-459, 785
    Respiratory     460-519, 786
    Digestive       520-579, 787
    Injury          800-999
    Musculoskeletal 710-739
    Genitourinary   580-629, 788
    Neoplasms       140-239
    Other           everything else (including V-codes, E-codes, missing)
"""

_RANGE_CATEGORIES = [
    (140, 239, "Neoplasms"),
    (390, 459, "Circulatory"),
    (460, 519, "Respiratory"),
    (520, 579, "Digestive"),
    (580, 629, "Genitourinary"),
    (710, 739, "Musculoskeletal"),
    (800, 999, "Injury"),
]

_SINGLE_CODE_CATEGORIES = {
    785: "Circulatory",
    786: "Respiratory",
    787: "Digestive",
    788: "Genitourinary",
}

OTHER = "Other"
DIABETES = "Diabetes"

CATEGORIES = [
    "Diabetes", "Circulatory", "Respiratory", "Digestive", "Genitourinary",
    "Musculoskeletal", "Injury", "Neoplasms", "Other",
]


def categorize_icd9(raw_code):
    """
    Map a single raw ICD-9 code string (e.g. "250.83", "V27", "?") to
    one of the categories in CATEGORIES.
    """
    if raw_code is None:
        return OTHER

    code = str(raw_code).strip()
    if not code or code == "?":
        return OTHER

    # V-codes (supplemental factors, e.g. "V27") and E-codes (external
    # causes of injury, e.g. "E909") aren't in the standard 3-digit
    # numeric ranges above — bucketed as Other, as in the source paper.
    if code[0] in ("V", "E"):
        return OTHER

    if code.startswith("250"):
        return DIABETES

    try:
        numeric_prefix = int(float(code))
    except ValueError:
        return OTHER

    if numeric_prefix in _SINGLE_CODE_CATEGORIES:
        return _SINGLE_CODE_CATEGORIES[numeric_prefix]

    for low, high, category in _RANGE_CATEGORIES:
        if low <= numeric_prefix <= high:
            return category

    return OTHER
