# Data Quality Report

Source: `data/raw/diabetic_data.csv` (UCI Diabetes 130-US hospitals dataset)

- **Total encounters:** 101,766
- **Total columns:** 50

## 1. Completeness (missing values per column)

Missingness is encoded as the literal string `"?"` in this dataset rather than a blank cell, so `"?"` is counted as missing below.

| column                   |   missing_count |   missing_pct |
|:-------------------------|----------------:|--------------:|
| weight                   |           98569 |         96.86 |
| medical_specialty        |           49949 |         49.08 |
| payer_code               |           40256 |         39.56 |
| race                     |            2273 |          2.23 |
| diag_3                   |            1423 |          1.4  |
| diag_2                   |             358 |          0.35 |
| diag_1                   |              21 |          0.02 |
| encounter_id             |               0 |          0    |
| tolazamide               |               0 |          0    |
| glyburide                |               0 |          0    |
| tolbutamide              |               0 |          0    |
| pioglitazone             |               0 |          0    |
| rosiglitazone            |               0 |          0    |
| acarbose                 |               0 |          0    |
| miglitol                 |               0 |          0    |
| troglitazone             |               0 |          0    |
| citoglipton              |               0 |          0    |
| examide                  |               0 |          0    |
| acetohexamide            |               0 |          0    |
| insulin                  |               0 |          0    |
| glyburide-metformin      |               0 |          0    |
| glipizide-metformin      |               0 |          0    |
| glimepiride-pioglitazone |               0 |          0    |
| metformin-rosiglitazone  |               0 |          0    |
| metformin-pioglitazone   |               0 |          0    |
| change                   |               0 |          0    |
| diabetesMed              |               0 |          0    |
| glipizide                |               0 |          0    |
| repaglinide              |               0 |          0    |
| glimepiride              |               0 |          0    |
| num_medications          |               0 |          0    |
| gender                   |               0 |          0    |
| age                      |               0 |          0    |
| admission_type_id        |               0 |          0    |
| discharge_disposition_id |               0 |          0    |
| admission_source_id      |               0 |          0    |
| time_in_hospital         |               0 |          0    |
| num_lab_procedures       |               0 |          0    |
| num_procedures           |               0 |          0    |
| number_outpatient        |               0 |          0    |
| chlorpropamide           |               0 |          0    |
| number_emergency         |               0 |          0    |
| number_inpatient         |               0 |          0    |
| number_diagnoses         |               0 |          0    |
| max_glu_serum            |               0 |          0    |
| A1Cresult                |               0 |          0    |
| metformin                |               0 |          0    |
| patient_nbr              |               0 |          0    |
| nateglinide              |               0 |          0    |
| readmitted               |               0 |          0    |

## 2. Value Range Checks

Numeric columns that should never be negative:

| column             |   min |   max |   mean |   negative_count |
|:-------------------|------:|------:|-------:|-----------------:|
| time_in_hospital   |     1 |    14 |   4.4  |                0 |
| num_lab_procedures |     1 |   132 |  43.1  |                0 |
| num_procedures     |     0 |     6 |   1.34 |                0 |
| num_medications    |     1 |    81 |  16.02 |                0 |
| number_outpatient  |     0 |    42 |   0.37 |                0 |
| number_emergency   |     0 |    76 |   0.2  |                0 |
| number_inpatient   |     0 |    21 |   0.64 |                0 |
| number_diagnoses   |     1 |    16 |   7.42 |                0 |

## 3. Duplicate Detection

- **Exact duplicate rows:** 0
- **Duplicate encounter ids:** 0
- **Repeat patient encounters:** 30,248
- **Unique patients:** 71,518
- **Total encounters:** 101,766

Note: 30,248 encounters belong to a patient who appears more than once in the dataset (71,518 unique patients across 101,766 encounters). This is expected (patients can have multiple hospital stays) and is not itself a data-quality defect, but it means encounters are not fully independent samples.

## 4. Consistency Checks

| Column | Expected | Unexpected values found | Consistent? |
|---|---|---|---|
| `gender` | Female, Male, Unknown/Invalid | none | Yes |
| `readmitted` | <30, >30, NO | none | Yes |
| `change` | Ch, No | none | Yes |
| `diabetesMed` | No, Yes | none | Yes |
| `max_glu_serum` | >200, >300, None, Norm | none | Yes |
| `A1Cresult` | >7, >8, None, Norm | none | Yes |
| `age` | bracket format, e.g. [70-80) | none | Yes |

## 5. Anomaly Flags

- Column `examide` has a single distinct value (`No`) among non-missing rows — no predictive signal.
- Column `citoglipton` has a single distinct value (`No`) among non-missing rows — no predictive signal.
- Column `weight` is 96.86% missing — likely unusable as-is.
- Column `medical_specialty` is 49.08% missing — likely unusable as-is.
- 3 encounter(s) have gender = 'Unknown/Invalid'.
- 1652 encounter(s) have a discharge disposition indicating death or hospice (IDs [11, 19, 20, 21]) — these should be excluded before modeling readmission, since they cannot be readmitted (100.0% are already labeled 'NO' as a side effect).
- `A1Cresult` = 'None' (test not performed, not missing data) for 83.3% of encounters — a real clinical pattern, but it means the column is only informative for the minority of encounters where the test was actually run.
- `max_glu_serum` = 'None' (test not performed, not missing data) for 94.7% of encounters — a real clinical pattern, but it means the column is only informative for the minority of encounters where the test was actually run.
- `encounter_id` is confirmed unique — safe to use as the primary key.

## Summary

The dataset is structurally clean (no exact duplicate rows, `encounter_id` is a valid primary key, and categorical columns match their documented value sets). The main quality issues are missingness-related: `weight` is almost entirely absent and unusable, `medical_specialty` and `payer_code` are missing on a large minority of rows, and `examide`/`citoglipton` carry no signal (constant). `A1Cresult` and `max_glu_serum` are not missing data in the traditional sense — their 'None' value means the test wasn't ordered, which is itself clinically informative — but they're sparse in the same practical way. `discharge_disposition_id` values indicating death or hospice (1,652 encounters) should be filtered out before modeling readmission. These are all handled in `src/feature_engineer.py`.
