# Model Evaluation Report

**Task:** binary classification — will this patient be readmitted within 30 days of discharge (`readmitted == '<30'`)?

- **Training set:** 56,344 encounters (8.9% positive class)
- **Test set:** 14,087 encounters (8.9% positive class)
- **Split:** random 80/20, stratified on the target, `random_state=42`
- **Features:** 86

## Class Imbalance

Only 8.9% of encounters are 30-day readmissions — a model that always predicts "not readmitted" would score ~91% accuracy while catching zero actual readmissions, so **accuracy alone is not a meaningful metric here**. Both models are trained with class-imbalance correction (XGBoost's `scale_pos_weight`, Logistic Regression's `class_weight='balanced'`), and **AUC-ROC and recall are the metrics that matter most** for this task — a missed readmission is a worse outcome than a false alarm.

## Results

| Model | AUC-ROC | F1 | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| XGBoost | 0.6486 | 0.2247 | 0.1423 | 0.5346 | 0.6703 |
| Logistic Regression | 0.6413 | 0.2174 | 0.1365 | 0.5346 | 0.6561 |

**XGBoost** has the higher AUC-ROC and is the better-discriminating model of the two on this test set.

## Deployed Model (models/readmission_model.pkl)

The model above trades calibration for recall via `scale_pos_weight` — its raw `predict_proba` output is a good *ranking* signal (that's all AUC-ROC measures) but not a trustworthy probability: on this test set its median predicted score is ~0.44, nowhere near the true 8.9% base rate. The web app's `/predict` route instead serves a second XGBoost model, wrapped in 5-fold isotonic probability calibration (`sklearn.calibration.CalibratedClassifierCV`), so its output can actually be shown to a user as a probability. Calibration cost essentially no discrimination power (AUC-ROC 0.6513 vs. 0.6486 uncalibrated).

Risk tiers shown in the app are derived from this calibrated model's probability distribution on the test set: **Low** below 10.4%, **Medium** 10.4%–15.2%, **High** at or above 15.2% (the riskiest ~10% of encounters).

## Top 15 Features (XGBoost, gain-based importance)

| Feature | Importance |
|---|---|
| `discharge_group_Transferred` | 0.0894 |
| `discharge_group_Home` | 0.0502 |
| `high_utilization_flag` | 0.0426 |
| `number_inpatient` | 0.0350 |
| `diag_1_category_Musculoskeletal` | 0.0194 |
| `prior_utilization_score` | 0.0191 |
| `diag_1_category_Circulatory` | 0.0159 |
| `diag_1_category_Respiratory` | 0.0125 |
| `number_diagnoses` | 0.0123 |
| `on_diabetes_med` | 0.0122 |
| `time_in_hospital` | 0.0117 |
| `polypharmacy_count` | 0.0117 |
| `medical_specialty_grouped_Surgery-General` | 0.0111 |
| `diag_1_category_Genitourinary` | 0.0111 |
| `admission_source_group_Transfer` | 0.0109 |

## Interpretation

The top-ranked features are `discharge_group_Transferred`, `discharge_group_Home`, `high_utilization_flag`, `number_inpatient`, `diag_1_category_Musculoskeletal` — a mix of discharge circumstances (where the patient went after this stay) and prior-utilization signals (`number_inpatient`, `high_utilization_flag`, `prior_utilization_score`), consistent with the clinical intuition that how an encounter ends and how much urgent/inpatient care a patient has already needed are more predictive than any single lab value. See `reports/figures/feature_importance.png` for the full chart and `reports/figures/roc_curve.png` for both models' ROC curves.
