# ClinicFlow AI: Model Card

## Intended use
A hackathon **research prototype** that demonstrates outpatient appointment no-show risk scoring and staff follow-up
planning. It is for education and supervised demonstrations only. It is **not** a medical device.

## Model
- Estimator: Random Forest classifier (300 trees, max depth 20, `class_weight="balanced"`) inside a scikit-learn pipeline
  (one-hot encoding of Gender and Neighbourhood, numeric passthrough).
- Target: `No-show` (1 = missed appointment, 0 = attended).
- Input features (13, in this order): Gender, Age, Neighbourhood, Scholarship, Hipertension, Diabetes, Alcoholism,
  Handcap, LeadTime, AppointmentWeekday, AppointmentMonth, ScheduledWeekday, IsWeekend.
- Artifact: GitHub Release `v1.0.0`, `clinicflow_random_forest.joblib`, SHA-256
  `aaf64b20c8a7a53d80746c67925d4a8171d68e5184310ea754672073835627bc`.

## Model risk score, decision and risk categories
- The **model risk score** is the Random Forest's class-1 output. Because the model was trained with
  `class_weight="balanced"`, it is **not a calibrated real-world probability**. At the 0.50 threshold only 32.06% of
  flagged appointments were actual no-shows.
- **Decision threshold: 0.50**, selected by best F1 on a validation split carved out of the training data
  (notebook cells 46-50), then evaluated once on the untouched test split.
- Operational risk categories used by the app (aligned with the threshold so they cannot contradict it):

| Model risk score | Risk category | Model decision | Recommended action |
|---|---|---|---|
| below 50% | Low | Likely Attendance | Standard reminder process (optional confirmation if 40-50%) |
| 50% to below 70% | Medium | Potential No-show | Send a confirmation reminder |
| 70% and above | High | Potential No-show | Prioritise a respectful confirmation reminder; review waitlist options |

  The notebook's demo function used a Medium band starting at 0.40, which could show "Medium risk" beside
  "Likely Attendance". The app now starts Medium at the 0.50 threshold. The notebook is left unchanged.

## Data
- Medical Appointment No Shows dataset (Kaggle), Brazil, 2016.
- 110,527 original records; 110,521 after removing 1 negative age and 5 negative lead times.
- Training lead times range 0-179 days; the public dataset covers appointments in roughly April-June 2016.
  The app warns for lead times above 179 days, appointment months outside April-June, and unseen neighbourhoods.
- `SMS_received` is not a model input (it may not exist when an appointment is first assessed); it appears only in
  historical exploratory analysis.

## Reported held-out test results (20% stratified split, threshold 0.50)
| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Dummy baseline (always "attended") | 79.81% | n/a | n/a |
| Logistic Regression | 66.36% | 66.45% | 30.81% |
| **Random Forest (selected)** | 62.36% | 73.65% | 37.75% |

Random Forest no-show class: precision 32.06%, recall 77.24%, F1-score 45.31%.

**Why Random Forest despite lower accuracy?** About 80% of appointments are attended, so the all-attendance baseline scores
79.81% accuracy while finding no no-shows. Random Forest ranks no-shows best (highest ROC-AUC and PR-AUC) and catches the
most of them (recall 77.24% vs 56.82% for Logistic Regression). The cost is low precision: about two in three flagged
appointments would still have attended. That is acceptable only for low-cost actions such as a reminder.

Feature ablation: removing `LeadTime` lowers ROC-AUC from 73.65% to 64.00%, so lead time dominates the model.

## Explainability
Global feature importance and mean absolute SHAP values are included. The app can also compute local SHAP contributions
for one submitted demo prediction (on request). SHAP values describe model associations, not causes.

## Limitations and risks
- Historical Brazilian data from 2016. **No Saudi clinic validation. Not clinically validated.**
- Random stratified split only; no temporal, external or prospective validation. `PatientId` was dropped, so repeat patients
  may appear in both train and test, which can make the metrics optimistic.
- The dataset reflects its original collection context and may not represent current clinic populations or workflows.
- Scores are not calibrated; thresholds have not been prospectively evaluated.
- Subgroup performance and fairness have not been assessed. Some inputs (for example a social-programme flag, disability
  category, neighbourhood) are sensitive proxies; do not use scores to deny, limit or prioritise access to care.
- Demonstrations must use fictional or de-identified data only.
