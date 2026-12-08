# ClinicFlow AI — Model Card

## Intended use
A hackathon research prototype demonstrating outpatient appointment no-show risk estimation and staff follow-up planning. It is intended for education and supervised demonstrations only.

## Model
- Estimator: Random Forest classifier inside a scikit-learn preprocessing pipeline.
- Target: `No-show` (1 = missed appointment; 0 = attended).
- Input features: Gender, Age, Neighbourhood, Scholarship, Hipertension, Diabetes, Alcoholism, Handcap, LeadTime, AppointmentWeekday, AppointmentMonth, ScheduledWeekday, IsWeekend.
- Decision threshold: 0.50, selected from the notebook's validation threshold comparison.
- Probability output: estimated model probability for the no-show class.

## Data
- Medical Appointment No Shows dataset, Brazil, 2016.
- Original records: 110,527.
- Cleaned analysis records: 110,521 after removing invalid negative age and lead-time records.
- SMS_received is not used as a model input because it may not be available at the time an appointment is first assessed. It is shown only in historical exploratory analysis.

## Reported held-out test results
- ROC-AUC: 0.7365
- PR-AUC: 0.3775
- No-show recall: 0.7724
- No-show F1: 0.4531
- Accuracy: 0.6236

The all-attendance dummy baseline had 0.7981 accuracy but zero no-show recall and zero no-show F1. Accuracy alone is therefore not a suitable model-selection measure for this imbalanced target.

## Explainability
Global feature importance and mean absolute SHAP values are included. The app also computes local SHAP contributions for a submitted demo prediction. SHAP values explain the model's learned associations and are not causal explanations.

## Limitations and risks
- Historical Brazilian data from 2016; no Saudi clinic validation.
- Random stratified holdout only; no temporal or external validation.
- Dataset reflects its original collection context and may not represent current clinic populations or workflows.
- Probability calibration and operational thresholds have not been prospectively evaluated.
- Potential fairness and subgroup performance issues have not been comprehensively assessed.
- The model must not be used as the sole basis for clinical care, access, denial, or patient prioritization.
- Demonstrations must use fictional or de-identified data only.
