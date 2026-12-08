# CyberMed – ClinicFlow AI

**Track 3 – Healthcare Operations and Health Informatics**

AI-assisted outpatient appointment **no-show risk scoring** and clinic operations support, built as a hackathon research prototype.

> **DEMO DATA ONLY – NOT FOR REAL PATIENT INFORMATION.**
> The model was trained on a historical **Brazilian dataset from 2016**. It has **not** been clinically validated, externally validated, or validated for Saudi clinics, and it is not clinically ready.

| | |
|---|---|
| Deployed application | https://cybermed-clinicflow-ai-hemfngyn2plytnwrbwngoa.streamlit.app/ (Streamlit Community Cloud) |
| GitHub repository | https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI |
| Trained model | GitHub Release [`v1.0.0`](https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI/releases/tag/v1.0.0) |
| Demo logins | `staff` / `ClinicStaff2026!` and `admin` / `ClinicAdmin2026!` (public, demonstration only) |

## Problem statement

When patients miss appointments (no-shows), clinic slots go unused and staff have little warning. In the dataset used for this project, **20.19%** of appointments were no-shows. Clinics need a simple way to see which upcoming appointments are more likely to be missed so that low-cost follow-up, such as a confirmation reminder, can be targeted.

## Proposed solution

ClinicFlow AI estimates a **model risk score** for an appointment from 13 booking-time features, groups it into a risk category, and suggests a matching operational action (for example, send a confirmation reminder). Staff can record appointments, track their status, and review waitlist planning counts. Administrators can review analytics, model performance and an activity log. The score supports staff planning only: it never cancels appointments or contacts patients, and it must not be used to deny or limit care.

## Main application features

- **Login with two demonstration roles:** Clinic Staff and Clinic Administrator. Administrators see everything staff see, plus four administration pages.
- **Staff pages:** Today's Dashboard, Book an Appointment, Appointment List, Waitlist Planning.
- **Book an Appointment:** choose an existing (fictional) patient or register a new one, enter the appointment and booking dates and whether an SMS reminder was received, and optionally run the missed-appointment **risk check**. Warnings appear for lead times above 179 days, months outside April–June, and areas the model has not seen.
- **Appointment List:** search and filter, see each appointment's risk level and score beside its status (or "Not assessed yet"), run a risk check later, open **Why was this appointment flagged?** (SHAP), update the outcome, and download a CSV (protected against spreadsheet formula injection). A High risk score never marks anyone as a no-show.
- **Waitlist Planning:** planning counts only; nothing is stored or contacted.
- **Administrator pages:** Clinic Analytics (appointment overview and missed-appointment trends, each chart tagged with its data source), Prediction Model (metrics in plain language, model comparison, factors influencing predictions), Dataset Information, Activity Log.
- **Sample data:** 50 fictional patients and 30 sample appointments are added when the database is empty, clearly labelled as sample (fictional) records. Four are deliberately left unassessed so the assessed/unassessed difference is visible.

| Model risk score | Risk category | Model decision | Recommended action |
|---|---|---|---|
| below 50% | Low risk | Likely to attend | Standard reminder process |
| 50% to below 70% | Medium risk | May miss the appointment | Confirmation reminder |
| 70% and above | High risk | May miss the appointment | Prioritise a respectful confirmation reminder; review waitlist options |

The score is a model output, **not a calibrated probability** (the model was trained with balanced class weights).

## Technologies and tools

Python 3.12 · Streamlit · pandas · NumPy · scikit-learn (Random Forest, Logistic Regression) · joblib · SHAP · Plotly · SQLite · Google Colab notebook · GitHub (code and Release asset) · Streamlit Community Cloud.

## Dataset

- **Source:** Medical Appointment No Shows dataset (Kaggle), historical outpatient appointments from **Brazil, 2016**.
- **Size:** 110,527 records and 14 columns: `PatientId`, `AppointmentID`, `Gender`, `ScheduledDay`, `AppointmentDay`, `Age`, `Neighbourhood`, `Scholarship`, `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap`, `SMS_received`, `No-show`.
- **Target:** `No-show` (1 = missed, 0 = attended). Class balance after cleaning: 88,207 attended and 22,314 no-shows (20.19%).

## Data cleaning and preprocessing

1. Dropped the identifiers `PatientId` and `AppointmentID`.
2. Parsed appointment and scheduling dates; calculated **LeadTime** (days) from the calendar dates, avoiding the time-of-day mismatch.
3. Removed invalid records: 5 with a negative lead time and 1 with a negative age, leaving **110,521** records.
4. Engineered `AppointmentWeekday`, `AppointmentMonth`, `ScheduledWeekday` and `IsWeekend`.
5. Selected 13 model features: Gender, Age, Neighbourhood, Scholarship, Hipertension, Diabetes, Alcoholism, Handcap, LeadTime, AppointmentWeekday, AppointmentMonth, ScheduledWeekday, IsWeekend. `SMS_received` is **not** used because it may not exist when an appointment is first assessed.
6. One-hot encoding for Gender and Neighbourhood (unseen categories ignored); other features passed through.
7. Stratified 80/20 train/test split (`random_state=42`: 88,416 training and 22,105 test records). The decision threshold was chosen on a validation split taken from the training data, and the test set was used only for the final evaluation.

## Machine-learning models evaluated

| Model | Settings |
|---|---|
| Dummy baseline | Always predicts "attended" (`most_frequent`) |
| Logistic Regression | `max_iter=1000`, `class_weight="balanced"` |
| **Random Forest (selected)** | 300 trees, `max_depth=20`, `min_samples_leaf=2`, `class_weight="balanced"`, decision threshold **0.50** |

## Results (held-out test set)

| Model | Accuracy | ROC-AUC | PR-AUC | No-show precision | No-show recall | No-show F1 |
|---|---:|---:|---:|---:|---:|---:|
| Dummy baseline | 79.81% | n/a | n/a | 0.00% | 0.00% | 0.00% |
| Logistic Regression | 66.36% | 66.45% | 30.81% | 31.52% | 56.82% | 40.55% |
| **Random Forest** | **62.36%** | **73.65%** | **37.75%** | **32.06%** | **77.24%** | **45.31%** |

**Baseline comparison.** The baseline predicts every appointment as attended. It reaches 79.81% accuracy only because about 80% of appointments are attended, and it finds **no** no-shows.

**Why Random Forest was selected despite lower accuracy.** Accuracy is misleading on this imbalanced problem. Random Forest has the best ranking quality (highest ROC-AUC and PR-AUC) and finds the most no-shows (77.24% recall versus 56.82% for Logistic Regression). The trade-off is low precision: roughly two in three flagged appointments would still have attended. That is acceptable only for low-cost actions such as a reminder.

**Feature ablation.** Without `LeadTime`, Random Forest ROC-AUC falls from 73.65% to 64.00%, so lead time is the dominant factor.

Full details: [`app/MODEL_CARD.md`](app/MODEL_CARD.md). Evidence files: [`results/`](results/) and [`notebooks/CyberMed_ClinicFlow_AI.ipynb`](notebooks/CyberMed_ClinicFlow_AI.ipynb).

## How to run the application

```bash
git clone https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI.git
cd CyberMed-ClinicFlow-AI
python3.12 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
python app/smoke_test.py          # optional: downloads and verifies the model
streamlit run app/app.py
```

The first start downloads the 87 MB model from Release `v1.0.0` and verifies its SHA-256 (internet needed once). More detail, deployment steps and environment options: [`app/README.md`](app/README.md).

**Deployed application:** open the link at the top of this page and sign in with a demo account. On Streamlit Community Cloud, saved data is local to the running instance and is reset when the app reboots.

## Repository structure

```
app/         Streamlit app (app.py), core logic, model loader, metrics CSVs, model card, validation report
notebooks/   Original model-development notebook (evidence)
results/     Evaluation outputs exported from the notebook (evidence)
models/      Pointer to the model release asset (the 87 MB model is not stored in Git)
tests/       Unit tests and an end-to-end smoke harness
docs/        Changelog and deployment steps
```

## Limitations and responsible use

- Historical Brazilian data from 2016. **No Saudi-specific, temporal, external, prospective or clinical validation has been performed.** The model is **not clinically validated and not clinically ready**.
- Random (not temporal) test split. `PatientId` was removed before splitting, so repeat patients may appear in both sets, which can make results optimistic.
- The score is not a calibrated probability. At the 0.50 threshold only 32.06% of flagged appointments were real no-shows.
- The model is largely driven by lead time.
- Some inputs (social-programme flag, disability category, neighbourhood) are sensitive proxies, and subgroup fairness has not been assessed.
- Never use scores as the sole basis for care, or to deny, limit or prioritise access to care.
- Use **fictional or de-identified data only**. Do not enter names, national IDs, phone numbers or contact details.
- Demo credentials are public and for demonstration only. The local SQLite database is not suitable for persistent or real patient records.
