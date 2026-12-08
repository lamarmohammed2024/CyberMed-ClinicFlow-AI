# ClinicFlow AI (CyberMed): Application

AI-assisted outpatient appointment **no-show risk scoring** and operations-support prototype for Hackathon Track 3
(Healthcare Operations and Health Informatics).

> **DEMO DATA ONLY. NOT FOR REAL PATIENT INFORMATION.** Research prototype trained on historical Brazilian data (2016).
> Not clinically validated and not validated for Saudi clinics.

## Files in this folder

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface (login, pages, charts) |
| `clinicflow_core.py` | Feature construction, risk categories, input checks, CSV protection, SQLite storage (no Streamlit dependency, unit tested) |
| `model_loader.py` | Pinned, checksum-verified download and loading of the model from GitHub Release `v1.0.0` |
| `decision_threshold.joblib` | Decision threshold (0.50) |
| `model_comparison.csv`, `feature_ablation_comparison.csv`, `feature_importance.csv`, `shap_feature_importance.csv`, `dataset_no_show_insights.csv` | Evaluation results shown on the admin pages (copies of `/results`) |
| `smoke_test.py` | Quick check that the release model downloads, verifies and predicts |
| `MODEL_CARD.md`, `DEPLOYMENT_CHECKLIST.md` | Model documentation and release checklist |
| `requirements.txt` | Pinned dependencies |

## Run locally (Python 3.12)

```bash
git clone https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI.git
cd CyberMed-ClinicFlow-AI
python3.12 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
python app/smoke_test.py                                    # optional: downloads and checks the model
streamlit run app/app.py
```

The first start downloads the 87 MB model from the GitHub Release and verifies its SHA-256. An internet connection is
needed once; for offline use put the file in `models/` or set `CLINICFLOW_MODEL_PATH`.

Optional environment variables: `CLINICFLOW_DB` (database file path), `CLINICFLOW_MODEL_CACHE` (download cache folder).

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (public) and make sure Release `v1.0.0` contains `clinicflow_random_forest.joblib`.
2. In Streamlit Community Cloud choose **Create app** (or edit the existing app): repository
   `lamarmohammed2024/CyberMed-ClinicFlow-AI`, branch `main`, main file path `app/app.py`.
3. In **Advanced settings** select **Python 3.12**. Deploy (or reboot the existing app after merging).

## Demo accounts (demonstration only)

| Role | Username | Password |
|---|---|---|
| Clinic Staff | `staff` | `ClinicStaff2026!` |
| Clinic Administrator | `admin` | `ClinicAdmin2026!` |

These credentials are **public** and for demonstration only. They are not production authentication; never reuse them.
After 5 failed sign-ins the form locks for 30 seconds.

## Features

- Staff / administrator roles (administrators additionally see Analytics & Reports, Model Performance, Activity Log).
- **New Prediction:** enter fictional appointment details; the app derives lead time, weekdays, month and weekend flag, then shows a
  **model risk score**, a **risk category**, a **model decision** and a **recommended action**, plus an on-request SHAP explanation.
  Warnings appear for lead times over 179 days, months outside April-June, and neighbourhoods the model has not seen.
- **Appointments:** filter, update status, export CSV (protected against spreadsheet formula injection). Duplicate references are blocked.
- **Overview, Waitlist Support** (planning counts only: nothing is stored or contacted), **Analytics, Model Performance, Activity Log**.
- On first start with an empty database, 8 clearly labelled **synthetic** records (`DEMO-SEED-01` to `-08`) are added so the dashboards are not empty.

## Risk categories (aligned with the 0.50 decision threshold)

| Model risk score | Category | Decision |
|---|---|---|
| below 50% | Low | Likely Attendance |
| 50% to below 70% | Medium | Potential No-show |
| 70% and above | High | Potential No-show |

The score is a model output, **not a calibrated probability**.

## Model results (held-out test set, 2016 Brazilian data)

| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Dummy baseline | 79.81% | n/a | n/a |
| Logistic Regression | 66.36% | 66.45% | 30.81% |
| Random Forest (used) | 62.36% | 73.65% | 37.75% |

Random Forest no-show precision 32.06%, recall 77.24%, F1 45.31%. Random Forest is used because accuracy is misleading on this
imbalanced target (the dummy baseline finds zero no-shows); see `MODEL_CARD.md`.

## Data storage

Appointments and the activity log are stored in a local SQLite file (`app/clinicflow.db`, git-ignored). **On Streamlit Community
Cloud this file is local to the running instance, is shared by all visitors, and is reset when the app reboots or is redeployed.**
It is not suitable for persistent or real patient records. Use fictional or de-identified data only.

## Limitations and responsible use

- Historical Brazilian data from 2016; no temporal, external, prospective, clinical or Saudi-specific validation.
- The model is mostly a lead-time model (removing lead time drops ROC-AUC from 73.65% to 64.00%).
- At the 0.50 threshold about two in three flagged appointments would still have attended (precision 32.06%).
- Never use scores as the sole basis for care, denial, limitation or prioritisation of access.
- Use fictional or de-identified data only; do not enter names, national IDs, phone numbers or contact details.

## Tests

From the repository root: `python -m unittest discover -s tests -v` and `python tests/ui_stub_smoke.py`. See `docs/TEST_REPORT.md`.
