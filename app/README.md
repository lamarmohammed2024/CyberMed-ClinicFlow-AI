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
| `MODEL_CARD.md`, `VALIDATION_REPORT.md`, `DEPLOYMENT_CHECKLIST.md` | Model documentation, test results and release checklist |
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

## Data storage

Appointments and the activity log are stored in a local SQLite file (`app/clinicflow.db`, git-ignored). **On Streamlit Community
Cloud this file is local to the running instance, is shared by all visitors, and is reset when the app reboots or is redeployed.**
It is not suitable for persistent or real patient records. Use fictional or de-identified data only.

## Limitations

See the root [`README.md`](../README.md) (problem, features, results, limitations and responsible use) and [`MODEL_CARD.md`](MODEL_CARD.md). In short: Brazilian 2016 data, no Saudi/clinical validation, demo data only.

## Tests

From the repository root: `python -m unittest discover -s tests -v` and `python tests/ui_stub_smoke.py`. Results: [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md).
