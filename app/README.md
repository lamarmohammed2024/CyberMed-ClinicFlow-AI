# ClinicFlow AI — CyberMed

AI-assisted outpatient appointment no-show prediction and operations-support prototype for Hackathon Track 3.1.

## Deploy on Streamlit Community Cloud

1. Keep this application directory in the public GitHub repository.
2. The large Random Forest model is stored as a GitHub Release asset, not committed to the source tree.
3. Create a Streamlit Community Cloud app using this repository, branch `main`, and main file path `app/app.py`.
4. The app downloads `clinicflow_random_forest.joblib` from the repository's latest public GitHub Release on first startup and verifies its SHA-256 checksum before loading it.

The small `decision_threshold.joblib` and CSV insight files are stored beside `app.py` in this deployment layout. This matches the GitHub browser uploader's flat file upload behavior.

## Demo access
- Staff: `staff` / `ClinicStaff2026!`
- Administrator: `admin` / `ClinicAdmin2026!`

These are public demonstration credentials only, not production authentication.

## Features
- Staff and administrator demonstration roles
- Appointment risk prediction with the original 13 model features
- Per-appointment SHAP explanation and global feature insights
- Local SQLite appointment and activity records
- Appointment status updates, CSV export, and waitlist planning support
- Historical dataset insights, model comparison, feature ablation, and feature importance
- Original Colab notebook retained as `notebooks_reference.ipynb`

## Model and data facts
- Dataset: Kaggle Medical Appointment No Shows, Brazil, 2016.
- Original dataset: 110,527 records; cleaned analysis dataset: 110,521 records.
- Random Forest test metrics: ROC-AUC 0.7365, PR-AUC 0.3775, no-show recall 0.7724, and F1 0.4531 at threshold 0.50.
- SMS receipt is shown as an observational association, not a causal effect.

## Limitations and safe use
- The data is historical Brazilian data from 2016, not Saudi clinic data.
- No temporal, external, prospective, or clinical validation has been completed. This is a hackathon research prototype, not a clinically validated product.
- Do not use predictions as the sole basis for care, patient prioritization, denial, or access decisions.
- Use fictional or de-identified demonstration data only. Do not enter patient names, national IDs, phone numbers, or other identifiers.
- SQLite storage on Streamlit hosting may be ephemeral. Do not treat it as a persistent production database.
- Demo credentials are visible in the source and must never be reused for production.

## Local run
Use Python 3.11 and install `requirements.txt`, then run:

```bash
streamlit run app.py
```

The model loader downloads the public release asset on first use. An internet connection is required.
