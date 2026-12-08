# Deployment checklist

- [ ] Repository is public; the branch you deploy contains the `app/` folder.
- [ ] GitHub Release `v1.0.0` is published (not a draft) and has the asset `clinicflow_random_forest.joblib`
      (90,713,314 bytes, SHA-256 `aaf64b20...627bc`).
- [ ] Streamlit Community Cloud: repository `lamarmohammed2024/CyberMed-ClinicFlow-AI`, branch `main`, main file `app/app.py`, **Python 3.12**.
- [ ] `app/requirements.txt` is present (Streamlit installs it automatically).
- [ ] After deploying, open the app and confirm the first start loads (the model downloads once, about 87 MB).
- [ ] Sign in as `staff` and as `admin`; check that the orange "DEMO DATA ONLY" banner shows on every page.
- [ ] New Prediction: assess a fictional appointment, save it, check it appears under Appointments, change its status, export the CSV.
- [ ] Click "Show explanation" once and confirm the SHAP table appears.
- [ ] Admin: open Analytics & Reports, Model Performance (62.36% / 73.65% / 37.75%) and Activity Log.
- [ ] Reboot the app from the Streamlit menu and confirm it starts cleanly (the database resets, demo records are re-seeded).
- [ ] Do not enter real patient identifiers; do not use for clinical decisions.

This is a research prototype. No clinical, temporal, prospective, or Saudi external validation has been performed.
