# Deployment checklist

- [ ] GitHub repository is public and contains the `app/` application files.
- [ ] Latest public GitHub Release contains the asset `clinicflow_random_forest.joblib`.
- [ ] Release asset checksum matches the expected SHA-256 embedded in `model_loader.py`.
- [ ] Streamlit Community Cloud main file path is `app/app.py`.
- [ ] `requirements.txt` is in the same `app/` folder as `app.py`.
- [ ] App startup completes and downloads/caches the model.
- [ ] Staff and admin demo logins work.
- [ ] Test a fictional appointment prediction and inspect SHAP explanation.
- [ ] Verify CSV downloads and appointment workflows.
- [ ] Do not enter real patient identifiers or use for clinical decisions.

This is a research prototype. No clinical, temporal, prospective, or Saudi external validation has been performed.
