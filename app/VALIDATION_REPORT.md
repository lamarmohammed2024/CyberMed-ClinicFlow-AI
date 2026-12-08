# ClinicFlow AI — Technical Validation Notes

## Checks completed for this package

| Check | Result | Evidence |
|---|---|---|
| Python syntax compilation | PASS | `app.py`, `model_loader.py`, and `tests/smoke_test.py` compile successfully. |
| Model artifact load | PASS | `tests/smoke_test.py` loads the included trusted pipeline using the compatibility loader. |
| Prediction output range | PASS | Smoke test confirms class-1 probability is between 0 and 1. |
| Sample prediction | PASS | Sample record returns no-show probability 0.5400 in the available validation environment. |
| SHAP local explanation calculation | PASS | Manual check confirmed class-1 SHAP contributions sum to the model output for the supplied sample within floating-point tolerance. |
| ZIP archive integrity | PASS | `unzip -t` reports no archive errors. |

## Not yet completed
- Full interactive browser testing of every Streamlit page.
- End-to-end testing of login, SQLite writes, exports, status changes, and role permissions in a running Streamlit server.
- Deployment test on Streamlit Community Cloud.
- Persistent hosted database configuration.
- Security review for public/production use.

## Model evaluation reported from the project notebook
Random stratified train/test split. Random Forest results at the selected 0.50 threshold: ROC-AUC 0.7365, PR-AUC 0.3775, no-show recall 0.7724, no-show F1 0.4531, accuracy 0.6236.

These are notebook-reported evaluation results, not independent re-evaluation on a new dataset. The model has not been temporally, externally, prospectively, or clinically validated.
