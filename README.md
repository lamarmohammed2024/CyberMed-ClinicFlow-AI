# CyberMed: ClinicFlow AI

AI-powered outpatient appointment **no-show risk scoring** and healthcare operations support prototype
(Hackathon Track 3: Healthcare Operations and Health Informatics).

> **DEMO DATA ONLY. NOT FOR REAL PATIENT INFORMATION.** Trained on historical Brazilian appointment data from 2016.
> Not clinically validated; not validated for Saudi clinics.

- **Live app:** https://cybermed-clinicflow-ai-hemfngyn2plytnwrbwngoa.streamlit.app/
- **Application, run and deploy instructions:** [`app/README.md`](app/README.md)
- **Model card (metrics, threshold, limitations):** [`app/MODEL_CARD.md`](app/MODEL_CARD.md)
- **Training notebook (evidence):** [`notebooks/CyberMed_ClinicFlow_AI.ipynb`](notebooks/CyberMed_ClinicFlow_AI.ipynb)
- **Result files:** [`results/`](results/)
- **Trained model:** GitHub Release [`v1.0.0`](https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI/releases/tag/v1.0.0) (see [`models/README.md`](models/README.md))
- **Tests, changelog, test report:** [`tests/`](tests/), [`docs/`](docs/)

## Repository layout

```
app/        Streamlit application, core logic, model loader, metrics CSVs, docs
notebooks/  Original model-development notebook
results/    Evaluation outputs exported from the notebook
models/     Pointer to the model release asset (the 87 MB model is not stored in Git)
tests/      Unit tests and an end-to-end smoke harness
docs/       Changelog, test report, deployment steps
```

## Headline results (Random Forest, held-out 2016 test set)

ROC-AUC 73.65%, PR-AUC 37.75%, accuracy 62.36%, no-show precision 32.06%, recall 77.24%, F1 45.31%.
Logistic Regression: accuracy 66.36%, ROC-AUC 66.45%, PR-AUC 30.81%. Dummy baseline accuracy 79.81% (finds no no-shows).
