# Model

The trained Random Forest pipeline (`clinicflow_random_forest.joblib`, about 87 MB) is **not stored in Git**.
It is published as an asset of **GitHub Release `v1.0.0`** and downloaded automatically by `app/model_loader.py`.

- Release asset URL: https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI/releases/download/v1.0.0/clinicflow_random_forest.joblib
- Size: 90,713,314 bytes
- SHA-256: `aaf64b20c8a7a53d80746c67925d4a8171d68e5184310ea754672073835627bc` (verified before the file is loaded)
- Decision threshold: 0.50 (`app/decision_threshold.joblib`)

For offline use, place the file in this folder (it is git-ignored) or set `CLINICFLOW_MODEL_PATH`. The checksum is still verified.
Only load model files you trust: joblib files can execute code when loaded.
