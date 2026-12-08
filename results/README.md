# Results

Evidence files exported from the project notebook: `model_comparison.csv`, `feature_ablation_comparison.csv`,
`feature_importance.csv`, `shap_feature_importance.csv`.

The application reads identical copies from `app/` (so the deployed app folder is self-contained).
`tests/test_core.py` checks that the two sets of copies stay byte-identical. If you change one, change both.
