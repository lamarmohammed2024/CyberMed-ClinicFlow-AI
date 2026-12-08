"""Smoke test: download/verify/load the release model and run a sample prediction.

Run from the repository root:   python app/smoke_test.py
(or from inside app/:           python smoke_test.py)
Requires an internet connection on first run (downloads the ~87 MB v1.0.0 release asset).
"""
import pandas as pd

import clinicflow_core as core
from model_loader import load_model_from_release

sample = {"Gender": "F", "Age": 35, "Neighbourhood": "JARDIM DA PENHA", "Scholarship": 0, "Hipertension": 0,
          "Diabetes": 0, "Alcoholism": 0, "Handcap": 0, "LeadTime": 30, "AppointmentWeekday": 2,
          "AppointmentMonth": 6, "ScheduledWeekday": 0, "IsWeekend": 0}

model = load_model_from_release()
assert list(model.classes_) == [0, 1], model.classes_
assert list(model.named_steps["preprocessor"].feature_names_in_) == core.FEATURES, "feature order mismatch"
probability = float(model.predict_proba(pd.DataFrame([sample], columns=core.FEATURES))[0, 1])
assert 0 <= probability <= 1, probability
result = core.classify(probability)
print(f"PASS: release model loaded; sample score = {probability:.4f} -> {result['risk']} / {result['decision']}")
print("      (the project notebook recorded 0.54 for this same sample)")
