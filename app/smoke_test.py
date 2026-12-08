"""Smoke test: download/load the release model and run a sample prediction."""
import pandas as pd
from model_loader import load_model_from_release

features = ["Gender", "Age", "Neighbourhood", "Scholarship", "Hipertension", "Diabetes", "Alcoholism", "Handcap", "LeadTime", "AppointmentWeekday", "AppointmentMonth", "ScheduledWeekday", "IsWeekend"]
sample = {"Gender":"F", "Age":35, "Neighbourhood":"JARDIM DA PENHA", "Scholarship":0, "Hipertension":0, "Diabetes":0, "Alcoholism":0, "Handcap":0, "LeadTime":30, "AppointmentWeekday":2, "AppointmentMonth":6, "ScheduledWeekday":0, "IsWeekend":0}
model = load_model_from_release()
row = pd.DataFrame([sample], columns=features)
probability = float(model.predict_proba(row)[0, 1])
assert 0 <= probability <= 1, probability
assert list(model.classes_) == [0, 1]
print(f"PASS: release model loaded; sample no-show probability = {probability:.4f}")
