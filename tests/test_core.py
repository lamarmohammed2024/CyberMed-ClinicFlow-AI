"""Unit tests for clinicflow_core (scoring bands, validation, CSV safety, database).

Run from the repository root:  python -m unittest discover -s tests -v
"""
import csv
import hashlib
import sqlite3
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import conftest_paths  # noqa: F401
import joblib
import pandas as pd

import clinicflow_core as core

REPO = conftest_paths.REPO
APP = conftest_paths.APP


class StubModel:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, row):
        assert list(row.columns) == core.FEATURES
        return [[1 - self.p, self.p]]


class ClassifyTests(unittest.TestCase):
    def test_boundaries(self):
        cases = {0.0: ("Low", "Likely Attendance"), 0.39999: ("Low", "Likely Attendance"),
                 0.40: ("Low", "Likely Attendance"), 0.49999: ("Low", "Likely Attendance"),
                 0.50: ("Medium", "Potential No-show"), 0.69999: ("Medium", "Potential No-show"),
                 0.70: ("High", "Potential No-show"), 1.0: ("High", "Potential No-show")}
        for p, (risk, decision) in cases.items():
            r = core.classify(p)
            self.assertEqual((r["risk"], r["decision"]), (risk, decision), p)

    def test_risk_never_contradicts_decision_over_full_range(self):
        for i in range(0, 1001):
            p = i / 1000
            r = core.classify(p, 0.50)
            flagged = r["decision"] == "Potential No-show"
            self.assertEqual(flagged, p >= 0.50, p)
            self.assertEqual(flagged, r["risk"] in ("Medium", "High"), p)

    def test_actions_match_risk(self):
        self.assertIn("standard reminder", core.classify(0.1)["action"].lower())
        self.assertIn("confirmation reminder", core.classify(0.55)["action"].lower())
        self.assertIn("waitlist", core.classify(0.9)["action"].lower())
        self.assertIn("optional", core.classify(0.45)["action"].lower())
        self.assertNotIn("optional", core.classify(0.10)["action"].lower())

    def test_invalid_scores_rejected(self):
        for bad in (-0.01, 1.01, float("nan"), None):
            with self.assertRaises(ValueError):
                core.classify(bad)

    def test_threshold_above_high_band_stays_consistent(self):
        r = core.classify(0.72, threshold=0.80)
        self.assertEqual(r["decision"] == "Potential No-show", r["risk"] in ("Medium", "High"))

    def test_score_values_uses_class_one_probability(self):
        v = core.derive_features("F", 35, "X", 0, 0, 0, 0, 0, date(2016, 5, 2), date(2016, 5, 16))
        self.assertAlmostEqual(core.score_values(StubModel(0.61), v)["score"], 0.61)


class FeatureTests(unittest.TestCase):
    def test_derive_features_order_and_values(self):
        v = core.derive_features("F", 35, "  jardim da penha ", 0, 1, 0, 0, 2, date(2026, 12, 8), date(2026, 12, 22))
        self.assertEqual(list(v), core.FEATURES)
        self.assertEqual(v["LeadTime"], 14)
        self.assertEqual(v["Neighbourhood"], "JARDIM DA PENHA")
        self.assertEqual(v["AppointmentMonth"], 12)
        self.assertEqual(v["Hipertension"], 1)
        self.assertEqual(v["Handcap"], 2)

    def test_weekend_flag(self):
        sat = core.derive_features("M", 40, "X", 0, 0, 0, 0, 0, date(2026, 12, 10), date(2026, 12, 12))
        self.assertEqual((sat["AppointmentWeekday"], sat["IsWeekend"]), (5, 1))
        thu = core.derive_features("M", 40, "X", 0, 0, 0, 0, 0, date(2026, 12, 8), date(2026, 12, 10))
        self.assertEqual((thu["AppointmentWeekday"], thu["IsWeekend"]), (3, 0))

    def test_friendly_labels(self):
        self.assertEqual(core.friendly_feature("numerical__LeadTime"), "Lead time (days)")
        self.assertEqual(core.friendly_feature("categorical__Neighbourhood_JARDIM DA PENHA"), "Neighbourhood: Jardim Da Penha")
        self.assertEqual(core.friendly_feature("categorical__Gender_F"), "Gender: F")


class ValidationTests(unittest.TestCase):
    TODAY = date(2016, 5, 10)
    KNOWN = ["CENTRO", "JARDIM DA PENHA"]

    def v(self, ref="DEMO-1", age=30, nb="CENTRO", sch=date(2016, 5, 10), appt=date(2016, 5, 20)):
        return core.validate_inputs(ref, age, nb, sch, appt, self.KNOWN, today=self.TODAY)

    def test_clean_input_has_no_messages(self):
        self.assertEqual(self.v(), ([], []))

    def test_blocking_errors(self):
        self.assertTrue(self.v(ref="  ")[0])
        self.assertTrue(self.v(ref="x" * 41)[0])
        self.assertTrue(self.v(nb="")[0])
        self.assertTrue(self.v(age=116)[0])
        self.assertTrue(self.v(age=-1)[0])
        self.assertTrue(self.v(sch=date(2016, 5, 20), appt=date(2016, 5, 10))[0])

    def test_warnings(self):
        self.assertTrue(any("179" in w for w in self.v(appt=date(2016, 5, 10) + timedelta(days=200))[1]))
        self.assertTrue(any("April" in w for w in self.v(sch=date(2026, 12, 8), appt=date(2026, 12, 22))[1]))
        self.assertTrue(any("neighbourhood" in w.lower() for w in self.v(nb="RIYADH")[1]))
        self.assertTrue(any("past" in w for w in self.v(sch=date(2016, 5, 1))[1]))


class CsvSafetyTests(unittest.TestCase):
    def test_dangerous_cells_are_prefixed(self):
        for s in ("=1+1", "+1", "-1+2", "@SUM(A1)", "\t=1", "\r=1", '=HYPERLINK("http://x")'):
            self.assertEqual(core.sanitize_csv_cell(s), "'" + s)

    def test_safe_cells_unchanged(self):
        for v in ("DEMO-001", "2026-12-22", "", 5, -3, 0.5, None):
            self.assertEqual(core.sanitize_csv_cell(v) if v is not None else None, v)

    def test_dataframe_export(self):
        df = pd.DataFrame({"patient_ref": ["=cmd|' /C calc'!A0", "OK-1", "-5+5", "@x"], "age": [1, 2, 3, 4]})
        rows = list(csv.reader(core.to_csv_bytes(df).decode().splitlines()))
        self.assertEqual([r[0] for r in rows[1:]], ["'=cmd|' /C calc'!A0", "OK-1", "'-5+5", "'@x"])
        self.assertEqual(df.patient_ref[0], "=cmd|' /C calc'!A0", "original frame must not be mutated")


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "t.db"
        self.db = core.Database(self.path)
        self.db.init()
        self.appt = date(2026, 12, 22)
        self.sch = date(2026, 12, 8)
        self.values = core.derive_features("F", 35, "CENTRO", 0, 0, 0, 0, 0, self.sch, self.appt)
        self.result = core.classify(0.54)

    def tearDown(self):
        self.tmp.cleanup()

    def add(self, ref):
        return self.db.add_appointment(ref, self.values, self.result, self.sch, self.appt)

    def test_init_is_idempotent(self):
        self.db.init(); self.db.init()
        names = {r[0] for r in sqlite3.connect(self.path).execute("select name from sqlite_master")}
        self.assertTrue({"appointments", "activity"} <= names)

    def test_save_and_retrieve(self):
        rid = self.add("DEMO-001")
        df = self.db.list_appointments()
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual((int(row.id), row.patient_ref, row.risk, row.decision, row.status),
                         (rid, "DEMO-001", "Medium", "Potential No-show", "Scheduled"))
        self.assertAlmostEqual(row.probability, 0.54)
        self.assertEqual((row.scheduled_date, row.appointment_date, int(row.lead_time)), ("2026-12-08", "2026-12-22", 14))

    def test_duplicate_references_rejected_case_insensitively(self):
        self.add("DEMO-001")
        for dup in ("DEMO-001", "demo-001", "  Demo-001  "):
            with self.assertRaises(core.DuplicateReferenceError):
                self.add(dup)
        self.assertEqual(self.db.count(), 1)

    def test_status_update(self):
        rid = self.add("DEMO-001")
        for status in core.STATUSES:
            self.db.update_status(rid, status)
            self.assertEqual(self.db.list_appointments().iloc[0].status, status)
        with self.assertRaises(ValueError):
            self.db.update_status(rid, "Bogus")
        with self.assertRaises(core.DatabaseError):
            self.db.update_status(9999, "Confirmed")

    def test_sql_injection_is_stored_literally(self):
        evil = "x'); DROP TABLE appointments;--"
        self.add(evil)
        self.assertEqual(self.db.list_appointments().iloc[0].patient_ref, evil)
        self.assertEqual(self.db.count(), 1)

    def test_activity_log(self):
        self.db.log_activity("staff", "Login"); self.db.log_activity("admin", "Logout", "x")
        logs = self.db.list_activity()
        self.assertEqual(list(logs.action), ["Logout", "Login"])

    def test_seed_demo_is_labelled_and_idempotent(self):
        n = self.db.seed_demo(lambda v: core.classify(0.55), today=date(2026, 12, 8))
        self.assertEqual(n, 8)
        refs = list(self.db.list_appointments().patient_ref)
        self.assertTrue(all(r.startswith("DEMO-SEED-") for r in refs))
        self.assertEqual(self.db.seed_demo(lambda v: core.classify(0.55)), 0)
        self.assertEqual(self.db.count(), 8)

    def test_unusable_database_path_gives_friendly_error(self):
        bad = core.Database(Path(self.tmp.name) / "no_such_dir" / "x.db")
        with self.assertRaises(core.DatabaseError) as ctx:
            bad.init()
        self.assertNotIn("Traceback", str(ctx.exception))
        self.assertNotIn(self.tmp.name, str(ctx.exception))


class ProjectFileConsistencyTests(unittest.TestCase):
    DOCUMENTED = {"Dummy Baseline": (79.81, None, None), "Logistic Regression": (66.36, 66.45, 30.81),
                  "Random Forest": (62.36, 73.65, 37.75)}

    def test_metrics_match_documented_results(self):
        rows = {r["Model"]: r for r in csv.DictReader(open(APP / "model_comparison.csv"))}
        for model, (acc, roc, pr) in self.DOCUMENTED.items():
            r = rows[model]
            self.assertEqual(round(float(r["Accuracy"]) * 100, 2), acc)
            self.assertEqual(round(float(r["ROC-AUC"]) * 100, 2) if r["ROC-AUC"] else None, roc)
            self.assertEqual(round(float(r["PR-AUC"]) * 100, 2) if r["PR-AUC"] else None, pr)
        rf = rows["Random Forest"]
        self.assertEqual([round(float(rf[k]) * 100, 2) for k in ("No-show Precision", "No-show Recall", "No-show F1")],
                         [32.06, 77.24, 45.31])

    def test_threshold_file_is_documented_value(self):
        self.assertEqual(float(joblib.load(APP / "decision_threshold.joblib")), core.DOCUMENTED_THRESHOLD)

    def test_results_copies_match_app_copies(self):
        for name in ("model_comparison.csv", "feature_ablation_comparison.csv", "feature_importance.csv", "shap_feature_importance.csv"):
            a = hashlib.sha256((APP / name).read_bytes()).hexdigest()
            b = hashlib.sha256((REPO / "results" / name).read_bytes()).hexdigest()
            self.assertEqual(a, b, name)

    def test_requirements_pin_every_package(self):
        lines = [l.strip() for l in (APP / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
        self.assertTrue(lines and all("==" in l for l in lines), lines)


if __name__ == "__main__":
    unittest.main()
