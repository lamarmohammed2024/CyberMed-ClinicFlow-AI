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
        self.assertEqual(core.friendly_feature("numerical__LeadTime"), "Days between booking and appointment")
        self.assertEqual(core.friendly_feature("categorical__Neighbourhood_JARDIM DA PENHA"), "Area: Jardim Da Penha")
        self.assertEqual(core.friendly_feature("categorical__Gender_F"), "Sex: Female")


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

    def test_seed_demo_is_labelled_consistent_and_idempotent(self):
        n = self.db.seed_demo(lambda v: core.classify(0.55), today=date(2026, 12, 8))
        self.assertEqual(n, 30)
        df = self.db.list_appointments()
        self.assertTrue((df.is_sample == 1).all())
        self.assertTrue(df.patient_ref.str.startswith("APT-").all())
        self.assertFalse(df.patient_ref.str.contains("seed", case=False).any())
        self.assertEqual(df.patient_ref.nunique(), 30)
        self.assertEqual(len(self.db.list_patients()), 50)
        self.assertEqual(df.groupby("patient_id").patient_name.nunique().max(), 1)   # same identity across visits
        self.assertEqual(int(df.probability.isna().sum()), 4)                       # unassessed samples carry no score
        self.assertEqual(self.db.seed_demo(lambda v: core.classify(0.55)), 0)
        self.assertEqual(self.db.count(), 30)

    def test_legacy_seed_rows_are_replaced_but_staff_rows_kept(self):
        self.add("DEMO-SEED-01"); self.add("MY-OWN-RECORD")
        self.assertEqual(self.db.seed_demo(lambda v: core.classify(0.55), today=date(2026, 12, 8)), 30)
        refs = set(self.db.list_appointments().patient_ref)
        self.assertNotIn("DEMO-SEED-01", refs)
        self.assertIn("MY-OWN-RECORD", refs)
        self.assertEqual(self.db.count(), 31)

    def test_sample_patient_pool(self):
        pool = core.sample_patients()
        self.assertEqual(len(pool), 50)
        self.assertEqual(len({p["patient_id"] for p in pool}), 50)
        self.assertEqual(len({p["full_name"] for p in pool}), 50)
        self.assertEqual(pool, core.sample_patients())   # deterministic
        for name in ("Ahmed Alharbi", "Sara Alqahtani", "Yasmin Omar"):
            self.assertIn(name, {p["full_name"] for p in pool})
        self.assertTrue(all(0 <= p["age"] <= core.MAX_AGE for p in pool))

    def test_unassessed_then_assessed_appointment(self):
        self.db.add_patient({"patient_id": "PT-9001", "full_name": "Test Person", "gender": "F", "age": 30,
                             "neighbourhood": "CENTRO"})
        aid = self.db.add_appointment("APT-T1", self.values, None, self.sch, self.appt, patient_id="PT-9001", sms_received=1)
        row = self.db.list_appointments().iloc[0]
        self.assertTrue(pd.isna(row.probability) and pd.isna(row.risk))
        self.assertEqual(row.patient_name, "Test Person")
        self.assertEqual(int(row.sms_received), 1)
        self.db.assess_appointment(aid, self.result)
        row = self.db.list_appointments().iloc[0]
        self.assertAlmostEqual(row.probability, self.result["score"])
        self.assertEqual(row.risk, self.result["risk"])
        with self.assertRaises(core.DatabaseError):
            self.db.assess_appointment(9999, self.result)

    def test_values_from_row_round_trip(self):
        self.add("APT-RT")
        row = self.db.list_appointments().iloc[0]
        self.assertEqual(core.values_from_row(row), self.values)

    def test_references_and_patient_ids_are_unique(self):
        refs = {self.db.next_reference()}
        self.add(self.db.next_reference()); self.add(self.db.next_reference())
        self.assertEqual(self.db.count(), 2)
        self.assertNotIn(self.db.next_reference(), set(self.db.list_appointments().patient_ref))
        self.assertEqual(self.db.next_patient_id(), "PT-1001")
        self.db.add_patient({"patient_id": "PT-1001", "full_name": "A B", "gender": "M", "age": 5, "neighbourhood": "CENTRO"})
        self.assertEqual(self.db.next_patient_id(), "PT-1002")
        with self.assertRaises(core.DatabaseError):
            self.db.add_patient({"patient_id": "PT-1001", "full_name": "C D", "gender": "M", "age": 5, "neighbourhood": "CENTRO"})

    def test_older_database_is_migrated(self):
        import sqlite3
        path = Path(self.tmp.name) / "old.db"
        con = sqlite3.connect(path)
        con.execute("""CREATE TABLE appointments (id INTEGER PRIMARY KEY AUTOINCREMENT, patient_ref TEXT NOT NULL, gender TEXT NOT NULL,
            age INTEGER NOT NULL, neighbourhood TEXT NOT NULL, scholarship INTEGER NOT NULL, hypertension INTEGER NOT NULL,
            diabetes INTEGER NOT NULL, alcoholism INTEGER NOT NULL, handicap INTEGER NOT NULL, scheduled_date TEXT NOT NULL,
            appointment_date TEXT NOT NULL, lead_time INTEGER NOT NULL, probability REAL, risk TEXT, decision TEXT,
            status TEXT NOT NULL DEFAULT 'Scheduled', recommendation TEXT, created_at TEXT NOT NULL)""")
        con.execute("INSERT INTO appointments(patient_ref,gender,age,neighbourhood,scholarship,hypertension,diabetes,alcoholism,handicap,"
                    "scheduled_date,appointment_date,lead_time,probability,risk,decision,status,recommendation,created_at) "
                    "VALUES('OLD-1','F',30,'CENTRO',0,0,0,0,0,'2026-01-01','2026-01-15',14,0.4,'Low','Likely Attendance','Scheduled','x','2026-01-01')")
        con.commit(); con.close()
        migrated = core.Database(path); migrated.init()
        row = migrated.list_appointments().iloc[0]
        self.assertEqual(row.patient_ref, "OLD-1")
        self.assertEqual(row.patient_name, "Unnamed patient")

    def test_outcome_counts_and_weekday_summary(self):
        df = pd.DataFrame({"status": ["Attended", "Attended", "No-show", "Cancelled", "Scheduled", "Confirmed"],
                           "appointment_date": ["2026-12-07", "2026-12-07", "2026-12-07", "2026-12-08", "2026-12-20", "2026-12-21"]})
        out = core.appointment_outcomes(df)
        self.assertEqual((out["total"], out["attended"], out["missed"], out["cancelled"], out["awaiting"]), (6, 2, 1, 1, 2))
        self.assertAlmostEqual(out["no_show_rate"], 1 / 3)
        self.assertIsNone(core.appointment_outcomes(pd.DataFrame())["no_show_rate"])
        wd = core.weekday_summary(df)
        self.assertEqual(list(wd.Weekday), ["Monday"])
        self.assertEqual(float(wd["Missed rate (%)"].iloc[0]), 33.3)

    def test_describe_factor_uses_the_patients_value(self):
        self.assertEqual(core.describe_factor("numerical__Hipertension", 0), "High blood pressure: No")
        self.assertEqual(core.describe_factor("numerical__Hipertension", 1.0), "High blood pressure: Yes")
        self.assertEqual(core.describe_factor("numerical__LeadTime", 14), "Days between booking and appointment: 14")
        self.assertEqual(core.describe_factor("numerical__AppointmentMonth", 12), "Month of the appointment: December")
        self.assertEqual(core.describe_factor("numerical__AppointmentWeekday", 2), "Weekday of the appointment: Wednesday")
        self.assertEqual(core.describe_factor("categorical__Neighbourhood_JARDIM CAMBURI", 1), "Area: Jardim Camburi")
        self.assertEqual(core.describe_factor("categorical__Neighbourhood_JARDIM CAMBURI", 0), "Area: not Jardim Camburi")
        self.assertEqual(core.describe_factor("numerical__Handcap", 0), "Disability category: none")
        self.assertEqual(core.describe_factor("numerical__Unknown", "x"), "Unknown")

    def test_plain_language_labels(self):
        self.assertEqual(core.status_label("No-show"), "Missed (no-show)")
        self.assertEqual(core.risk_label("High"), "🔴 High risk")
        self.assertEqual(core.risk_label(None), core.NOT_ASSESSED_LABEL)
        self.assertEqual(core.risk_label(float("nan")), core.NOT_ASSESSED_LABEL)
        self.assertEqual(core.decision_label("Likely Attendance"), "Likely to attend")
        self.assertEqual(core.decision_label("Potential No-show"), "May miss the appointment")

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
