"""Tests against the REAL trained model (the v1.0.0 release asset).

The model is obtained via model_loader (checksum-verified). If it cannot be obtained
(offline), these tests are SKIPPED, not passed.
"""
import unittest
from datetime import date

import conftest_paths  # noqa: F401
import pandas as pd

import clinicflow_core as core
import model_loader as ml

try:
    MODEL = ml.load_model_from_release()
    SKIP = None
except Exception as exc:  # offline / blocked
    MODEL, SKIP = None, f"model unavailable: {type(exc).__name__}"


@unittest.skipIf(SKIP, SKIP or "")
class RealModelTests(unittest.TestCase):
    def test_pipeline_structure_and_feature_order(self):
        self.assertEqual(list(MODEL.named_steps), ["preprocessor", "classifier"])
        self.assertEqual(list(MODEL.classes_), [0, 1])
        self.assertEqual(list(MODEL.named_steps["preprocessor"].feature_names_in_), core.FEATURES)
        rf = MODEL.named_steps["classifier"]
        self.assertEqual((len(rf.estimators_), rf.max_depth, rf.class_weight), (300, 20, "balanced"))

    def test_sample_prediction_matches_notebook(self):
        sample = dict(Gender="F", Age=35, Neighbourhood="JARDIM DA PENHA", Scholarship=0, Hipertension=0, Diabetes=0,
                      Alcoholism=0, Handcap=0, LeadTime=30, AppointmentWeekday=2, AppointmentMonth=6,
                      ScheduledWeekday=0, IsWeekend=0)
        p = float(MODEL.predict_proba(pd.DataFrame([sample], columns=core.FEATURES))[0, 1])
        self.assertAlmostEqual(p, 0.54, places=2)  # notebook cell 77 recorded 0.54
        r = core.score_values(MODEL, sample)
        self.assertEqual((r["risk"], r["decision"]), ("Medium", "Potential No-show"))

    def test_scores_in_range_and_consistent_for_diverse_inputs(self):
        cats = core.neighbourhood_categories(MODEL)
        self.assertEqual(len(cats), 81)
        seen = set()
        for i, nb in enumerate(cats + [core.UNKNOWN_NEIGHBOURHOOD]):
            appt = date(2016, 5, 2 + (i % 20))
            sch = date(2016, 4, 29 - (i % 3))
            v = core.derive_features("FM"[i % 2], (i * 7) % 116, nb, i % 2, i % 2, (i + 1) % 2, i % 2, i % 5, sch, appt)
            r = core.score_values(MODEL, v)
            self.assertTrue(0 <= r["score"] <= 1)
            self.assertEqual(r["decision"] == "Potential No-show", r["score"] >= 0.5)
            seen.add(r["risk"])
        self.assertGreaterEqual(len(seen), 2, "expected the model to produce more than one risk category")

    def test_extreme_and_out_of_range_inputs_do_not_crash(self):
        for sch, appt in [(date(2026, 12, 8), date(2026, 12, 22)), (date(2016, 1, 1), date(2016, 6, 28)), (date(2016, 5, 2), date(2016, 5, 2))]:
            for age in (0, 115):
                v = core.derive_features("F", age, "NOT A REAL PLACE", 1, 1, 1, 1, 4, sch, appt)
                self.assertTrue(0 <= core.score_values(MODEL, v)["score"] <= 1)

    def test_sample_patient_areas_exist_in_training_data(self):
        cats = set(core.neighbourhood_categories(MODEL))
        areas = {p["neighbourhood"] for p in core.sample_patients()}
        self.assertTrue(areas <= cats, areas - cats)

    def test_sample_data_scores_with_real_model(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            db = core.Database(Path(d) / "t.db"); db.init()
            self.assertEqual(db.seed_demo(lambda v: core.score_values(MODEL, v), today=date(2026, 12, 8)), 30)
            df = db.list_appointments()
            assessed = df[df.probability.notna()]
            self.assertEqual(len(assessed), 26)
            self.assertTrue(assessed.probability.between(0, 1).all())
            self.assertTrue(set(assessed.risk) <= {"Low", "Medium", "High"})
            self.assertEqual(int(df.probability.isna().sum()), 4)


if __name__ == "__main__":
    unittest.main()
