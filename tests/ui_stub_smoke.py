"""Executes app/app.py end-to-end against a FAKE `streamlit` module, the real model and a real
temporary SQLite database. It proves the page code runs without exceptions through the main
workflows (login, every page, predict, save, status update, export, logout, role guard).

It is NOT a real Streamlit run: nothing is rendered, widget layout/CSS/plotly/SHAP are not exercised.
Run from the repo root:  python tests/ui_stub_smoke.py
"""
import os
import runpy
import sys
import tempfile
import types
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

REPO = Path(__file__).resolve().parent.parent
APP = REPO / "app"
sys.path.insert(0, str(APP))
TMP = tempfile.mkdtemp()
os.environ["CLINICFLOW_DB"] = str(Path(TMP) / "ui.db")


class Stop(BaseException): ...
class Rerun(BaseException): ...


class State(dict):
    __getattr__ = dict.get
    def __setattr__(self, k, v): self[k] = v
    def __delattr__(self, k): del self[k]


def build_streamlit(session):
    st = MagicMock(name="streamlit")
    st.session_state = session["state"]

    def cache(*a, **k):
        def deco(fn):
            memo = {}
            def wrapper(*args):
                if args not in memo:
                    memo[args] = fn(*args)
                return memo[args]
            return wrapper
        return deco(a[0]) if a and callable(a[0]) else deco
    st.cache_resource = cache
    st.cache_data = cache
    I, C = session["inputs"], session["clicks"]
    st.text_input.side_effect = lambda label, value="", **k: I.get(label, value)
    st.number_input.side_effect = lambda label, min_value=None, max_value=None, value=None, **k: I.get(label, value)
    st.selectbox.side_effect = lambda label, options, index=0, **k: I.get(label, list(options)[index])
    st.date_input.side_effect = lambda label, value=None, **k: I.get(label, value)
    st.multiselect.side_effect = lambda label, options, default=None, **k: I.get(label, default or [])
    def radio(label, options, **k):
        options = list(options)
        if label == "MENU":
            st._menu = options
            return next(o for o in options if session["page"] in o)
        return I.get(label, options[0])
    st.radio.side_effect = radio
    st.checkbox.side_effect = lambda label, value=False, **k: I.get(label, value)
    st.tabs.side_effect = lambda labels: [MagicMock() for _ in labels]
    st.form_submit_button.side_effect = lambda label, **k: label in C
    st.button.side_effect = lambda label, **k: label in C
    st._cols = []
    def columns(spec, **k):
        made = [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
        st._cols.extend(made)
        return made
    st.columns.side_effect = columns
    st.stop.side_effect = Stop
    st.rerun.side_effect = Rerun
    return st


def run_script(session, page="Dashboard", inputs=None, clicks=()):
    session["page"], session["inputs"], session["clicks"] = page, inputs or {}, set(clicks)
    for _ in range(6):  # emulate Streamlit re-running after st.rerun()
        st = build_streamlit(session)
        sys.modules["streamlit"] = st
        try:
            runpy.run_path(str(APP / "app.py"), run_name="__main__")
            outcome = "ran"
        except Stop:
            outcome = "stopped"
        except Rerun:
            session["clicks"] = set()
            session["last_st"] = st
            continue
        session["last_st"] = st
        session["clicks"] = set()
        return outcome, st
    raise RuntimeError("rerun loop did not settle")


def metric_calls(st):
    """(label, value) of every st.metric / column.metric call in the run."""
    calls = list(st.metric.call_args_list)
    for col in st._cols:
        calls += col.metric.call_args_list
    return [(c.args[0], c.args[1]) for c in calls]


def texts(st, name):
    return " | ".join(str(c.args[0]) if c.args else "" for c in getattr(st, name).call_args_list)


import pandas as _pd
pd_notna, pd_isna = _pd.notna, _pd.isna
results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(("PASS" if cond else "FAIL"), "-", name, detail)


# plotly / shap are not installed in this sandbox: stub plotly, leave shap missing so the graceful fallback is exercised
for mod in ("plotly", "plotly.express"):
    sys.modules[mod] = MagicMock()

session = {"state": State()}
STAFF = ["Dashboard", "Book an Appointment", "Appointment List", "Waitlist"]
ADMIN = ["Clinic Analytics", "Prediction Model", "Dataset Information", "Activity Log"]

# 1. Login screen, bad password, lockout, good password
out, st = run_script(session)
check("unauthenticated user sees the login screen only", out == "stopped" and "Today's dashboard" not in texts(st, "markdown"))
check("login screen shows the demo-data banner", "DEMO DATA ONLY" in texts(st, "markdown"))
for i in range(5):
    out, st = run_script(session, inputs={"Username": "staff", "Password": "wrong"}, clicks=["Sign in"])
check("wrong password rejected", not session["state"].get("authenticated"))
out, st = run_script(session, inputs={"Username": "staff", "Password": "ClinicStaff2026!"}, clicks=["Sign in"])
check("login blocked during lockout", not session["state"].get("authenticated") and "Too many failed attempts" in texts(st, "error"))
session["state"].pop("lockout_until"); session["state"].pop("failed_logins", None)
out, st = run_script(session, inputs={"Username": "staff", "Password": "ClinicStaff2026!"}, clicks=["Sign in"])
check("staff login succeeds", session["state"].get("authenticated") and session["state"]["role"] == "Clinic Staff")

# 2. Staff pages (the first run loads the REAL model and seeds the DB)
for page in STAFF:
    out, st = run_script(session, page=page)
    check(f"staff page renders without exception: {page}", out == "ran", f"errors={texts(st, 'error')!r}")
menu = " ".join(st._menu)
check("staff menu has the four staff pages and no administration pages", all(p in menu for p in STAFF) and not any(a in menu for a in ADMIN), menu)

from clinicflow_core import Database, default_db_path
db = Database(default_db_path())
patients, appts = db.list_patients(), db.list_appointments()
check("50 fictional sample patients seeded with unique references", len(patients) == 50 and patients.patient_id.is_unique and patients.full_name.is_unique)
check("30 sample appointments seeded and flagged as samples", len(appts) == 30 and (appts.is_sample == 1).all())
check("no technical 'seed' / 'DEMO-SEED' wording in references", not appts.patient_ref.str.contains("SEED|Seed|seed").any() and appts.patient_ref.str.startswith("APT-").all())
check("repeat patients keep the same identity", appts.groupby("patient_id").patient_name.nunique().max() == 1 and appts.patient_id.value_counts().max() == 2)
check("4 sample appointments are unassessed (no invented prediction)", int(appts.probability.isna().sum()) == 4 and int(appts.risk.isna().sum()) == 4)
check("assessed samples carry model categories", set(appts.risk.dropna()) <= {"Low", "Medium", "High"})
out, st = run_script(session, page="Dashboard")
m = dict(metric_calls(st))
check("dashboard shows staff metrics only", set(m) == {"Appointments today", "Coming up in the next 7 days", "Flagged as higher risk", "Not assessed yet"}, str(m))

# 3. Book an existing patient with the model risk check
today = date.today()
form = {"Patient *": "PT-1005", "Appointment date *": today + timedelta(days=30), "Booking date *": today, "SMS reminder received?": "Yes"}
out, st = run_script(session, page="Book an Appointment", inputs=form, clicks=["Book appointment"])
row = db.list_appointments().query("patient_id == 'PT-1005'").sort_values("id").iloc[-1]
check("appointment booked for the chosen existing patient", db.count() == 31 and row.patient_name == db.list_patients().query("patient_id == 'PT-1005'").full_name.iloc[0])
check("booking stored patient reference, SMS flag and an automatic appointment reference", row.patient_id == "PT-1005" and row.sms_received == 1 and row.patient_ref.startswith("APT-") and not row.is_sample)
check("risk check ran with the real model and was stored", pd_notna(row.probability) and row.risk in ("Low", "Medium", "High"))
m = dict(metric_calls(st))
check("booking result shows risk score as a percentage and plain-language level", m.get("Risk of missing the appointment", "").endswith("%") and "risk" in m.get("Risk level", ""), str(m))
check("decision is shown in plain language", m.get("What the model suggests") in ("Likely to attend", "May miss the appointment"))
check("out-of-range month warning shown", "April" in texts(st, "warning"))
check("booking confirmation shown", "booked for" in texts(st, "success"))
out, st = run_script(session, page="Book an Appointment", inputs=form, clicks=["Show explanation"])
check("SHAP failure (shap not installed here) degrades gracefully, no traceback", out == "ran" and "could not be generated" in texts(st, "info") and "Traceback" not in texts(st, "info"))

# 4. Book without the risk check, then run it from the list
form2 = {**form, "Patient *": "PT-1010", "Check the risk of a missed appointment now": False}
out, st = run_script(session, page="Book an Appointment", inputs=form2, clicks=["Book appointment"])
new = db.list_appointments().sort_values("id").iloc[-1]
check("appointment can be booked without assessment", db.count() == 32 and pd_isna(new.probability) and pd_isna(new.risk))
check("unassessed booking tells staff how to run the check", "not been assessed" in texts(st, "info"))
out, st = run_script(session, page="Appointment List", inputs={"Choose an appointment": int(new.id)}, clicks=["Run risk check"])
after = db.list_appointments().query(f"id == {int(new.id)}").iloc[0]
check("risk check from the list stores the real model result", pd_notna(after.probability) and after.risk in ("Low", "Medium", "High"))

# 5. Book a new fictional patient
out, st = run_script(session, page="Book an Appointment",
                     inputs={"Patient": "New patient", "Patient name *": "Test Patient", "Sex *": "Male", "Age *": 52,
                             "Appointment date *": today + timedelta(days=10), "Booking date *": today},
                     clicks=["Book appointment"])
check("new fictional patient registered with the next reference", db.list_patients().patient_id.isin(["PT-1051"]).any() and len(db.list_patients()) == 51)
check("new patient's appointment saved under that patient", (db.list_appointments().patient_id == "PT-1051").sum() == 1)

# 6. Validation
bad = {"Patient": "New patient", "Patient name *": "  "}
out, st = run_script(session, page="Book an Appointment", inputs=bad, clicks=["Book appointment"])
check("empty patient name rejected", "patient's name" in texts(st, "error") and len(db.list_patients()) == 51)
out, st = run_script(session, page="Book an Appointment", inputs={**form, "Appointment date *": today - timedelta(days=3)}, clicks=["Book appointment"])
check("appointment before booking date rejected", "earlier than the scheduled date" in texts(st, "error") and db.count() == 33)
out, st = run_script(session, page="Book an Appointment", inputs={"Patient": "New patient", "Patient name *": "Area Test", "Area *": "Other (not in the model's list)"}, clicks=["Book appointment"])
check("area unknown to the model is disclosed", "not in the training data" in texts(st, "warning"))
out, st = run_script(session, page="Book an Appointment", inputs={**form, "Appointment date *": today + timedelta(days=400)}, clicks=["Book appointment"])
check("lead time beyond training range warns", "179" in texts(st, "warning"))
total = db.count()

# 7. Appointment list: search, status update, export
out, st = run_script(session, page="Appointment List", inputs={"Search by patient name or reference": "sara"})
check("list renders and search works", out == "ran" and st.dataframe.called)
rid = int(db.list_appointments().query("patient_id == 'PT-1051'").id.iloc[0])
out, st = run_script(session, page="Appointment List", inputs={"Choose an appointment": rid, "New status": "Confirmed"}, clicks=["Update status"])
check("status update persisted with a plain-language confirmation", db.list_appointments().query(f"id == {rid}").status.iloc[0] == "Confirmed" and "is now" in texts(st, "success"), texts(st, "success"))
out, st = run_script(session, page="Appointment List")
export = st.download_button.call_args_list[0]
check("CSV export uses friendly column names, not database names", export.args[1].startswith(b"Patient,Patient reference,Appointment reference") and b"patient_ref" not in export.args[1])
staff_made = db.list_appointments().query("is_sample == 0")
check("high risk never changes the recorded status automatically", (staff_made.status.isin(["Scheduled", "Confirmed"])).all() or (staff_made.status != "No-show").all())

# 8. Waitlist
out, st = run_script(session, page="Waitlist")
check("waitlist metrics render", {"People who could be offered a slot", "Upcoming high-risk appointments"} <= set(dict(metric_calls(st))), str(dict(metric_calls(st))))

# 9. Logout clears everything
session["state"]["booking"] = {"x": 1}
out, st = run_script(session, page="Dashboard", clicks=["Sign out"])
check("sign out clears session state", not session["state"].get("authenticated") and "booking" not in session["state"] and "username" not in session["state"])

# 10. Admin pages
out, st = run_script(session, inputs={"Username": "admin", "Password": "ClinicAdmin2026!"}, clicks=["Sign in"])
check("admin login succeeds", session["state"].get("role") == "Clinic Administrator")
for page in STAFF + ADMIN:
    out, st = run_script(session, page=page)
    check(f"admin page renders without exception: {page}", out == "ran", f"errors={texts(st, 'error')!r}")
menu = " ".join(st._menu)
check("admin menu = staff pages + four administration pages", all(p in menu for p in STAFF + ADMIN))
import clinicflow_core as core
out, st = run_script(session, page="Clinic Analytics")
m = dict(metric_calls(st))
exp = core.appointment_outcomes(db.list_appointments())
check("analytics overview numbers match the database",
      m.get("Total appointments") == exp["total"] and m.get("Attended") == exp["attended"] and m.get("Missed (no-show)") == exp["missed"]
      and m.get("Awaiting an outcome") == exp["awaiting"] and m.get("No-show rate") == core.percent(exp["no_show_rate"]), str(m))
check("analytics separates the three data sources", all(t in texts(st, "markdown") for t in ("Sample appointments in this demo (fictional)", "Predictions made by the model inside this app", "Historical dataset (Brazil, 2016)")))
out, st = run_script(session, page="Prediction Model")
m = dict(metric_calls(st))
check("Prediction Model shows documented Random Forest metrics with plain labels",
      m == {"Overall accuracy": "62.36%", "Precision": "32.06%", "Recall": "77.24%", "F1-score": "45.31%", "ROC-AUC": "73.65%", "PR-AUC": "37.75%"}, str(m))
check("metrics come with plain-language explanations", "Out of the appointments that were really missed" in " ".join(str(c.args[0]) for col in st._cols for c in col.caption.call_args_list))
out, st = run_script(session, page="Dataset Information")
check("dataset page discloses Brazil / 2016 / no Saudi validation",
      "Brazil" in str(st.metric.call_args_list + [c for col in st._cols for c in col.metric.call_args_list]) and "Saudi" in texts(st, "warning") and "clinically validated" in texts(st, "warning"))
out, st = run_script(session, page="Activity Log")
check("activity log recorded bookings, risk checks and status updates", {"Login", "Booked appointment", "Ran risk check", "Updated appointment status", "Logout"} <= set(db.list_activity().action))

print(f"\nSUMMARY: {sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
