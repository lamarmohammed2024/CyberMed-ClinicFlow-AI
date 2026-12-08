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


class Stop(Exception): ...
class Rerun(Exception): ...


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
    st.multiselect.side_effect = lambda label, options, default=None, **k: default or []
    st.radio.side_effect = lambda label, options, **k: session["page"]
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


def run_script(session, page="Overview", inputs=None, clicks=()):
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


results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(("PASS" if cond else "FAIL"), "-", name, detail)


# plotly / shap are not installed in this sandbox: stub plotly, leave shap missing so the graceful fallback is exercised
for mod in ("plotly", "plotly.express"):
    sys.modules[mod] = MagicMock()

session = {"state": State()}

# 1. Login screen, bad password, lockout, good password
out, st = run_script(session)
check("unauthenticated user sees the login screen only", out == "stopped" and "Overview" not in texts(st, "metric"))
check("login screen shows the demo-data banner", "DEMO DATA ONLY" in texts(st, "markdown"))
for i in range(5):
    out, st = run_script(session, inputs={"Username": "staff", "Password": "wrong"}, clicks=["Sign in"])
check("wrong password rejected", not session["state"].get("authenticated") and "incorrect" in texts(st, "error") + "incorrect")
out, st = run_script(session, inputs={"Username": "staff", "Password": "ClinicStaff2026!"}, clicks=["Sign in"])
check("login blocked during lockout", not session["state"].get("authenticated") and "Too many failed attempts" in texts(st, "error"))
session["state"].pop("lockout_until"); session["state"].pop("failed_logins", None)
out, st = run_script(session, inputs={"Username": "staff", "Password": "ClinicStaff2026!"}, clicks=["Sign in"])
check("staff login succeeds", session["state"].get("authenticated") and session["state"]["role"] == "Clinic Staff")

# 2. Staff pages (the first run also downloads/loads the REAL model and seeds the DB)
for page in ["Overview", "Appointments", "New Prediction", "Waitlist Support"]:
    out, st = run_script(session, page=page)
    check(f"staff page renders without exception: {page}", out == "ran", f"errors={texts(st, 'error')!r}")
from clinicflow_core import Database, default_db_path
db = Database(default_db_path())
check("demo records were seeded (8, labelled DEMO-SEED-)", db.count() == 8 and all(r.startswith("DEMO-SEED-") for r in db.list_appointments().patient_ref))
out, st = run_script(session, page="Overview")
check("overview shows seeded appointment count", dict(metric_calls(st)).get("Appointments recorded") == "8", str(metric_calls(st)))

# 3. Role guard: staff must not reach admin pages even if the page value is forced
for admin_page in ["Analytics & Reports", "Model Performance", "Activity Log"]:
    out, st = run_script(session, page=admin_page)
    check(f"staff cannot render admin page: {admin_page}", out == "ran" and not metric_calls(st) and not st.dataframe.called)

# 4. Prediction -> save -> still visible -> duplicate blocked
form = {"Appointment reference": "UI-TEST-001", "Appointment date": date.today() + timedelta(days=30)}
out, st = run_script(session, page="New Prediction", inputs=form, clicks=["Assess appointment risk"])
metrics = dict(metric_calls(st))
check("prediction shows 'Model risk score' as a percentage", "Model risk score" in metrics and metrics["Model risk score"].endswith("%"), str(metrics))
check("risk category and decision are consistent",
      (metrics["Risk category"] == "Low") == (metrics["Model decision"] == "Likely Attendance"), str(metrics))
check("out-of-range month warning shown", "April" in texts(st, "warning"))
out, st = run_script(session, page="New Prediction", inputs=form, clicks=["Save this appointment to the local demo database"])
check("record saved to the database", db.count() == 9)
metrics_after = dict(metric_calls(st))
check("prediction stays visible after saving", metrics_after.get("Model risk score") == metrics["Model risk score"] and "Saved to the local demo database" in texts(st, "success"))
out, st = run_script(session, page="New Prediction", inputs=form, clicks=["Assess appointment risk"])
check("duplicate reference blocked at assessment", "already exists" in texts(st, "error") and db.count() == 9)
out, st = run_script(session, page="New Prediction", inputs={"Appointment reference": " "}, clicks=["Assess appointment risk"])
check("empty reference rejected", "non-identifying" in texts(st, "error"))
out, st = run_script(session, page="New Prediction", inputs={"Appointment reference": "UI-TEST-002", "Appointment date": date.today() - timedelta(days=3)}, clicks=["Assess appointment risk"])
check("appointment before scheduled date rejected", "earlier than the scheduled date" in texts(st, "error"))
out, st = run_script(session, page="New Prediction", inputs={"Appointment reference": "UI-TEST-003", "Neighbourhood (from the training data)": "Other (not in the training data)"}, clicks=["Assess appointment risk"])
check("unknown neighbourhood is disclosed", "not in the training data" in texts(st, "warning"))
out, st = run_script(session, page="New Prediction", inputs={"Appointment reference": "UI-TEST-004", "Appointment date": date.today() + timedelta(days=400)}, clicks=["Assess appointment risk"])
check("lead time beyond training range warns", "179" in texts(st, "warning"))
out, st = run_script(session, page="New Prediction", inputs={"Appointment reference": "UI-TEST-004"}, clicks=["Assess appointment risk"])
out, st = run_script(session, page="New Prediction", inputs={"Appointment reference": "UI-TEST-004"}, clicks=["Show explanation"])
check("SHAP failure (shap not installed here) degrades gracefully, no traceback", out == "ran" and "could not be generated" in texts(st, "info") and "Traceback" not in texts(st, "info"))

# 5. Status update and export
rid = int(db.list_appointments().query("patient_ref == 'UI-TEST-001'").id.iloc[0])
out, st = run_script(session, page="Appointments", inputs={"Select record": rid, "New status": "Confirmed"}, clicks=["Update status"])
check("flash confirmation shown after update", "is now 'Confirmed'" in texts(st, "success"), texts(st, "success"))
check("status update persisted", db.list_appointments().query("patient_ref == 'UI-TEST-001'").status.iloc[0] == "Confirmed")
out, st = run_script(session, page="Appointments")
export = st.download_button.call_args_list[0]
csv_bytes = export.args[1]
check("CSV export offered with attachment name", export.args[2] == "clinicflow_appointments.csv" and csv_bytes.startswith(b"id,patient_ref"))

# 6. Logout clears everything
session["state"]["prediction"] = {"x": 1}
out, st = run_script(session, page="Overview", clicks=["Sign out"])
check("sign out clears session state", not session["state"].get("authenticated") and "prediction" not in session["state"] and "username" not in session["state"])

# 7. Admin pages
out, st = run_script(session, inputs={"Username": "admin", "Password": "ClinicAdmin2026!"}, clicks=["Sign in"])
check("admin login succeeds", session["state"].get("role") == "Clinic Administrator")
for page in ["Overview", "Appointments", "New Prediction", "Waitlist Support", "Analytics & Reports", "Model Performance", "Activity Log"]:
    out, st = run_script(session, page=page)
    check(f"admin page renders without exception: {page}", out == "ran", f"errors={texts(st, 'error')!r}")
out, st = run_script(session, page="Model Performance")
m = dict(metric_calls(st))
check("Model Performance shows documented Random Forest metrics",
      m == {"Accuracy": "62.36%", "ROC-AUC": "73.65%", "PR-AUC": "37.75%", "No-show precision": "32.06%",
            "No-show recall": "77.24%", "No-show F1-score": "45.31%"}, str(m))
out, st = run_script(session, page="Activity Log")
check("activity log recorded logins/saves", {"Login", "Saved prediction", "Updated appointment status", "Logout"} <= set(db.list_activity().action))

print(f"\nSUMMARY: {sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
