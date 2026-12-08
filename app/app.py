import hmac
import logging
import time
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import clinicflow_core as core
from clinicflow_core import DatabaseError, DuplicateReferenceError
from model_loader import ModelUnavailableError, load_model_from_release

LOGGER = logging.getLogger("clinicflow.app")

ROOT = Path(__file__).parent
THRESHOLD_PATH = ROOT / "decision_threshold.joblib"
RESULTS = ROOT  # metrics CSVs live beside app.py (identical copies are kept in /results as project evidence)
FEATURES = core.FEATURES

st.set_page_config(page_title="ClinicFlow AI", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")

TEAL, NAVY, AMBER, RED = "#0e7c86", "#0b2a3c", "#e89b1e", "#b43c2e"

# ----------------------------- Styling ---------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.block-container {padding-top:1.4rem; padding-bottom:2.5rem; max-width:1400px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0b2a3c 0%,#123e50 100%);}
[data-testid="stSidebar"] * {color:#eef6f8;}
[data-testid="stSidebar"] .stButton>button {background:#eef6f8; border:0;}
[data-testid="stSidebar"] .stButton>button, [data-testid="stSidebar"] .stButton>button * {color:#0b2a3c !important; font-weight:600;}
.hero {padding:1.2rem 1.5rem;border-radius:16px;background:linear-gradient(112deg,#0b2a3c 0%,#0e7c86 100%);color:white;margin-bottom:.9rem;}
.hero h1 {font-family:Manrope,sans-serif;font-weight:800;letter-spacing:-.03em;font-size:1.75rem;margin:0;}
.hero p {opacity:.88;margin:.35rem 0 0;font-size:.98rem;}
.eyebrow {text-transform:uppercase;letter-spacing:.12em;font-size:.7rem;font-weight:700;color:#9fd8de;}
.demo-banner {background:#fff7e8;border:1px solid #f1d49b;color:#7a4a00;border-radius:8px;padding:.35rem .8rem;
  font-weight:600;font-size:.8rem;text-align:center;margin-bottom:.8rem;}
.source-tag {display:inline-block;background:#e6f3f4;color:#0b5560;border-radius:999px;padding:.15rem .7rem;
  font-size:.78rem;font-weight:600;margin:.1rem 0 .5rem;}
.source-tag.sample {background:#fff1dc;color:#7a4a00;}
.source-tag.model {background:#ece8fb;color:#3b2f8f;}
div[data-testid="stMetric"] {background:#f3f8f9;border:1px solid #dbe9eb;padding:12px 15px;border-radius:12px;}
div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] * {color:#3d4f58 !important; font-weight:600;}
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * {color:#0b2a3c !important; font-size:1.35rem;
  white-space:normal !important; overflow:visible !important; text-overflow:clip !important; line-height:1.25;}
div[data-testid="stMetric"] svg {fill:#3d4f58 !important;}
.small-note {font-size:.82rem;color:#667085;}
.stButton>button[kind="primary"], .stFormSubmitButton>button {border-radius:10px;}
</style>
""", unsafe_allow_html=True)


def demo_banner():
    st.markdown('<div class="demo-banner">Demonstration system · every patient and appointment shown is fictional sample data</div>',
                unsafe_allow_html=True)


def source_tag(kind):
    labels = {"history": ("Historical dataset (Brazil, 2016)", ""),
              "sample": ("Sample appointments in this demo (fictional)", "sample"),
              "model": ("Predictions made by the model inside this app", "model")}
    text, css = labels[kind]
    st.markdown(f'<span class="source-tag {css}">Data source: {text}</span>', unsafe_allow_html=True)


# ----------------------------- Database --------------------------------------
@st.cache_resource
def get_db():
    database = core.Database(core.default_db_path())
    database.init()
    return database


try:
    db = get_db()
except DatabaseError as exc:
    demo_banner()
    st.error(f"{exc} If this persists, reboot the app.")
    st.stop()


def db_call(fn, *args, default=None, **kwargs):
    """Run a database call; show a friendly message instead of a traceback on failure."""
    try:
        return fn(*args, **kwargs)
    except DuplicateReferenceError:
        raise
    except DatabaseError as exc:
        st.error(str(exc))
        return default


def log_activity(username, action, details=""):
    try:
        db.log_activity(username, action, details)
    except DatabaseError:
        LOGGER.warning("Could not write activity log entry")


# ----------------------------- Authentication --------------------------------
# DEMONSTRATION-ONLY accounts for a supervised hackathon demo. They are public (shown on the
# login screen and in the README), are not production authentication, and must never be
# reused anywhere. Do not enter real patient information.
ACCOUNTS = {
    "staff": {"password": "ClinicStaff2026!", "role": "Clinic Staff"},
    "admin": {"password": "ClinicAdmin2026!", "role": "Clinic Administrator"},
}
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 30


def login_screen():
    st.markdown('<div class="hero"><div class="eyebrow">OUTPATIENT APPOINTMENT SUPPORT</div><h1>ClinicFlow AI</h1>'
                '<p>See which appointments may be missed, and plan reminders and follow-up.</p></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="demo-banner">{core.DEMO_NOTICE}</div>', unsafe_allow_html=True)
    left, center, right = st.columns([1, 1.05, 1])
    with center:
        st.subheader("Welcome back")
        st.caption("Sign in to the ClinicFlow demonstration workspace.")
        locked_for = int(st.session_state.get("lockout_until", 0) - time.time())
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="staff or admin")
            password = st.text_input("Password", type="password", placeholder="Enter demo password")
            submit = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submit:
            if locked_for > 0:
                st.error(f"Too many failed attempts. Please wait {locked_for} seconds.")
            else:
                key = username.strip().lower()
                account = ACCOUNTS.get(key)
                if account and hmac.compare_digest(password.encode(), account["password"].encode()):
                    st.session_state.clear()
                    st.session_state.authenticated = True
                    st.session_state.username = key
                    st.session_state.role = account["role"]
                    log_activity(key, "Login")
                    st.rerun()
                else:
                    failures = st.session_state.get("failed_logins", 0) + 1
                    st.session_state.failed_logins = failures
                    if failures >= MAX_FAILED_LOGINS:
                        st.session_state.lockout_until = time.time() + LOCKOUT_SECONDS
                        st.session_state.failed_logins = 0
                    st.error("Username or password is incorrect.")
        with st.expander("Demonstration account access"):
            st.warning("Demonstration credentials only. They are public and are not production authentication.")
            st.code("Clinic Staff\nUsername: staff\nPassword: ClinicStaff2026!\n\nClinic Administrator\nUsername: admin\nPassword: ClinicAdmin2026!")
    st.markdown("<p class='small-note' style='text-align:center'>Research prototype · Fictional data only · "
                "Trained on historical Brazilian data (2016); not clinically validated</p>", unsafe_allow_html=True)


if not st.session_state.get("authenticated", False):
    login_screen()
    st.stop()

username = st.session_state.username
role = st.session_state.role
is_admin = role == "Clinic Administrator"


# ----------------------------- Model -----------------------------------------
@st.cache_resource(show_spinner="Loading the trained model (first start can take a minute)...")
def load_model():
    return load_model_from_release()


@st.cache_data
def load_threshold():
    try:
        return float(joblib.load(THRESHOLD_PATH))
    except Exception:
        LOGGER.warning("Threshold file unreadable; using documented threshold %.2f", core.DOCUMENTED_THRESHOLD)
        return core.DOCUMENTED_THRESHOLD


try:
    model = load_model()
    threshold = load_threshold()
except ModelUnavailableError as exc:
    LOGGER.error("Model unavailable: %s", exc)
    demo_banner()
    st.error("The trained model could not be downloaded or verified right now. "
             "This is usually a temporary network problem. Please try again in a moment.")
    if st.button("Try again"):
        st.rerun()
    st.stop()
except Exception:
    LOGGER.exception("Model failed to load")
    demo_banner()
    st.error("The trained model could not be loaded. Please reboot the app; if it persists, "
             "check that the dependency versions in requirements.txt are installed.")
    st.stop()


def score(values):
    return core.score_values(model, values, threshold)


@st.cache_resource
def known_neighbourhoods():
    return core.neighbourhood_categories(model)


# Add the clearly-labelled FICTIONAL sample patients and appointments once, when the database is empty.
if not st.session_state.get("seed_checked"):
    try:
        db.seed_demo(score)
    except Exception:
        LOGGER.warning("Sample data seeding skipped", exc_info=True)
    st.session_state.seed_checked = True


@st.cache_resource
def get_shap_explainer():
    import shap
    return shap.TreeExplainer(model.named_steps["classifier"])


def explain_prediction(values, top_n=6):
    """Local SHAP contributions for the no-show (class 1) score, in percentage points."""
    row = pd.DataFrame([{k: values[k] for k in FEATURES}], columns=FEATURES)
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = preprocessor.get_feature_names_out()
    transformed = pd.DataFrame(transformed, columns=names).astype(float).to_numpy()
    shap_values = np.asarray(get_shap_explainer().shap_values(transformed))
    # SHAP versions differ: older returns (classes, rows, features), newer returns (rows, features, classes).
    if shap_values.ndim == 3 and shap_values.shape[-1] == 2:
        contributions = shap_values[0, :, 1]
    elif shap_values.ndim == 3 and shap_values.shape[0] == 2:
        contributions = shap_values[1, 0, :]
    else:
        raise ValueError(f"Unexpected SHAP output shape: {shap_values.shape}")
    order = sorted(range(len(names)), key=lambda i: abs(float(contributions[i])), reverse=True)[:top_n]
    return pd.DataFrame([{
        "Detail for this appointment": core.describe_factor(names[i], transformed[0][i]),
        "Effect on the risk score": "Raised the score" if contributions[i] > 0 else "Lowered the score",
        "Change (percentage points)": round(float(contributions[i]) * 100, 1),
    } for i in order])


# ----------------------------- Display helpers -------------------------------
def appointment_table(df, columns=None):
    """Plain-language view of saved appointments (internal column names stay in the database)."""
    view = pd.DataFrame({
        "Patient": df.patient_name,
        "Patient reference": df.patient_id.fillna("—"),
        "Appointment reference": df.patient_ref,
        "Appointment date": df.appointment_date,
        "Booking date": df.scheduled_date,
        "Days until appointment": df.lead_time,
        "SMS reminder": df.sms_received.map({1: "Received", 0: "Not received"}),
        "Risk of missing": df.risk.map(core.risk_label),
        "Risk score": df.probability.map(lambda v: core.percent(v) if pd.notna(v) else "—"),
        "Status": df.status.map(core.status_label),
        "Suggested action": df.recommendation.fillna("Run a risk check to get a suggestion."),
        "Record type": df.is_sample.map({1: "Sample (fictional)", 0: "Entered by staff"}),
    })
    return view[columns] if columns else view


def show_table(df, columns=None):
    st.dataframe(appointment_table(df, columns), use_container_width=True, hide_index=True)


def percent_table(df, percent_columns):
    view = df.copy()
    for column in percent_columns:
        if column in view:
            view[column] = view[column].map(lambda v: core.percent(v, 2) if pd.notna(v) else "—")
    return view


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{role.upper()}</div><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)
    demo_banner()
    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])


def bar_chart(df, x, y, title=None, labels=None, color=TEAL, fmt="{:.1f}%"):
    fig = px.bar(df, x=x, y=y, text=df[y].map(lambda v: fmt.format(v)), labels=labels or {}, title=title,
                 color_discrete_sequence=[color])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(margin=dict(t=50 if title else 20, b=10, l=5, r=5), yaxis_title=None, plot_bgcolor="white")
    fig.update_yaxes(showgrid=True, gridcolor="#e9eef0")
    return fig


def show_risk_card(result):
    x, y, z = st.columns(3)
    x.metric("Risk of missing the appointment", core.percent(result["score"]),
             help="The model's estimate from past appointment patterns. It is a score, not an exact chance.")
    y.metric("Risk level", core.risk_label(result["risk"]))
    z.metric("What the model suggests", core.decision_label(result["decision"]))
    st.progress(min(max(result["score"], 0), 1))
    if result["risk"] == "High":
        st.error(f"Suggested action: {result['action']}")
    elif result["risk"] == "Medium":
        st.warning(f"Suggested action: {result['action']}")
    else:
        st.success(f"Suggested action: {result['action']}")
    st.caption("The score supports reminder planning only. It does not decide who is seen, and it never cancels an appointment.")


def explanation_block(key, values):
    """'Why was this appointment flagged?' panel; the SHAP table is computed only on request."""
    store = st.session_state.setdefault("explanations", {})
    with st.expander("Why was this appointment flagged?", expanded=key in store):
        if key not in store:
            if st.button("Show explanation", key=f"explain_{key}"):
                with st.spinner("Working out which details mattered most..."):
                    try:
                        store[key] = explain_prediction(values)
                    except Exception:
                        LOGGER.exception("SHAP explanation failed")
                        store[key] = "unavailable"
                st.rerun()
            else:
                st.caption("Click to see which details moved this appointment's risk score most (takes a few seconds).")
        if isinstance(store.get(key), pd.DataFrame):
            st.caption("These are the details that influenced the score the most. They describe patterns the model "
                       "learned; they are not causes.")
            st.dataframe(store[key], use_container_width=True, hide_index=True)
        elif store.get(key) == "unavailable":
            st.info("The score is available, but the explanation could not be generated in this environment.")


def sign_out():
    log_activity(username, "Logout")
    st.session_state.clear()  # removes the signed-in user and any cached predictions
    st.rerun()


# ----------------------------- Sidebar ---------------------------------------
STAFF_PAGES = {"🏠 Today's Dashboard": "dashboard", "📅 Book an Appointment": "book",
               "📋 Appointment List": "list", "👥 Waitlist Planning": "waitlist"}
ADMIN_PAGES = {"📊 Clinic Analytics": "analytics", "🧠 Prediction Model": "model",
               "📚 Dataset Information": "dataset", "🕑 Activity Log": "log"}
with st.sidebar:
    st.markdown("# 🏥 ClinicFlow AI")
    st.caption("Outpatient appointment support")
    st.divider()
    nav = dict(STAFF_PAGES)
    if is_admin:
        nav.update(ADMIN_PAGES)
    choice = st.radio("MENU", list(nav))
    page = nav[choice]
    if is_admin:
        st.caption("Administrators also see the four administration pages at the end of the menu.")
    st.divider()
    st.markdown(f"**Signed in as:** {username}")
    st.caption(role)
    if st.button("Sign out", use_container_width=True):
        sign_out()

# ----------------------------- Pages -----------------------------------------
if page == "dashboard":
    hero("Today's dashboard", "Who is coming in, who may miss their appointment, and who needs a reminder.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    today = core.clinic_today()
    if data.empty:
        st.info("No appointments yet. Use “Book an Appointment” to add the first one.")
    else:
        awaiting = data[data.status.isin(core.AWAITING_STATUSES)]
        next_week = awaiting[(awaiting.appointment_date >= today.isoformat()) &
                             (awaiting.appointment_date <= (today + timedelta(days=7)).isoformat())]
        flagged = awaiting[awaiting.risk.isin(["Medium", "High"])]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Appointments today", int((data.appointment_date == today.isoformat()).sum()))
        c2.metric("Coming up in the next 7 days", len(next_week))
        c3.metric("Flagged as higher risk", len(flagged), help="Upcoming appointments with a Medium or High risk of being missed.")
        c4.metric("Not assessed yet", int((awaiting.risk.isna()).sum()),
                  help="Upcoming appointments that have not had a risk check yet. Open “Appointment List” to run one.")
        st.subheader("Appointments that need attention")
        st.caption("Upcoming appointments flagged Medium or High risk, soonest first.")
        attention = flagged.sort_values("appointment_date")
        if attention.empty:
            st.success("No upcoming appointments are flagged as higher risk.")
        else:
            show_table(attention.head(10), ["Patient", "Appointment date", "Risk of missing", "Risk score", "Status", "Suggested action"])
        tomorrow = (today + timedelta(days=1)).isoformat()
        st.subheader("Tomorrow's appointments")
        tomorrow_df = awaiting[awaiting.appointment_date == tomorrow]
        if tomorrow_df.empty:
            st.caption("No appointments are booked for tomorrow.")
        else:
            show_table(tomorrow_df, ["Patient", "Risk of missing", "Risk score", "SMS reminder", "Status"])
    st.caption("Risk scores are model estimates for reminder planning, not clinical decisions.")

elif page == "book":
    hero("Book an appointment", "Choose the patient, enter the dates, and optionally check the risk of a missed appointment.")
    st.caption("Fields marked * are required. Everything else is optional.")
    booking = st.session_state.get("booking")
    neighbourhoods = known_neighbourhoods()
    OTHER = "Other (not in the model's list)"
    patients_df = db_call(db.list_patients, default=pd.DataFrame())

    st.subheader("1. Who is the appointment for?")
    mode = st.radio("Patient", ["Existing patient", "New patient"], horizontal=True, key="patient_mode")
    patient = None
    new_patient = None
    if mode == "Existing patient":
        if patients_df.empty:
            st.info("No patients are registered yet. Choose “New patient”.")
        else:
            labels = {r.patient_id: f"{r.full_name} — {r.patient_id}" for r in patients_df.itertuples()}
            chosen_id = st.selectbox("Patient *", list(labels), format_func=lambda i: labels[i], key="chosen_patient")
            patient = patients_df[patients_df.patient_id == chosen_id].iloc[0].to_dict()
            conditions = [n for n, k in (("high blood pressure", "hypertension"), ("diabetes", "diabetes"),
                                         ("alcohol dependence", "alcoholism")) if patient[k]]
            st.caption(f"{core.title_case_area(patient['neighbourhood'])} · age {patient['age']} · "
                       f"{'female' if patient['gender'] == 'F' else 'male'} · "
                       f"{', '.join(conditions) if conditions else 'no conditions on record'}"
                       + (" · fictional sample patient" if patient["is_sample"] else ""))
    else:
        st.caption("Use a fictional name. Do not enter real patient details.")
        a, b, c = st.columns(3)
        with a:
            new_name = st.text_input("Patient name *", max_chars=60, placeholder="e.g. Test Patient")
            new_sex = st.selectbox("Sex *", ["Female", "Male"])
            new_age = st.number_input("Age *", 0, core.MAX_AGE, 35)
        with b:
            if neighbourhoods:
                default_index = neighbourhoods.index("JARDIM DA PENHA") if "JARDIM DA PENHA" in neighbourhoods else 0
                area_choice = st.selectbox("Area *", neighbourhoods + [OTHER], index=default_index,
                                           format_func=lambda n: n if n == OTHER else core.title_case_area(n),
                                           help="The model only knows the areas in its 2016 training data. Pick the closest one, or Other.")
            else:
                area_choice = st.text_input("Area *", "JARDIM DA PENHA")
            new_conditions = st.multiselect("Health conditions on record (optional)",
                                            ["High blood pressure", "Diabetes", "Alcohol dependence"])
        with c:
            new_disability = st.selectbox("Disability category (optional)", [0, 1, 2, 3, 4],
                                          format_func=lambda n: "None" if n == 0 else f"Category {n}",
                                          help="Number of disability categories recorded in the original dataset (0 = none).")
            new_welfare = st.selectbox("Social welfare programme (optional)", ["No", "Yes"],
                                       help="A Brazilian welfare-programme flag that exists in the historical dataset.")
        new_patient = {"full_name": new_name, "gender": "F" if new_sex == "Female" else "M", "age": int(new_age),
                       "neighbourhood": core.UNKNOWN_NEIGHBOURHOOD if area_choice == OTHER else area_choice,
                       "scholarship": int(new_welfare == "Yes"), "hypertension": int("High blood pressure" in new_conditions),
                       "diabetes": int("Diabetes" in new_conditions), "alcoholism": int("Alcohol dependence" in new_conditions),
                       "handicap": int(new_disability), "is_sample": 0}

    st.subheader("2. Appointment details")
    with st.form("book_appointment"):
        a, b = st.columns(2)
        today = core.clinic_today()
        with a:
            appointment = st.date_input("Appointment date *", value=today + timedelta(days=14),
                                        help="The day the patient is expected at the clinic.")
            scheduled = st.date_input("Booking date *", value=today,
                                      help="The day the appointment was made. The gap between the two dates is used by the model.")
        with b:
            sms = st.selectbox("SMS reminder received?", ["No", "Yes"],
                               help="Recorded for the clinic's information. The prediction model does not use this field.")
            run_check = st.checkbox("Check the risk of a missed appointment now", value=True,
                                    help="Uses the trained model. You can also run the check later from the Appointment List.")
        submitted = st.form_submit_button("Book appointment", type="primary", use_container_width=True)

    if submitted:
        subject = patient if mode == "Existing patient" else new_patient
        errors, warns = [], []
        if subject is None:
            errors.append("Please choose a patient first.")
        elif mode == "New patient" and not str(subject["full_name"]).strip():
            errors.append("Please enter the patient's name (use a fictional name).")
        if not errors:
            errors, warns = core.validate_inputs("auto", subject["age"], subject["neighbourhood"], scheduled, appointment, neighbourhoods)
        if errors:
            for message in errors:
                st.error(message)
        else:
            try:
                patient_id = subject["patient_id"] if mode == "Existing patient" else db.next_patient_id()
                if mode == "New patient":
                    db.add_patient({**subject, "patient_id": patient_id})
                    name = subject["full_name"].strip()
                else:
                    name = subject["full_name"]
                vals = core.derive_features(subject["gender"], subject["age"], subject["neighbourhood"], subject["scholarship"],
                                            subject["hypertension"], subject["diabetes"], subject["alcoholism"],
                                            subject["handicap"], scheduled, appointment)
                result = None
                if run_check:
                    try:
                        result = score(vals)
                    except Exception:
                        LOGGER.exception("Scoring failed")
                        st.error("The appointment will be saved, but the model could not assess it. You can retry from the Appointment List.")
                ref = db.next_reference()
                appointment_id = db.add_appointment(ref, vals, result, scheduled, appointment, patient_id=patient_id,
                                                    sms_received=int(sms == "Yes"))
                log_activity(username, "Booked appointment", f"{ref} for {patient_id}")
                st.session_state.booking = {"id": appointment_id, "ref": ref, "name": name, "values": vals,
                                            "result": result, "warnings": warns}
                st.rerun()
            except DuplicateReferenceError:
                st.error("That reference already exists. Please try booking again.")
            except DatabaseError as exc:
                st.error(str(exc))

    if booking:
        st.divider()
        st.success(f"Appointment {booking['ref']} booked for {booking['name']}. It is saved in the Appointment List.")
        for message in booking["warnings"]:
            st.warning(message)
        if booking["result"]:
            st.subheader("Risk of a missed appointment")
            show_risk_card(booking["result"])
            explanation_block(f"booking-{booking['id']}", booking["values"])
        else:
            st.info("This appointment has not been assessed yet. Open “Appointment List” and choose “Run risk check”.")
        if st.button("Book another appointment"):
            del st.session_state["booking"]
            st.rerun()

elif page == "list":
    hero("Appointment list", "Find an appointment, see its risk of being missed, and update what happened.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    if data.empty:
        st.info("No appointments yet. Use “Book an Appointment” to add the first one.")
    else:
        f1, f2, f3 = st.columns([1.2, 1, 1])
        with f1:
            search = st.text_input("Search by patient name or reference", placeholder="e.g. Sara or APT-1004")
        with f2:
            status_options = [core.status_label(s) for s in core.STATUSES]
            status_filter = st.multiselect("Status", status_options, default=status_options)
        with f3:
            risk_options = [core.risk_label(r) for r in ("High", "Medium", "Low")] + [core.NOT_ASSESSED_LABEL]
            risk_filter = st.multiselect("Risk of missing", risk_options, default=risk_options)
        view = data[data.status.map(core.status_label).isin(status_filter) & data.risk.map(core.risk_label).isin(risk_filter)]
        if search.strip():
            needle = search.strip().lower()
            view = view[view.patient_name.str.lower().str.contains(needle, regex=False) |
                        view.patient_ref.str.lower().str.contains(needle, regex=False) |
                        view.patient_id.fillna("").str.lower().str.contains(needle, regex=False)]
        st.caption(f"Showing {len(view)} of {len(data)} appointments. Sample records are fictional demonstration data.")
        show_table(view, ["Patient", "Patient reference", "Appointment date", "Days until appointment", "SMS reminder",
                          "Risk of missing", "Risk score", "Status", "Record type"])
        st.download_button("Download this list (CSV)", core.to_csv_bytes(appointment_table(view)),
                           "clinicflow_appointments.csv", "text/csv")

        st.divider()
        st.subheader("Work with one appointment")
        labels = {int(r.id): f"{r.patient_name} · {r.appointment_date} · {r.patient_ref}" for r in data.itertuples()}
        chosen = st.selectbox("Choose an appointment", list(labels), format_func=lambda i: labels[i])
        row = data[data.id == chosen].iloc[0]
        st.markdown(f"**{row.patient_name}** · appointment on **{row.appointment_date}** · "
                    f"status: **{core.status_label(row.status)}** · SMS reminder: "
                    f"**{'received' if row.sms_received else 'not received'}**")
        if pd.isna(row.probability):
            st.info("This appointment has not been assessed yet.")
            if st.button("Run risk check"):
                try:
                    result = score(core.values_from_row(row))
                    db.assess_appointment(int(chosen), result)
                    log_activity(username, "Ran risk check", f"Record {chosen}")
                    st.session_state.flash = ("success", f"Risk check complete for {row.patient_name}: "
                                              f"{core.risk_label(result['risk'])} ({core.percent(result['score'])}).")
                    st.rerun()
                except DatabaseError as exc:
                    st.error(str(exc))
                except Exception:
                    LOGGER.exception("Scoring failed")
                    st.error("The model could not assess this appointment.")
        else:
            show_risk_card({"score": float(row.probability), "risk": row.risk, "decision": row.decision, "action": row.recommendation})
            explanation_block(f"record-{int(chosen)}", core.values_from_row(row))

        st.markdown("**Update what happened**")
        s1, s2 = st.columns([1, 1])
        with s1:
            new_status = st.selectbox("New status", core.STATUSES, format_func=core.status_label,
                                      index=core.STATUSES.index(row.status) if row.status in core.STATUSES else 0)
        with s2:
            st.write("")
            if st.button("Update status"):
                try:
                    db.update_status(int(chosen), new_status)
                    log_activity(username, "Updated appointment status", f"Record {chosen}: {new_status}")
                    st.session_state.flash = ("success", f"{row.patient_name}'s appointment is now “{core.status_label(new_status)}”.")
                    st.rerun()
                except DatabaseError as exc:
                    st.error(str(exc))
        st.caption("A High risk score never marks a patient as a no-show. Only staff can record the real outcome.")

elif page == "waitlist":
    hero("Waitlist planning", "A simple planning aid for filling slots that may be freed up.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    a, b = st.columns(2)
    with a:
        slots = st.number_input("Slots you may need to fill", min_value=0, max_value=500, value=3)
    with b:
        wait_count = st.number_input("People currently on the waitlist", min_value=0, max_value=1000, value=8)
    high_df = data[(data.risk == "High") & data.status.isin(core.AWAITING_STATUSES)] if not data.empty else pd.DataFrame()
    m1, m2 = st.columns(2)
    m1.metric("People who could be offered a slot", min(int(slots), int(wait_count)))
    m2.metric("Upcoming high-risk appointments", len(high_df))
    st.info("This page is a planning aid only. It does not cancel appointments, contact patients, store a waitlist "
            "or assign slots. The first two numbers are what you type; the third comes from the saved appointments.")
    st.subheader("High-risk appointments to review")
    if high_df.empty:
        st.caption("No upcoming appointments are flagged as high risk.")
    else:
        show_table(high_df, ["Patient", "Appointment date", "Risk score", "Status", "Suggested action"])
    st.subheader("Suggested steps")
    st.markdown("- Confirm the appointment first (a reminder call or message).\n"
                "- Check who on the waitlist can come at short notice.\n"
                "- Have an authorised staff member approve any offer before anyone is contacted.")

elif page == "analytics" and is_admin:
    hero("Clinic analytics", "How appointments are going, and what the historical data shows about missed appointments.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    st.info("Three different kinds of data appear on this page and they are never mixed. Each section is tagged: "
            "**historical dataset** (Brazil, 2016), **sample appointments** (fictional, created for this demo), and "
            "**predictions made by the model** inside this app.")
    tab_a, tab_b = st.tabs(["Appointment overview", "Missed-appointment trends"])

    with tab_a:
        source_tag("sample")
        out = core.appointment_outcomes(data)
        c = st.columns(5)
        c[0].metric("Total appointments", out["total"])
        c[1].metric("Attended", out["attended"])
        c[2].metric("Missed (no-show)", out["missed"])
        c[3].metric("No-show rate", core.percent(out["no_show_rate"]) if out["no_show_rate"] is not None else "—",
                    help="Missed appointments divided by appointments with a recorded outcome (attended + missed).")
        c[4].metric("Awaiting an outcome", out["awaiting"], help="Scheduled or confirmed appointments that have not happened yet.")
        st.caption(f"Cancelled appointments ({out['cancelled']}) are not counted in the no-show rate.")
        if not data.empty:
            status_counts = data.status.map(core.status_label).value_counts().reset_index()
            status_counts.columns = ["Status", "Appointments"]
            fig = bar_chart(status_counts, "Status", "Appointments", "Appointments by status", fmt="{:.0f}")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("What this shows: how many appointments are in each stage, from upcoming to completed.")
        st.markdown("#### Risk checks run by the model")
        source_tag("model")
        assessed = data[data.risk.notna()] if not data.empty else data
        ca, cb, cc = st.columns(3)
        ca.metric("Appointments assessed", len(assessed))
        cb.metric("Not assessed yet", int(data.risk.isna().sum()) if not data.empty else 0)
        cc.metric("Flagged Medium or High", int(assessed.risk.isin(["Medium", "High"]).sum()) if len(assessed) else 0)
        if len(assessed):
            counts = assessed.risk.value_counts().reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
            counts.columns = ["Risk", "Appointments"]
            counts["Risk"] = counts.Risk.map(core.risk_label)
            fig = px.pie(counts, names="Risk", values="Appointments", hole=.55,
                         color_discrete_sequence=["#3d9970", "#e89b1e", "#b43c2e"])
            fig.update_layout(margin=dict(t=10, b=10, l=5, r=5), legend_title="")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("What this shows: how the appointments assessed so far are spread across low, medium and high risk. "
                       "A high-risk flag is a reason to send a reminder, not a prediction that is always right.")
        if not data.empty:
            st.download_button("Download all appointments (CSV)", core.to_csv_bytes(appointment_table(data)),
                               "clinicflow_all_appointments.csv", "text/csv", key="all_appointments")

    with tab_b:
        st.markdown("#### What the historical dataset shows")
        source_tag("history")
        st.caption("About 110,500 appointments from Brazil in 2016. These are patterns in past data, not results from this clinic. "
                   "A pattern is not proof of cause.")
        insight_path = RESULTS / "dataset_no_show_insights.csv"
        if insight_path.exists():
            insights = pd.read_csv(insight_path)
            lead = insights[insights.dimension == "Lead time"]
            age_df = insights[insights.dimension == "Age group"]
            sms = insights[insights.dimension == "SMS received"]
            labels = {"group": "", "no_show_rate_percent": "Missed appointments (%)"}
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**By days between booking and appointment**")
                if not lead.empty:
                    st.plotly_chart(bar_chart(lead, "group", "no_show_rate_percent", labels=labels), use_container_width=True)
                    st.caption("What this shows: same-day appointments are rarely missed (under 5%), while appointments "
                               "booked weeks ahead are missed far more often (over 30%). This is the strongest pattern in the data.")
            with c2:
                st.markdown("**By patient age group**")
                if not age_df.empty:
                    st.plotly_chart(bar_chart(age_df, "group", "no_show_rate_percent", labels=labels), use_container_width=True)
                    st.caption("What this shows: missed appointments were most common among ages 19–30 (about 25%) and least common "
                               "among ages 61–75 (about 15%).")
            st.markdown("**By SMS reminder**")
            if not sms.empty:
                sms = sms.assign(group=sms.group.map({"No SMS": "No SMS reminder", "SMS received": "SMS reminder received"}).fillna(sms.group))
                st.plotly_chart(bar_chart(sms, "group", "no_show_rate_percent", labels=labels), use_container_width=True)
                st.caption("What this shows: in this dataset, patients who received an SMS missed more appointments than those who did not. "
                           "This does not show that SMS reminders cause missed appointments. One possible reason is that reminders were sent mostly "
                           "for appointments booked far ahead, which are already more likely to be missed; the data alone cannot tell.")
            st.download_button("Download historical summary (CSV)", core.to_csv_bytes(insights),
                               "clinicflow_dataset_insights.csv", "text/csv", key="dataset_insights")
        else:
            st.info("The historical summary file is not included in this build.")
        st.markdown("#### Missed appointments by weekday")
        source_tag("sample")
        weekdays = core.weekday_summary(data)
        if weekdays.empty:
            st.caption("No sample appointments have a recorded outcome yet.")
        else:
            weekdays["Weekday"] = pd.Categorical(weekdays.Weekday, categories=core.WEEKDAY_NAMES, ordered=True)
            weekdays = weekdays.sort_values("Weekday")
            st.plotly_chart(bar_chart(weekdays, "Weekday", "Missed rate (%)", color=NAVY), use_container_width=True)
            st.caption("What this shows: the share of completed sample appointments that were missed, by weekday. "
                       "There are only a few sample records per day, so treat this as a demonstration of the chart. "
                       "The historical weekday breakdown is not included in this build.")

elif page == "model" and is_admin:
    hero("Prediction model", "How well the missed-appointment model performs, and what it pays attention to.")
    source_tag("history")
    st.caption("Results below come from the held-out 20% test part of the Brazilian 2016 dataset "
               f"(random split, flag threshold {threshold:.0%}). They are not outcomes from this clinic.")
    try:
        comp = pd.read_csv(RESULTS / "model_comparison.csv")
        rf = comp[comp.Model == "Random Forest"].iloc[0]
        lr = comp[comp.Model == "Logistic Regression"].iloc[0]
        dummy = comp[comp.Model.str.startswith("Dummy")].iloc[0]
    except Exception:
        LOGGER.exception("Could not read model_comparison.csv")
        st.error("The model comparison file could not be read.")
        st.stop()
    tab_a, tab_b, tab_c = st.tabs(["Results at a glance", "Why Random Forest", "Factors influencing predictions"])

    with tab_a:
        st.markdown("#### Selected model: Random Forest")
        explain = {
            "Accuracy": ("Overall accuracy", "Out of all appointments, the share the model classified correctly. Can look good even when the model misses most no-shows."),
            "No-show Precision": ("Precision", "When the model flags an appointment as likely to be missed, how often it was really missed."),
            "No-show Recall": ("Recall", "Out of the appointments that were really missed, how many the model successfully identified."),
            "No-show F1": ("F1-score", "A single number that balances precision and recall."),
            "ROC-AUC": ("ROC-AUC", "How well the model ranks missed appointments above attended ones. 100% is perfect; 50% is no better than chance."),
            "PR-AUC": ("PR-AUC", "Like ROC-AUC, but focused on finding the rarer missed appointments. The no-show rate in the data is about 20%, so 20% is the chance level."),
        }
        keys = list(explain)
        for start in (0, 3):
            cols = st.columns(3)
            for col, key in zip(cols, keys[start:start + 3]):
                col.metric(explain[key][0], core.percent(rf[key], 2))
                col.caption(explain[key][1])
        st.markdown("#### How the three models compare")
        friendly = comp.rename(columns={"Model": "Model", "Accuracy": "Overall accuracy", "No-show Precision": "Precision",
                                        "No-show Recall": "Recall", "No-show F1": "F1-score"})
        friendly["Model"] = friendly.Model.replace({"Dummy Baseline": "Baseline (always predicts “attends”)"})
        st.dataframe(percent_table(friendly, ["Overall accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"]),
                     use_container_width=True, hide_index=True)
        long = friendly.melt(id_vars="Model", value_vars=["Precision", "Recall", "ROC-AUC", "PR-AUC"]).dropna()
        long["value"] = long.value * 100
        fig = px.bar(long, x="variable", y="value", color="Model", barmode="group",
                     color_discrete_sequence=["#9aa5ab", NAVY, TEAL], labels={"variable": "", "value": "Score (%)"})
        fig.update_layout(margin=dict(t=20, b=10, l=5, r=5), plot_bgcolor="white", legend_title="")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("The baseline simply predicts that everyone attends, so it has no precision, recall or AUC to show.")

    with tab_b:
        st.markdown(
            f"- **Accuracy alone is misleading here.** About 80% of appointments are attended, so a baseline that predicts "
            f"“attended” for everyone is {core.percent(dummy['Accuracy'], 2)} accurate, yet it finds **none** of the missed appointments "
            f"(recall {core.percent(dummy['No-show Recall'], 0)}).\n"
            f"- **Random Forest finds more missed appointments.** Recall {core.percent(rf['No-show Recall'], 2)} versus "
            f"{core.percent(lr['No-show Recall'], 2)} for Logistic Regression, with the best ROC-AUC "
            f"({core.percent(rf['ROC-AUC'], 2)} vs {core.percent(lr['ROC-AUC'], 2)}) and PR-AUC "
            f"({core.percent(rf['PR-AUC'], 2)} vs {core.percent(lr['PR-AUC'], 2)}).\n"
            f"- **The trade-off.** Precision is {core.percent(rf['No-show Precision'], 2)}: roughly two in three flagged appointments "
            f"would still have been attended. That is acceptable for a low-cost step such as a reminder, and not for anything that "
            f"limits care.")

    with tab_c:
        try:
            fi = pd.read_csv(RESULTS / "feature_importance.csv")
            shap_df = pd.read_csv(RESULTS / "shap_feature_importance.csv")
            st.markdown("#### What the model pays attention to")
            st.caption("Bigger bars mean the detail has more influence on the model's risk score. "
                       "Influence shows what the model learned from past data, not what causes a missed appointment.")
            shap_df["Detail"] = shap_df["Feature"].map(core.friendly_feature)
            numeric = shap_df.select_dtypes("number").columns.tolist()
            top = shap_df.head(10).sort_values(numeric[0])
            fig = px.bar(top, x=numeric[0], y="Detail", orientation="h", color_discrete_sequence=[TEAL],
                         labels={numeric[0]: "Average influence on the risk score", "Detail": ""})
            fig.update_layout(margin=dict(t=20, b=10, l=5, r=5), plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This is the average effect of each detail across the test appointments (SHAP values). "
                       "The days between booking and appointment matter most by a wide margin, followed by age.")
            fi["Detail"] = fi["Feature"].map(core.friendly_feature)
            st.markdown("#### How much each detail is used by the model (feature importance)")
            fi_num = fi.select_dtypes("number").columns.tolist()
            fig = px.bar(fi.head(10).sort_values(fi_num[0]), x=fi_num[0], y="Detail", orientation="h",
                         color_discrete_sequence=[NAVY], labels={fi_num[0]: "Importance", "Detail": ""})
            fig.update_layout(margin=dict(t=20, b=10, l=5, r=5), plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True)
            st.info("When the “days between booking and appointment” detail is removed, ROC-AUC falls from 73.65% to 64.00%. "
                    "Lead time is therefore the dominant factor.")
        except Exception:
            LOGGER.exception("Could not read feature importance files")
            st.info("Feature importance files could not be read.")
        ablation = RESULTS / "feature_ablation_comparison.csv"
        if ablation.exists():
            with st.expander("Technical details: test without the lead-time feature"):
                st.dataframe(percent_table(pd.read_csv(ablation), ["Accuracy", "ROC-AUC", "PR-AUC", "No-show Recall", "No-show F1"]),
                             use_container_width=True, hide_index=True)
    st.caption("Limits: the model learned from historical Brazilian data from 2016, was tested on a random (not time-ordered) split, "
               "has not been validated on Saudi healthcare data or in clinical use, and its scores are not exact probabilities.")

elif page == "dataset" and is_admin:
    hero("Dataset information", "Where the model's training data comes from, and what that means for this tool.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Origin", "Brazil")
    c2.metric("Collected in", "2016")
    c3.metric("Appointments used", "110,521")
    st.markdown("""
**Source.** The public *Medical Appointment No Shows* dataset (Kaggle): historical outpatient appointments from Brazil.

**What it contains.** Patient age and sex, neighbourhood, whether the patient was in a social welfare programme, three health conditions,
a disability category, the booking date, the appointment date, whether an SMS reminder was sent, and whether the patient attended.
About 20% of the appointments were missed.

**How it was prepared.** Identifiers were removed. Six invalid records were dropped (five with an appointment before booking and one with a negative age).
The model uses 13 details known when an appointment is booked; the SMS field is not used. 80% of the appointments trained the model and
20% were held back to test it.
""")
    st.warning("**What this means for ClinicFlow AI.** The data is historical and comes from Brazil. The model has not been validated with "
               "Saudi healthcare data, and it has not been clinically validated. It is a research prototype for planning reminders, "
               "not a tool for clinical or access decisions.")
    st.markdown("#### The three kinds of data in this app")
    st.dataframe(pd.DataFrame({
        "Data": ["Historical dataset", "Sample appointments", "Model predictions"],
        "What it is": ["The 2016 Brazilian appointments used to train and test the model",
                       "Fictional patients and appointments created for this demonstration",
                       "Risk scores the trained model calculates inside this app"],
        "Where it appears": ["Missed-appointment trends, Prediction model", "Today's dashboard, Appointment list, Clinic analytics overview",
                             "Risk of missing, Risk score, Suggested action"],
    }), use_container_width=True, hide_index=True)
    st.caption("Sample patients and appointments are fictional. Saved data lives on the running app only and is reset when the app restarts.")

elif page == "log" and is_admin:
    hero("Activity log", "Review actions performed in this demonstration.")
    logs = db_call(db.list_activity, default=pd.DataFrame())
    st.dataframe(logs.rename(columns={"id": "No.", "username": "User", "action": "Action",
                                      "details": "Details", "created_at": "Time (Riyadh)"}),
                 use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("<p class='small-note'>ClinicFlow AI is a research prototype using fictional sample data. Its model was trained on historical "
            "Brazilian data from 2016 and has not been clinically validated or validated for Saudi clinics. It supports reminder planning "
            "only and must not be used to decide patient care or access.</p>", unsafe_allow_html=True)
