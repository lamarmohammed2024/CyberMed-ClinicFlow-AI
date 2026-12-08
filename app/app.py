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

# ----------------------------- Styling ---------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.block-container {padding-top:1.6rem; padding-bottom:2.5rem; max-width:1500px;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#17152c 0%,#22213d 100%);}
[data-testid="stSidebar"] * {color:#f7f5ff;}
.hero {padding:1.45rem 1.65rem;border-radius:20px;background:linear-gradient(112deg,#241d42 0%,#315f69 100%);color:white;margin-bottom:1.1rem;}
.hero h1 {font-family:Manrope,sans-serif;font-weight:800;letter-spacing:-.04em;font-size:2rem;margin:0;}
.hero p {opacity:.86;margin:.4rem 0 0;font-size:1rem;}
.eyebrow {text-transform:uppercase;letter-spacing:.13em;font-size:.72rem;font-weight:700;color:#8d7bd4;}
.demo-banner {background:#fff4e5;border:1px solid #f5c26b;color:#7a4a00;border-radius:10px;padding:.55rem .9rem;
  font-weight:700;font-size:.85rem;letter-spacing:.04em;text-align:center;margin-bottom:.9rem;}
div[data-testid="stMetric"] {background:#f5f3fb;border:1px solid #e9e4f3;padding:14px 16px;border-radius:15px;}
div[data-testid="stMetricLabel"] {color:#5d5871;}
div[data-testid="stMetricValue"] {color:#27213f; font-size:1.6rem; white-space:normal;}
section[data-testid="stSidebar"] .stRadio label {padding:4px 0;}
.small-note {font-size:.83rem;color:#667085;}
.stButton>button[kind="primary"], .stFormSubmitButton>button {border-radius:10px;}
</style>
""", unsafe_allow_html=True)


def demo_banner():
    st.markdown(f'<div class="demo-banner">{core.DEMO_NOTICE}</div>', unsafe_allow_html=True)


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
    st.markdown('<div class="hero"><div class="eyebrow" style="color:#c9c0ff">OUTPATIENT OPERATIONS INTELLIGENCE</div><h1>ClinicFlow AI</h1><p>Turn appointment risk signals into practical clinic follow-up.</p></div>', unsafe_allow_html=True)
    demo_banner()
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
    st.markdown("<p class='small-note' style='text-align:center'>Research prototype • Fictional or de-identified data only • No real patient information</p>", unsafe_allow_html=True)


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


# Seed clearly-labelled synthetic records once, when the database is empty.
if not st.session_state.get("seed_checked"):
    try:
        db.seed_demo(score)
    except Exception:
        LOGGER.warning("Demo seeding skipped", exc_info=True)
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
    pairs = sorted(zip(names, contributions), key=lambda item: abs(float(item[1])), reverse=True)[:top_n]
    return pd.DataFrame([{
        "Factor": core.friendly_feature(name),
        "Effect on score": "Raises the score" if c > 0 else "Lowers the score",
        "Change (percentage points)": round(float(c) * 100, 1),
    } for name, c in pairs])


# ----------------------------- Display helpers -------------------------------
APPT_COLUMNS = {
    "id": "ID", "patient_ref": "Reference", "appointment_date": "Appointment date",
    "lead_time": "Lead time (days)", "probability": "Model risk score", "risk": "Risk category",
    "decision": "Model decision", "status": "Status", "recommendation": "Recommended action",
}


def show_appointments(df, columns):
    view = df[columns].copy()
    if "probability" in view:
        view["probability"] = view["probability"].map(core.percent)
    st.dataframe(view.rename(columns=APPT_COLUMNS), use_container_width=True, hide_index=True)


def percent_table(df, percent_columns):
    view = df.copy()
    for column in percent_columns:
        if column in view:
            view[column] = view[column].map(lambda v: core.percent(v, 2) if pd.notna(v) else "—")
    return view


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow" style="color:#c9c0ff">CLINICFLOW AI / {role.upper()}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)
    demo_banner()
    flash = st.session_state.pop("flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])


def sign_out():
    log_activity(username, "Logout")
    st.session_state.clear()  # removes the signed-in user and any cached predictions
    st.rerun()


# ----------------------------- Sidebar ---------------------------------------
with st.sidebar:
    st.markdown("# 🏥 ClinicFlow AI")
    st.caption("Outpatient appointment support")
    st.divider()
    pages = ["Overview", "Appointments", "New Prediction", "Waitlist Support"]
    if is_admin:
        pages += ["Analytics & Reports", "Model Performance", "Activity Log"]
    page = st.radio("WORKSPACE", pages)
    st.divider()
    st.markdown(f"**Signed in as:** {username}")
    st.caption(role)
    if st.button("Sign out", use_container_width=True):
        sign_out()
    st.caption("Hackathon research prototype • demo data only")

# ----------------------------- Pages -----------------------------------------
if page == "Overview":
    hero("Good day. Here's your clinic overview.", "A clear view of appointment activity and follow-up priorities.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    total = len(data)
    scheduled_count = int((data.status == "Scheduled").sum()) if total else 0
    high = int((data.risk == "High").sum()) if total else 0
    avg = float(data.probability.mean()) if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Appointments recorded", f"{total:,}")
    c2.metric("Currently scheduled", f"{scheduled_count:,}")
    c3.metric("High-risk (score ≥ 70%)", f"{high:,}")
    c4.metric("Average model risk score", core.percent(avg) if total else "—")
    if total and data.patient_ref.str.startswith("DEMO-SEED-").any():
        st.info("Records starting with DEMO-SEED- are clearly labelled synthetic demonstration records.")
    l, r = st.columns([1.35, 1])
    with l:
        st.subheader("Recent appointments")
        if total:
            show_appointments(data.head(8), ["patient_ref", "appointment_date", "risk", "probability", "status"])
        else:
            st.info("No appointments have been entered yet. Start with New Prediction.")
        tomorrow = (core.clinic_today() + timedelta(days=1)).isoformat()
        tomorrow_data = data[(data.appointment_date == tomorrow) & (data.status.isin(["Scheduled", "Confirmed"]))] if total else pd.DataFrame()
        st.subheader("Tomorrow's follow-up list")
        if len(tomorrow_data):
            show_appointments(tomorrow_data, ["patient_ref", "probability", "risk", "recommendation"])
        else:
            st.caption("No saved appointments for tomorrow yet.")
    with r:
        st.subheader("Risk distribution")
        if total:
            counts = data.risk.value_counts().reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
            counts.columns = ["Risk", "Appointments"]
            fig = px.pie(counts, names="Risk", values="Appointments", hole=.62)
            fig.update_layout(margin=dict(t=10, b=10, l=5, r=5), legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk distribution will appear once appointment predictions are saved.")
    st.caption("Model risk scores are estimates from a historical Brazilian dataset (2016), not clinical determinations.")

elif page == "New Prediction":
    hero("New appointment assessment", "Enter appointment details. ClinicFlow calculates date-derived model features automatically.")
    st.warning("Use fictional or de-identified data only. Do not enter patient names, national IDs, phone numbers, or contact details.")
    neighbourhoods = known_neighbourhoods()
    OTHER = "Other (not in the training data)"
    with st.form("new_prediction"):
        a, b, c = st.columns(3)
        with a:
            ref = st.text_input("Appointment reference", placeholder="e.g. DEMO-001", max_chars=40,
                                help="A fictional, non-identifying code. It must be unique.")
            gender = st.selectbox("Gender", ["F", "M"])
            age = st.number_input("Age", 0, core.MAX_AGE, 35)
            if neighbourhoods:
                default_index = neighbourhoods.index("JARDIM DA PENHA") if "JARDIM DA PENHA" in neighbourhoods else 0
                choice = st.selectbox("Neighbourhood (from the training data)", neighbourhoods + [OTHER], index=default_index,
                                      help="The model only knows the neighbourhoods of the 2016 Brazilian dataset.")
                neighbourhood = core.UNKNOWN_NEIGHBOURHOOD if choice == OTHER else choice
            else:
                neighbourhood = st.text_input("Neighbourhood", "JARDIM DA PENHA")
        with b:
            today = core.clinic_today()
            scheduled = st.date_input("Scheduled date (when it was booked)", value=today)
            appointment = st.date_input("Appointment date", value=today + timedelta(days=14))
            scholarship = st.selectbox("Social-programme indicator (Bolsa Família, dataset-specific)", [0, 1],
                                       format_func=lambda x: "Yes" if x else "No",
                                       help="A Brazilian social-welfare programme flag present in the original dataset.")
            handicap = st.selectbox("Disability category (original dataset coding 0–4)", [0, 1, 2, 3, 4],
                                    help="The dataset's 'Handcap' field: 0 = none; higher numbers = more disabilities recorded.")
        with c:
            hypertension = st.selectbox("Hypertension", [0, 1], format_func=lambda x: "Yes" if x else "No")
            diabetes = st.selectbox("Diabetes", [0, 1], format_func=lambda x: "Yes" if x else "No")
            alcoholism = st.selectbox("Alcoholism", [0, 1], format_func=lambda x: "Yes" if x else "No")
            st.caption("Lead time, weekdays, month and weekend status are calculated from the dates.")
        submitted = st.form_submit_button("Assess appointment risk", type="primary", use_container_width=True)

    if submitted:
        errors, warns = core.validate_inputs(ref, age, neighbourhood, scheduled, appointment, neighbourhoods)
        if not errors:
            try:
                if db.reference_exists(ref):
                    errors.append("That appointment reference already exists. Please use a different reference.")
            except DatabaseError as exc:
                errors.append(str(exc))
        if errors:
            for message in errors:
                st.error(message)
        else:
            vals = core.derive_features(gender, age, neighbourhood, scholarship, hypertension, diabetes,
                                        alcoholism, handicap, scheduled, appointment)
            try:
                result = score(vals)
            except Exception:
                LOGGER.exception("Scoring failed")
                st.error("The model could not score this appointment. Please check the inputs and try again.")
            else:
                st.session_state.prediction = {"ref": ref.strip(), "values": vals, "result": result,
                                               "scheduled": scheduled, "appointment": appointment,
                                               "warnings": warns, "saved_id": None, "explanation": None}

    pred = st.session_state.get("prediction")
    if pred:
        result = pred["result"]
        st.subheader(f"Prediction result — {pred['ref']}")
        for message in pred["warnings"]:
            st.warning(message)
        x, y, z = st.columns(3)
        x.metric("Model risk score", core.percent(result["score"]))
        y.metric("Risk category", result["risk"])
        z.metric("Model decision", result["decision"])
        st.progress(min(max(result["score"], 0), 1), text="Model risk score")
        if result["risk"] == "High":
            st.error(f"Recommended action: {result['action']}")
        elif result["risk"] == "Medium":
            st.warning(f"Recommended action: {result['action']}")
        else:
            st.success(f"Recommended action: {result['action']}")
        st.caption(f"Flag threshold: {threshold:.0%}. Scores below it are Low risk (Likely Attendance); "
                   f"scores from {threshold:.0%} are Medium (Potential No-show); scores from "
                   f"{max(core.HIGH_BAND_START, threshold):.0%} are High. The score is a model output, not a calibrated "
                   "real-world probability: at the flag threshold only about one in three flagged appointments in the "
                   "2016 test data were actual no-shows.")

        with st.expander("Why did the model give this score?", expanded=pred["explanation"] is not None):
            if pred["explanation"] is None:
                if st.button("Show explanation", key="explain_btn"):
                    with st.spinner("Calculating SHAP explanation..."):
                        try:
                            pred["explanation"] = explain_prediction(pred["values"])
                        except Exception:
                            LOGGER.exception("SHAP explanation failed")
                            pred["explanation"] = "unavailable"
                    st.rerun()
                else:
                    st.caption("Click to calculate which factors moved this score most (can take a few seconds).")
            if isinstance(pred["explanation"], pd.DataFrame):
                st.caption("Local SHAP explanation. Positive changes push the score toward no-show; negative changes toward attendance. "
                           "These are model associations, not causes.")
                st.dataframe(pred["explanation"], use_container_width=True, hide_index=True)
            elif pred["explanation"] == "unavailable":
                st.info("The score is available, but the explanation could not be generated in this environment.")

        if pred["saved_id"]:
            st.success(f"Saved to the local demo database as record #{pred['saved_id']}. "
                       "You can update its status on the Appointments page.")
            if st.button("Start a new assessment"):
                del st.session_state["prediction"]
                st.rerun()
        else:
            if st.button("Save this appointment to the local demo database", type="primary"):
                try:
                    pred["saved_id"] = db.add_appointment(pred["ref"], pred["values"], result,
                                                          pred["scheduled"], pred["appointment"])
                    log_activity(username, "Saved prediction", pred["ref"])
                    st.rerun()
                except DuplicateReferenceError:
                    st.error("That appointment reference already exists. Run a new assessment with a different reference.")
                except DatabaseError as exc:
                    st.error(str(exc))

elif page == "Appointments":
    hero("Appointment records", "Review saved demo appointments and update their operational status.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    if data.empty:
        st.info("No records yet. Create your first record from New Prediction.")
    else:
        f1, f2 = st.columns([1, 1])
        with f1:
            risk_filter = st.multiselect("Filter by risk", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
        with f2:
            status_filter = st.multiselect("Filter by status", core.STATUSES, default=core.STATUSES)
        view = data[data.risk.isin(risk_filter) & data.status.isin(status_filter)]
        show_appointments(view, ["id", "patient_ref", "appointment_date", "lead_time", "probability", "risk", "decision", "status", "recommendation"])
        st.download_button("Export appointment records (CSV)", core.to_csv_bytes(view),
                           "clinicflow_appointments.csv", "text/csv")
        st.caption("Exports are protected against spreadsheet formula injection (cells starting with = + - @ are prefixed with an apostrophe).")
        st.divider()
        st.subheader("Update appointment status")
        labels = dict(zip(data.id.tolist(), data.patient_ref.tolist()))
        chosen = st.selectbox("Select record", list(labels), format_func=lambda i: f"#{i} — {labels[i]}")
        new_status = st.selectbox("New status", core.STATUSES)
        if st.button("Update status"):
            try:
                db.update_status(int(chosen), new_status)
                log_activity(username, "Updated appointment status", f"Record {chosen}: {new_status}")
                st.session_state.flash = ("success", f"Record #{chosen} is now '{new_status}'.")
                st.rerun()
            except DatabaseError as exc:
                st.error(str(exc))

elif page == "Waitlist Support":
    hero("Waitlist support", "A simple planning aid for reviewing potential slot recovery.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    slots = st.number_input("Potential slots to refill", min_value=0, max_value=500, value=3)
    wait_count = st.number_input("People currently on the waitlist", min_value=0, max_value=1000, value=8)
    a, b = st.columns(2)
    a.metric("Potential offers to coordinate", min(int(slots), int(wait_count)))
    b.metric("High-risk scheduled records", int(((data.risk == "High") & (data.status == "Scheduled")).sum()) if not data.empty else 0)
    st.info("Planning support only. This page does not cancel appointments, contact patients, store a waitlist, "
            "or automatically assign slots. The numbers above are simple counts from what you type here and from saved demo records.")
    st.subheader("High-risk appointments to review")
    if not data.empty:
        high = data[(data.risk == "High") & (data.status == "Scheduled")]
        if high.empty:
            st.caption("No high-risk scheduled records in the local demo database.")
        else:
            show_appointments(high, ["patient_ref", "appointment_date", "probability", "recommendation"])
    st.subheader("Staff checklist (guidance only, nothing is stored)")
    st.markdown("- Confirm the appointment status with the clinic workflow.\n"
                "- Check waitlist preferences and availability.\n"
                "- Have authorised staff approve any offer before anyone is contacted.")

elif page == "Analytics & Reports" and is_admin:
    hero("Clinic analytics & reports", "Administrator view of saved demo activity and model evaluation.")
    data = db_call(db.list_appointments, default=pd.DataFrame())
    a, b, c = st.columns(3)
    a.metric("Total saved appointments", len(data))
    b.metric("Flagged Potential No-show", int(data.decision.eq("Potential No-show").sum()) if not data.empty else 0)
    c.metric("Completed attendance records", int(data.status.eq("Attended").sum()) if not data.empty else 0)
    if not data.empty:
        st.subheader("Appointment status")
        st.plotly_chart(px.histogram(data, x="status", color="risk", barmode="group"), use_container_width=True)
        st.download_button("Export all appointment records (CSV)", core.to_csv_bytes(data),
                           "clinicflow_all_appointments.csv", "text/csv", key="all_appointments")
    st.divider()
    st.subheader("Historical dataset insights")
    st.caption("Exploratory patterns from the public Brazilian dataset (2016), not live clinic data. SMS associations are not evidence that reminders cause no-shows.")
    insight_path = RESULTS / "dataset_no_show_insights.csv"
    if insight_path.exists():
        insights = pd.read_csv(insight_path)
        lead = insights[insights.dimension == "Lead time"].copy()
        sms = insights[insights.dimension == "SMS received"].copy()
        age_df = insights[insights.dimension == "Age group"].copy()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**No-show rate by lead time**")
            if not lead.empty:
                fig = px.bar(lead, x="group", y="no_show_rate_percent", text=lead.no_show_rate_percent.map(lambda v: f"{v:.1f}%"),
                             labels={"group": "Lead-time group", "no_show_rate_percent": "No-show rate (%)"})
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**No-show rate by age group**")
            if not age_df.empty:
                fig = px.bar(age_df, x="group", y="no_show_rate_percent", text=age_df.no_show_rate_percent.map(lambda v: f"{v:.1f}%"),
                             labels={"group": "Age group", "no_show_rate_percent": "No-show rate (%)"})
                st.plotly_chart(fig, use_container_width=True)
        st.markdown("**No-show rate by SMS receipt**")
        if not sms.empty:
            fig = px.bar(sms, x="group", y="no_show_rate_percent", text=sms.no_show_rate_percent.map(lambda v: f"{v:.1f}%"),
                         labels={"group": "SMS status", "no_show_rate_percent": "No-show rate (%)"})
            st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download historical dataset insights", core.to_csv_bytes(insights),
                           "clinicflow_dataset_insights.csv", "text/csv", key="dataset_insights")
    else:
        st.info("Historical dataset insight summary is not included in this build.")
    for file, title, pct_cols in [
        ("model_comparison.csv", "Model comparison", ["Accuracy", "No-show Precision", "No-show Recall", "No-show F1", "ROC-AUC", "PR-AUC"]),
        ("feature_ablation_comparison.csv", "Feature ablation comparison", ["Accuracy", "ROC-AUC", "PR-AUC", "No-show Recall", "No-show F1"]),
    ]:
        path = RESULTS / file
        st.subheader(title)
        if path.exists():
            df = pd.read_csv(path)
            st.dataframe(percent_table(df, pct_cols), use_container_width=True, hide_index=True)
            st.download_button(f"Download {title} CSV", core.to_csv_bytes(df), file, "text/csv", key=file)
        else:
            st.info(f"{file} is not present.")

elif page == "Model Performance" and is_admin:
    hero("Model performance", "Historical evaluation of the trained Random Forest model.")
    st.caption("Metrics below are from the held-out 20% test split of the 2016 Brazilian dataset in the project notebook "
               f"(random stratified split, decision threshold {threshold:.0%}). They are not live clinic outcomes.")
    try:
        comp = pd.read_csv(RESULTS / "model_comparison.csv")
        rf = comp[comp.Model == "Random Forest"].iloc[0]
        lr = comp[comp.Model == "Logistic Regression"].iloc[0]
        dummy = comp[comp.Model.str.startswith("Dummy")].iloc[0]
    except Exception:
        LOGGER.exception("Could not read model_comparison.csv")
        st.error("The model comparison file could not be read.")
        st.stop()
    m1 = st.columns(3)
    m1[0].metric("Accuracy", core.percent(rf["Accuracy"], 2))
    m1[1].metric("ROC-AUC", core.percent(rf["ROC-AUC"], 2))
    m1[2].metric("PR-AUC", core.percent(rf["PR-AUC"], 2))
    m2 = st.columns(3)
    m2[0].metric("No-show precision", core.percent(rf["No-show Precision"], 2))
    m2[1].metric("No-show recall", core.percent(rf["No-show Recall"], 2))
    m2[2].metric("No-show F1-score", core.percent(rf["No-show F1"], 2))
    st.subheader("Model comparison")
    st.dataframe(percent_table(comp, ["Accuracy", "No-show Precision", "No-show Recall", "No-show F1", "ROC-AUC", "PR-AUC"]),
                 use_container_width=True, hide_index=True)
    st.subheader("Why Random Forest, despite lower accuracy?")
    st.markdown(
        f"- **Accuracy is misleading for this problem.** About 80% of appointments are attended, so a baseline that predicts "
        f"\"attended\" for everyone scores {core.percent(dummy['Accuracy'], 2)} accuracy while finding **no** no-shows "
        f"(recall {core.percent(dummy['No-show Recall'], 0)}).\n"
        f"- **Random Forest ranks and finds no-shows best:** ROC-AUC {core.percent(rf['ROC-AUC'], 2)} vs "
        f"{core.percent(lr['ROC-AUC'], 2)} and PR-AUC {core.percent(rf['PR-AUC'], 2)} vs {core.percent(lr['PR-AUC'], 2)} for "
        f"Logistic Regression, and it catches more no-shows (recall {core.percent(rf['No-show Recall'], 2)} vs "
        f"{core.percent(lr['No-show Recall'], 2)}).\n"
        f"- **The trade-off:** precision is only {core.percent(rf['No-show Precision'], 2)}, so roughly two of every three flagged "
        f"appointments would still have been attended. That is acceptable only for low-cost actions such as a confirmation "
        f"reminder, never for denying or limiting care.")
    st.subheader("Feature importance")
    try:
        fi = pd.read_csv(RESULTS / "feature_importance.csv")
        fi["Feature"] = fi["Feature"].map(core.friendly_feature)
        st.dataframe(fi.head(15), use_container_width=True, hide_index=True)
        st.subheader("SHAP global explanation")
        shap_df = pd.read_csv(RESULTS / "shap_feature_importance.csv")
        shap_df["Feature"] = shap_df["Feature"].map(core.friendly_feature)
        st.dataframe(shap_df.head(15), use_container_width=True, hide_index=True)
        numeric = shap_df.select_dtypes("number").columns.tolist()
        if numeric:
            val_col = numeric[0]
            fig = px.bar(shap_df.head(12).sort_values(val_col), x=val_col, y=shap_df.columns[0],
                         orientation="h", title="Top features by mean absolute SHAP value")
            st.plotly_chart(fig, use_container_width=True)
    except Exception:
        LOGGER.exception("Could not read feature importance files")
        st.info("Feature importance files could not be read.")
    st.info("Lead time is by far the strongest factor: removing it lowers ROC-AUC from 73.65% to 64.00% (feature ablation). "
            "SHAP values describe how the model's learned patterns move its score; they do not establish causation.")
    st.warning("Limitations: historical Brazilian data from 2016; random (not temporal) test split; no external, prospective, "
               "clinical or Saudi-specific validation; scores are not calibrated probabilities.")

elif page == "Activity Log" and is_admin:
    hero("Activity log", "Review actions performed in this local demonstration.")
    logs = db_call(db.list_activity, default=pd.DataFrame())
    st.dataframe(logs.rename(columns={"id": "ID", "username": "User", "action": "Action",
                                      "details": "Details", "created_at": "Time (Riyadh)"}),
                 use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("<p class='small-note'>ClinicFlow AI is a hackathon research prototype. It uses a historical Brazilian dataset from 2016 and "
            "has not been clinically validated, externally validated, or validated for Saudi clinics. It must not be used as the sole basis "
            "for patient care or access decisions. Use only fictional or de-identified data. "
            "Data saved here is stored on the app instance and may be reset at any time.</p>", unsafe_allow_html=True)
