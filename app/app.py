import streamlit as st
import pandas as pd
from pathlib import Path
from datetime import date, datetime, timedelta
import sqlite3
import hashlib
import hmac
import joblib
from model_loader import load_model_from_release
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).parent
DB_PATH = ROOT / "clinicflow.db"
THRESHOLD_PATH = ROOT / "decision_threshold.joblib"
RESULTS = ROOT  # CSV files are uploaded beside app.py for the GitHub web uploader

st.set_page_config(page_title="ClinicFlow AI", page_icon="🏥", layout="wide", initial_sidebar_state="expanded")

FEATURES = ["Gender", "Age", "Neighbourhood", "Scholarship", "Hipertension", "Diabetes",
            "Alcoholism", "Handcap", "LeadTime", "AppointmentWeekday", "AppointmentMonth",
            "ScheduledWeekday", "IsWeekend"]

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
div[data-testid="stMetric"] {background:#f5f3fb;border:1px solid #e9e4f3;padding:14px 16px;border-radius:15px;}
div[data-testid="stMetricLabel"] {color:#5d5871;}
div[data-testid="stMetricValue"] {color:#27213f;}
section[data-testid="stSidebar"] .stRadio label {padding:4px 0;}
.small-note {font-size:.83rem;color:#667085;}
.stButton>button[kind="primary"], .stFormSubmitButton>button {border-radius:10px;}
</style>
""", unsafe_allow_html=True)

# ----------------------------- Database --------------------------------------
def db():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_ref TEXT NOT NULL,
            gender TEXT NOT NULL,
            age INTEGER NOT NULL,
            neighbourhood TEXT NOT NULL,
            scholarship INTEGER NOT NULL,
            hypertension INTEGER NOT NULL,
            diabetes INTEGER NOT NULL,
            alcoholism INTEGER NOT NULL,
            handicap INTEGER NOT NULL,
            scheduled_date TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            lead_time INTEGER NOT NULL,
            probability REAL,
            risk TEXT,
            decision TEXT,
            status TEXT NOT NULL DEFAULT 'Scheduled',
            recommendation TEXT,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        )""")
        con.commit()

def log_activity(username, action, details=""):
    with db() as con:
        con.execute("INSERT INTO activity(username,action,details,created_at) VALUES(?,?,?,?)",
                    (username, action, details, datetime.now().isoformat(timespec="seconds")))
        con.commit()

init_db()

# ----------------------------- Authentication --------------------------------
# Prepared demo accounts. These are for a supervised hackathon demo, not production.
ACCOUNTS = {
    "staff": {"password": "ClinicStaff2026!", "role": "Clinic Staff"},
    "admin": {"password": "ClinicAdmin2026!", "role": "Clinic Administrator"},
}

def login_screen():
    st.markdown('<div class="hero"><div class="eyebrow" style="color:#c9c0ff">OUTPATIENT OPERATIONS INTELLIGENCE</div><h1>ClinicFlow AI</h1><p>Turn appointment risk signals into practical clinic follow-up.</p></div>', unsafe_allow_html=True)
    left, center, right = st.columns([1,1.05,1])
    with center:
        st.subheader("Welcome back")
        st.caption("Sign in to your ClinicFlow workspace.")
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="staff or admin")
            password = st.text_input("Password", type="password", placeholder="Enter demo password")
            submit = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submit:
            account = ACCOUNTS.get(username.strip().lower())
            if account and hmac.compare_digest(password, account["password"]):
                st.session_state.authenticated = True
                st.session_state.username = username.strip().lower()
                st.session_state.role = account["role"]
                log_activity(username.strip().lower(), "Login")
                st.rerun()
            else:
                st.error("Username or password is incorrect.")
        with st.expander("Demo account access"):
            st.code("Clinic Staff\nUsername: staff\nPassword: ClinicStaff2026!\n\nClinic Administrator\nUsername: admin\nPassword: ClinicAdmin2026!")
            st.caption("These are prepared demonstration credentials, not production-grade authentication.")
    st.markdown("<p class='small-note' style='text-align:center'>Research prototype • No real patient information</p>", unsafe_allow_html=True)

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if not st.session_state.authenticated:
    login_screen()
    st.stop()

username = st.session_state.username
role = st.session_state.role
is_admin = role == "Clinic Administrator"

# ----------------------------- Model -----------------------------------------
@st.cache_resource
def load_model():
    return load_model_from_release()

@st.cache_data
def load_threshold():
    try:
        return float(joblib.load(THRESHOLD_PATH))
    except Exception:
        return 0.50

try:
    model = load_model()
    threshold = load_threshold()
except Exception as exc:
    st.error("The trained model could not be loaded. The application requires the pinned scikit-learn version in requirements.txt.")
    st.exception(exc)
    st.stop()

def derive_features(gender, age, neighbourhood, scholarship, hypertension, diabetes,
                    alcoholism, handicap, scheduled, appointment):
    return {
        "Gender": gender,
        "Age": int(age),
        "Neighbourhood": neighbourhood.strip().upper(),
        "Scholarship": int(scholarship),
        "Hipertension": int(hypertension),
        "Diabetes": int(diabetes),
        "Alcoholism": int(alcoholism),
        "Handcap": int(handicap),
        "LeadTime": int((appointment - scheduled).days),
        "AppointmentWeekday": int(appointment.weekday()),
        "AppointmentMonth": int(appointment.month),
        "ScheduledWeekday": int(scheduled.weekday()),
        "IsWeekend": int(appointment.weekday() >= 5),
    }

def score(values):
    row = pd.DataFrame([{k: values[k] for k in FEATURES}], columns=FEATURES)
    probability = float(model.predict_proba(row)[0][1])
    risk = "High" if probability >= .70 else ("Medium" if probability >= .40 else "Low")
    decision = "Potential No-show" if probability >= threshold else "Likely Attendance"
    if risk == "High":
        action = "Prioritize a respectful confirmation reminder; review waitlist options if appropriate."
    elif risk == "Medium":
        action = "Consider sending an appointment confirmation reminder."
    else:
        action = "Continue the clinic's standard reminder process."
    return probability, risk, decision, action

@st.cache_resource
def get_shap_explainer():
    import shap
    return shap.TreeExplainer(model.named_steps["classifier"])

def explain_prediction(values, top_n=6):
    """Return local SHAP contributions for the no-show (class 1) probability."""
    row = pd.DataFrame([{k: values[k] for k in FEATURES}], columns=FEATURES)
    preprocessor = model.named_steps["preprocessor"]
    transformed = preprocessor.transform(row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = pd.DataFrame(transformed, columns=preprocessor.get_feature_names_out()).astype(float).to_numpy()
    shap_values = get_shap_explainer().shap_values(transformed)
    values_array = __import__("numpy").asarray(shap_values)
    # SHAP versions differ: older returns (classes, rows, features), newer returns (rows, features, classes).
    if values_array.ndim == 3 and values_array.shape[-1] == 2:
        contributions = values_array[0, :, 1]
    elif values_array.ndim == 3 and values_array.shape[0] == 2:
        contributions = values_array[1, 0, :]
    else:
        raise ValueError(f"Unexpected SHAP output shape: {values_array.shape}")
    names = preprocessor.get_feature_names_out()
    pairs = sorted(zip(names, contributions), key=lambda item: abs(float(item[1])), reverse=True)[:top_n]
    rows = []
    for name, contribution in pairs:
        clean = str(name).replace("numerical__", "").replace("categorical__", "")
        clean = clean.replace("_", " ")
        rows.append({"Factor": clean, "Effect on no-show risk": "Increases" if contribution > 0 else "Decreases",
                     "SHAP contribution": float(contribution)})
    return pd.DataFrame(rows)

def get_appointments():
    with db() as con:
        return pd.read_sql_query("SELECT * FROM appointments ORDER BY appointment_date DESC, id DESC", con)

def save_appointment(ref, values, result, status="Scheduled"):
    p, risk, decision, action = result
    with db() as con:
        con.execute("""INSERT INTO appointments(
            patient_ref,gender,age,neighbourhood,scholarship,hypertension,diabetes,alcoholism,handicap,
            scheduled_date,appointment_date,lead_time,probability,risk,decision,status,recommendation,created_at
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (ref, values["Gender"], values["Age"], values["Neighbourhood"], values["Scholarship"],
         values["Hipertension"], values["Diabetes"], values["Alcoholism"], values["Handcap"],
         st.session_state.scheduled_date.isoformat(), st.session_state.appointment_date.isoformat(),
         values["LeadTime"], p, risk, decision, status, action, datetime.now().isoformat(timespec="seconds")))
        con.commit()

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow" style="color:#c9c0ff">CLINICFLOW AI / {role.upper()}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def safe_df(df):
    return df.drop(columns=["created_at"], errors="ignore")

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
        log_activity(username, "Logout")
        st.session_state.authenticated = False
        st.rerun()
    st.caption("Hackathon research prototype")

# ----------------------------- Pages -----------------------------------------
if page == "Overview":
    hero("Good day. Here's your clinic overview.", "A clear view of appointment activity and follow-up priorities.")
    data = get_appointments()
    total = len(data)
    scheduled = int((data.status == "Scheduled").sum()) if total else 0
    high = int((data.risk == "High").sum()) if total else 0
    avg = float(data.probability.mean()) if total else 0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Appointments recorded", f"{total:,}")
    c2.metric("Currently scheduled", f"{scheduled:,}")
    c3.metric("High-risk estimates", f"{high:,}")
    c4.metric("Average estimated risk", f"{avg:.1%}" if total else "—")
    l,r = st.columns([1.35,1])
    with l:
        st.subheader("Recent appointments")
        if total:
            st.dataframe(data[["patient_ref","appointment_date","risk","probability","status"]].head(8),
                         use_container_width=True, hide_index=True)
        else:
            st.info("No appointments have been entered yet. Start with New Prediction.")
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        tomorrow_data = data[(data.appointment_date == tomorrow) & (data.status.isin(["Scheduled", "Confirmed"]))] if total else pd.DataFrame()
        st.subheader("Tomorrow's follow-up list")
        if len(tomorrow_data):
            st.dataframe(tomorrow_data[["patient_ref", "probability", "risk", "recommendation"]], use_container_width=True, hide_index=True)
        else:
            st.caption("No saved appointments for tomorrow yet.")
    with r:
        st.subheader("Risk distribution")
        if total:
            counts = data.risk.value_counts().reindex(["Low","Medium","High"], fill_value=0).reset_index()
            counts.columns = ["Risk","Appointments"]
            fig = px.pie(counts, names="Risk", values="Appointments", hole=.62)
            fig.update_layout(margin=dict(t=10,b=10,l=5,r=5), legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk distribution will appear once appointment predictions are saved.")
    st.caption("Predictions are estimates from a historical Brazilian dataset (2016), not clinical determinations.")

elif page == "New Prediction":
    hero("New appointment assessment", "Enter appointment details. ClinicFlow calculates date-derived model features automatically.")
    st.warning("Use fictional or de-identified data only. Do not enter patient names, national IDs, phone numbers, or contact details.")
    with st.form("new_prediction"):
        a,b,c = st.columns(3)
        with a:
            ref = st.text_input("Appointment reference", placeholder="e.g. DEMO-001")
            gender = st.selectbox("Gender", ["F","M"])
            age = st.number_input("Age", 0, 115, 35)
            neighbourhood = st.text_input("Neighbourhood", "JARDIM DA PENHA")
        with b:
            scheduled = st.date_input("Scheduled date", value=date.today())
            appointment = st.date_input("Appointment date", value=date.today()+timedelta(days=14))
            scholarship = st.selectbox("Bolsa Família indicator (dataset-specific social programme)", [0,1], format_func=lambda x: "Yes" if x else "No")
            handicap = st.selectbox("Handcap category (original dataset coding)", [0,1,2,3,4])
        with c:
            hypertension = st.selectbox("Hypertension", [0,1], format_func=lambda x: "Yes" if x else "No")
            diabetes = st.selectbox("Diabetes", [0,1], format_func=lambda x: "Yes" if x else "No")
            alcoholism = st.selectbox("Alcoholism", [0,1], format_func=lambda x: "Yes" if x else "No")
            st.caption("Lead time, weekdays, month and weekend status are calculated from the dates.")
        submitted = st.form_submit_button("Assess appointment risk", type="primary", use_container_width=True)
    if submitted:
        if not ref.strip():
            st.error("Please enter a non-identifying appointment reference.")
        elif appointment < scheduled:
            st.error("Appointment date cannot be earlier than the scheduled date.")
        elif not neighbourhood.strip():
            st.error("Please enter a neighbourhood category.")
        else:
            vals = derive_features(gender, age, neighbourhood, scholarship, hypertension, diabetes,
                                   alcoholism, handicap, scheduled, appointment)
            result = score(vals)
            p,risk,decision,action = result
            st.session_state.last_prediction = (ref.strip(), vals, result, scheduled, appointment)
            st.subheader("Prediction result")
            x,y,z = st.columns(3)
            x.metric("Estimated no-show probability", f"{p:.1%}")
            y.metric("Risk category", risk)
            z.metric("Model decision", decision)
            st.progress(min(max(p,0),1), text="Estimated no-show probability")
            if risk == "High": st.error(action)
            elif risk == "Medium": st.warning(action)
            else: st.success(action)
            st.caption(f"Selected model decision threshold: {threshold:.2f}. Risk bands are separate operational labels.")
            with st.expander("Why did the AI give this estimate?", expanded=True):
                try:
                    explanation = explain_prediction(vals)
                    st.caption("Local SHAP explanation for this prediction. Positive contributions push the model toward no-show; negative contributions push it toward attendance. These are model associations, not causes.")
                    st.dataframe(explanation, use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.info("The prediction is available, but the local explanation could not be generated in this environment.")
                    st.caption(str(exc))
    if "last_prediction" in st.session_state:
        ref0, vals0, result0, sched0, appt0 = st.session_state.last_prediction
        if st.button("Save this appointment to the local database", type="primary"):
            st.session_state.scheduled_date = sched0
            st.session_state.appointment_date = appt0
            save_appointment(ref0, vals0, result0)
            log_activity(username, "Saved prediction", ref0)
            del st.session_state.last_prediction
            st.success("Appointment and prediction saved locally.")
            st.rerun()

elif page == "Appointments":
    hero("Appointment records", "Review saved demo appointments and update their operational status.")
    data = get_appointments()
    if data.empty:
        st.info("No records yet. Create your first record from New Prediction.")
    else:
        f1,f2 = st.columns([1,1])
        with f1: risk_filter = st.multiselect("Filter by risk", ["Low","Medium","High"], default=["Low","Medium","High"])
        with f2: status_filter = st.multiselect("Filter by status", ["Scheduled","Confirmed","Attended","No-show","Cancelled"], default=["Scheduled","Confirmed","Attended","No-show","Cancelled"])
        view = data[data.risk.isin(risk_filter) & data.status.isin(status_filter)]
        st.dataframe(view[["id","patient_ref","appointment_date","lead_time","probability","risk","decision","status","recommendation"]],
                     use_container_width=True, hide_index=True)
        st.download_button("Export appointment records (CSV)", view.to_csv(index=False).encode("utf-8"),
                           "clinicflow_appointments.csv", "text/csv")
        st.divider()
        st.subheader("Update appointment status")
        ids = data.id.tolist()
        chosen = st.selectbox("Select record ID", ids)
        new_status = st.selectbox("New status", ["Scheduled","Confirmed","Attended","No-show","Cancelled"])
        if st.button("Update status"):
            with db() as con:
                con.execute("UPDATE appointments SET status=? WHERE id=?", (new_status, int(chosen)))
                con.commit()
            log_activity(username, "Updated appointment status", f"Record {chosen}: {new_status}")
            st.success("Status updated.")
            st.rerun()

elif page == "Waitlist Support":
    hero("Waitlist support", "A simple operational planning tool for reviewing potential slot recovery.")
    data = get_appointments()
    slots = st.number_input("Potential slots to refill", min_value=0, max_value=500, value=3)
    wait_count = st.number_input("People currently on the waitlist", min_value=0, max_value=1000, value=8)
    a,b = st.columns(2)
    a.metric("Potential offers to coordinate", min(int(slots),int(wait_count)))
    b.metric("High-risk scheduled records", int(((data.risk=="High") & (data.status=="Scheduled")).sum()) if not data.empty else 0)
    st.info("This is planning support only. It does not cancel appointments, contact patients, or automatically assign slots.")
    st.subheader("High-risk appointments to review")
    if not data.empty:
        high = data[(data.risk=="High") & (data.status=="Scheduled")]
        if high.empty: st.caption("No high-risk scheduled records in the local demo database.")
        else: st.dataframe(high[["patient_ref","appointment_date","probability","recommendation"]], use_container_width=True, hide_index=True)
    st.subheader("Staff checklist")
    st.checkbox("Confirm the appointment status with the clinic workflow")
    st.checkbox("Check waitlist preferences and availability")
    st.checkbox("Have authorized staff approve any offer")

elif page == "Analytics & Reports" and is_admin:
    hero("Clinic analytics & reports", "Administrator view of saved demo activity and model evaluation.")
    data = get_appointments()
    a,b,c = st.columns(3)
    a.metric("Total saved appointments", len(data))
    b.metric("No-show risk flagged", int(data.decision.eq("Potential No-show").sum()) if not data.empty else 0)
    c.metric("Completed attendance records", int(data.status.eq("Attended").sum()) if not data.empty else 0)
    if not data.empty:
        st.subheader("Appointment status")
        st.plotly_chart(px.histogram(data, x="status", color="risk", barmode="group"), use_container_width=True)
    st.divider()
    st.subheader("Historical dataset insights")
    st.caption("Exploratory patterns from the public Brazilian dataset (2016), not live clinic data. SMS associations are not evidence that reminders cause no-shows.")
    insight_path = RESULTS / "dataset_no_show_insights.csv"
    if insight_path.exists():
        insights = pd.read_csv(insight_path)
        lead = insights[insights.dimension == "Lead time"].copy()
        sms = insights[insights.dimension == "SMS received"].copy()
        age = insights[insights.dimension == "Age group"].copy()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**No-show rate by lead time**")
            if not lead.empty:
                fig = px.bar(lead, x="group", y="no_show_rate_percent", text=lead.no_show_rate_percent.map(lambda v: f"{v:.1f}%"),
                             labels={"group":"Lead-time group", "no_show_rate_percent":"No-show rate (%)"})
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown("**No-show rate by age group**")
            if not age.empty:
                fig = px.bar(age, x="group", y="no_show_rate_percent", text=age.no_show_rate_percent.map(lambda v: f"{v:.1f}%"),
                             labels={"group":"Age group", "no_show_rate_percent":"No-show rate (%)"})
                st.plotly_chart(fig, use_container_width=True)
        st.markdown("**No-show rate by SMS receipt**")
        if not sms.empty:
            fig = px.bar(sms, x="group", y="no_show_rate_percent", text=sms.no_show_rate_percent.map(lambda v: f"{v:.1f}%"),
                         labels={"group":"SMS status", "no_show_rate_percent":"No-show rate (%)"})
            st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download historical dataset insights", insights.to_csv(index=False).encode("utf-8"),
                           "clinicflow_dataset_insights.csv", "text/csv", key="dataset_insights")
    else:
        st.info("Historical dataset insight summary is not included in this build.")
    for file, title in [("model_comparison.csv","Model comparison"),
                        ("feature_ablation_comparison.csv","Feature ablation comparison")]:
        path = RESULTS/file
        st.subheader(title)
        if path.exists():
            df = pd.read_csv(path)
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(f"Download {title} CSV", df.to_csv(index=False).encode(), file, "text/csv", key=file)
        else:
            st.info(f"{file} is not present.")

elif page == "Model Performance" and is_admin:
    hero("Model performance", "Historical evaluation of the trained Random Forest model.")
    st.caption("Metrics below are from the held-out test evaluation in the project notebook, not live clinic outcomes.")
    comp = pd.read_csv(RESULTS/"model_comparison.csv")
    rf = comp[comp.Model=="Random Forest"].iloc[0]
    a,b,c,d = st.columns(4)
    a.metric("ROC-AUC", f"{rf['ROC-AUC']:.4f}")
    b.metric("PR-AUC", f"{rf['PR-AUC']:.4f}")
    c.metric("No-show recall", f"{rf['No-show Recall']:.2%}")
    d.metric("No-show F1", f"{rf['No-show F1']:.4f}")
    st.subheader("Model comparison")
    st.dataframe(comp, use_container_width=True, hide_index=True)
    st.subheader("Feature importance")
    fi = pd.read_csv(RESULTS/"feature_importance.csv")
    st.dataframe(fi.head(15), use_container_width=True, hide_index=True)
    st.subheader("SHAP global explanation")
    shap_df = pd.read_csv(RESULTS/"shap_feature_importance.csv")
    st.dataframe(shap_df.head(15), use_container_width=True, hide_index=True)
    numeric = shap_df.select_dtypes("number").columns.tolist()
    if numeric:
        val_col = numeric[0]
        fig = px.bar(shap_df.head(12).sort_values(val_col), x=val_col, y=shap_df.columns[0],
                     orientation="h", title="Top features by mean absolute SHAP value")
        st.plotly_chart(fig, use_container_width=True)
    st.info("Per-appointment SHAP explanations are also available from New Prediction. SHAP values describe how the model's learned patterns move its estimate; they do not establish causation.")

elif page == "Activity Log" and is_admin:
    hero("Activity log", "Review actions performed in this local demonstration.")
    with db() as con:
        logs = pd.read_sql_query("SELECT * FROM activity ORDER BY id DESC LIMIT 200", con)
    st.dataframe(logs, use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown("<p class='small-note'>ClinicFlow AI is a hackathon research prototype. It uses a historical Brazilian dataset from 2016, has not been clinically validated or validated for Saudi clinics, and must not be used as the sole basis for patient care or access decisions. Use only fictional or de-identified data in this demonstration.</p>", unsafe_allow_html=True)
