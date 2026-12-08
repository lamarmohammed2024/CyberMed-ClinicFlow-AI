"""ClinicFlow AI core logic (no Streamlit dependency, so it can be unit tested).

Contains: model feature construction, risk categorisation, input validation,
CSV-safe export, and the SQLite storage layer.

IMPORTANT: this is a hackathon research prototype. The model was trained on a
historical Brazilian dataset from 2016 and has not been clinically, externally
or Saudi-validated. Use fictional or de-identified data only.
"""
from __future__ import annotations

import logging
import math
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger("clinicflow.core")

# ----------------------------- Model constants --------------------------------
# Order must match the notebook's `selected_features` and the trained pipeline.
FEATURES = ["Gender", "Age", "Neighbourhood", "Scholarship", "Hipertension", "Diabetes",
            "Alcoholism", "Handcap", "LeadTime", "AppointmentWeekday", "AppointmentMonth",
            "ScheduledWeekday", "IsWeekend"]

DOCUMENTED_THRESHOLD = 0.50      # decision threshold selected on the validation split
HIGH_BAND_START = 0.70           # operational "High" band
NEAR_THRESHOLD_START = 0.40      # scores from here to the threshold get an advisory note
MAX_TRAINING_LEAD_TIME = 179     # maximum lead time (days) in the cleaned training data
MAX_AGE = 115                    # maximum age in the training data
# Appointment months present in the 2016 dataset (public dataset covers roughly
# 29 Apr - 8 Jun 2016). Months outside this window were never seen by the model.
TRAINING_MONTHS = (4, 5, 6)
UNKNOWN_NEIGHBOURHOOD = "UNKNOWN"   # never seen in training -> encoded as all zeros

STATUSES = ["Scheduled", "Confirmed", "Attended", "No-show", "Cancelled"]
DEMO_NOTICE = "DEMO DATA ONLY – NOT FOR REAL PATIENT INFORMATION"

# ----------------------------- Presentation layer ------------------------------
# Stored values stay as the technical ones above; these map them to plain healthcare wording.
STATUS_LABELS = {"Scheduled": "Scheduled", "Confirmed": "Confirmed", "Attended": "Attended",
                 "No-show": "Missed (no-show)", "Cancelled": "Cancelled"}
RISK_LABELS = {"Low": "🟢 Low risk", "Medium": "🟠 Medium risk", "High": "🔴 High risk"}
NOT_ASSESSED_LABEL = "⚪ Not assessed yet"
DECISION_LABELS = {"Likely Attendance": "Likely to attend", "Potential No-show": "May miss the appointment"}
AWAITING_STATUSES = ("Scheduled", "Confirmed")


def status_label(status) -> str:
    return STATUS_LABELS.get(status, str(status))


def risk_label(risk) -> str:
    return RISK_LABELS.get(risk, NOT_ASSESSED_LABEL) if isinstance(risk, str) else NOT_ASSESSED_LABEL


def decision_label(decision) -> str:
    return DECISION_LABELS.get(decision, "—") if isinstance(decision, str) else "—"


def title_case_area(name) -> str:
    return str(name).title()


# ----------------------------- Fictional sample patients ------------------------
# 50 FICTIONAL identities (not real people). Areas are limited to neighbourhoods the model knows
# because the model was trained on the Brazilian 2016 dataset.
_SAMPLE_NAMES = [
    ("Ahmed Alharbi", "M"), ("Sara Alqahtani", "F"), ("Nora Alotaibi", "F"), ("Faisal Almutairi", "M"),
    ("Reem Alshammari", "F"), ("Omar Alghamdi", "M"), ("Layan Alshehri", "F"), ("Khalid Alharbi", "M"),
    ("Huda Alqahtani", "F"), ("Youssef Hassan", "M"), ("Mariam Abdullah", "F"), ("Abdulrahman Saad", "M"),
    ("Dana Mohammed", "F"), ("Rayan Khalid", "M"), ("Amal Ibrahim", "F"), ("Turki Nasser", "M"),
    ("Jana Faisal", "F"), ("Abdullah Omar", "M"), ("Maha Saleh", "F"), ("Salman Ahmed", "M"),
    ("Aisha Mohammed", "F"), ("Ziad Hassan", "M"), ("Lama Khalid", "F"), ("Nawaf Abdullah", "M"),
    ("Ghadah Saad", "F"), ("Majed Ibrahim", "M"), ("Sarah Alenezi", "F"), ("Bader Alharbi", "M"),
    ("Reema Nasser", "F"), ("Yasmin Omar", "F"), ("Fahad Aldosari", "M"), ("Noura Alzahrani", "F"),
    ("Saud Alsubaie", "M"), ("Hessa Almalki", "F"), ("Yazeed Alrashid", "M"), ("Joud Alanazi", "F"),
    ("Talal Alharthi", "M"), ("Rawan Alsulami", "F"), ("Mohammed Alyami", "M"), ("Shahad Alruwaili", "F"),
    ("Hamza Qureshi", "M"), ("Fatima Zahra", "F"), ("Daniel Carter", "M"), ("Emily Brooks", "F"),
    ("Lucas Moreno", "M"), ("Sofia Rossi", "F"), ("Karim Mansour", "M"), ("Leila Haddad", "F"),
    ("Ravi Nair", "M"), ("Priya Menon", "F"),
]
_SAMPLE_AREAS = ["CENTRO", "JARDIM CAMBURI", "JARDIM DA PENHA", "MARIA ORTIZ", "ITARARÉ", "SANTOS DUMONT",
                 "BONFIM", "TABUAZEIRO", "PRAIA DO CANTO", "REDENÇÃO", "SÃO PEDRO", "CONQUISTA"]
_SAMPLE_AGES = [8, 14, 19, 23, 27, 31, 34, 38, 42, 45, 49, 53, 57, 61, 64, 68, 72, 77, 81, 36, 29, 25, 47, 55, 66]


def sample_patients() -> list[dict]:
    """Deterministic list of fictional patients; the same patient always has the same identity."""
    patients = []
    for i, (name, gender) in enumerate(_SAMPLE_NAMES):
        age = _SAMPLE_AGES[(i * 7) % len(_SAMPLE_AGES)]
        older = age >= 50
        patients.append({
            "patient_id": f"PT-{1001 + i}", "full_name": name, "gender": gender, "age": age,
            "neighbourhood": _SAMPLE_AREAS[(i * 5) % len(_SAMPLE_AREAS)],
            "scholarship": int(i % 6 == 1), "hypertension": int(older and i % 3 != 0),
            "diabetes": int(older and i % 4 == 1), "alcoholism": int(i % 17 == 5), "handicap": int(i % 19 == 3),
            "is_sample": 1,
        })
    return patients


# ----------------------------- Time -------------------------------------------
def clinic_now() -> datetime:
    """Current time in Riyadh (Streamlit Cloud servers run in UTC)."""
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("Asia/Riyadh")
    except Exception:  # tzdata missing
        tz = timezone(timedelta(hours=3))
    return datetime.now(tz)


def clinic_today() -> date:
    return clinic_now().date()


# ----------------------------- Features & scoring ------------------------------
def derive_features(gender, age, neighbourhood, scholarship, hypertension, diabetes,
                    alcoholism, handicap, scheduled: date, appointment: date) -> dict:
    """Build the 13 model features, in training order, from form inputs."""
    return {
        "Gender": gender,
        "Age": int(age),
        "Neighbourhood": str(neighbourhood).strip().upper(),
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


def classify(score: float, threshold: float = DOCUMENTED_THRESHOLD) -> dict:
    """Map a model risk score to a risk category, decision and recommended action.

    Categories are aligned with the decision threshold so they can never contradict it:
      Low    : score <  threshold            -> Likely Attendance
      Medium : threshold <= score < High cut -> Potential No-show
      High   : score >= High cut             -> Potential No-show (priority)
    """
    if score is None or (isinstance(score, float) and math.isnan(score)) or not 0.0 <= float(score) <= 1.0:
        raise ValueError(f"Model risk score must be between 0 and 1, got {score!r}")
    score = float(score)
    high_cut = max(HIGH_BAND_START, threshold)
    if score >= high_cut:
        risk, decision = "High", "Potential No-show"
        action = "Prioritise a respectful confirmation reminder; review waitlist options if appropriate."
    elif score >= threshold:
        risk, decision = "Medium", "Potential No-show"
        action = "Send an appointment confirmation reminder."
    else:
        risk, decision = "Low", "Likely Attendance"
        action = "Continue the clinic's standard reminder process."
        if score >= NEAR_THRESHOLD_START:
            action += " The score is close to the flag threshold, so a confirmation reminder is optional."
    return {"score": score, "risk": risk, "decision": decision, "action": action}


def score_values(model, values: dict, threshold: float = DOCUMENTED_THRESHOLD) -> dict:
    """Run the model on one appointment and classify the score."""
    row = pd.DataFrame([{k: values[k] for k in FEATURES}], columns=FEATURES)
    probabilities = model.predict_proba(row)
    score = float(probabilities[0][1])
    return classify(score, threshold)


def neighbourhood_categories(model) -> list[str]:
    """Neighbourhoods the model saw in training (empty list if they cannot be read)."""
    try:
        pre = model.named_steps["preprocessor"]
        return sorted(str(c) for c in pre.named_transformers_["categorical"].categories_[1])
    except Exception:
        return []


def validate_inputs(ref: str, age, neighbourhood: str, scheduled: date, appointment: date,
                    known_neighbourhoods=None, today: date | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for a prediction form. Errors block scoring."""
    errors: list[str] = []
    warnings: list[str] = []
    if not str(ref or "").strip():
        errors.append("Please enter a non-identifying appointment reference.")
    elif len(str(ref).strip()) > 40:
        errors.append("Appointment reference must be 40 characters or fewer.")
    if not str(neighbourhood or "").strip():
        errors.append("Please choose or enter a neighbourhood.")
    if appointment < scheduled:
        errors.append("Appointment date cannot be earlier than the scheduled date.")
    try:
        if not 0 <= int(age) <= MAX_AGE:
            errors.append(f"Age must be between 0 and {MAX_AGE}.")
    except (TypeError, ValueError):
        errors.append("Age must be a whole number.")
    if errors:
        return errors, warnings

    lead = (appointment - scheduled).days
    if lead > MAX_TRAINING_LEAD_TIME:
        warnings.append(f"Lead time of {lead} days is longer than any appointment in the training data "
                        f"(maximum {MAX_TRAINING_LEAD_TIME} days). The score is an extrapolation.")
    if appointment.month not in TRAINING_MONTHS:
        warnings.append("The training data only covers appointments in April–June 2016. "
                        f"A month outside that window (month {appointment.month}) was never seen by the model, "
                        "so the score is less reliable.")
    if known_neighbourhoods and str(neighbourhood).strip().upper() not in set(known_neighbourhoods):
        warnings.append("This neighbourhood was not in the training data. The model ignores it, "
                        "so the score is based on the other features only.")
    today = today or clinic_today()
    if scheduled < today - timedelta(days=1):
        warnings.append("The scheduled date is in the past. This is fine for demonstrations, "
                        "but check the dates are what you intended.")
    return errors, warnings


_FRIENDLY_FEATURES = {
    "LeadTime": "Days between booking and appointment",
    "Age": "Patient age",
    "ScheduledWeekday": "Weekday the appointment was booked",
    "AppointmentWeekday": "Weekday of the appointment",
    "AppointmentMonth": "Month of the appointment",
    "Hipertension": "High blood pressure on record",
    "Scholarship": "Social welfare programme enrolment",
    "Diabetes": "Diabetes on record",
    "Alcoholism": "Alcohol dependence on record",
    "Handcap": "Disability category",
    "IsWeekend": "Weekend appointment",
}


def friendly_feature(name: str) -> str:
    """Readable label for a transformed feature name such as 'numerical__LeadTime'."""
    clean = str(name).replace("numerical__", "").replace("categorical__", "")
    if clean.startswith("Neighbourhood_"):
        return "Area: " + clean[len("Neighbourhood_"):].title()
    if clean.startswith("Gender_"):
        return "Sex: " + {"F": "Female", "M": "Male"}.get(clean[len("Gender_"):], clean[len("Gender_"):])
    return _FRIENDLY_FEATURES.get(clean, clean)


_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
_YES_NO_FEATURES = {"Hipertension": "High blood pressure", "Diabetes": "Diabetes", "Alcoholism": "Alcohol dependence",
                    "Scholarship": "Social welfare programme enrolment", "IsWeekend": "Weekend appointment"}


def describe_factor(name: str, value) -> str:
    """Describe a transformed model feature together with THIS patient's value, e.g. 'High blood pressure: No'.

    Used by the explanation table so that an absent condition is never presented as 'on record'.
    """
    clean = str(name).replace("numerical__", "").replace("categorical__", "")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return friendly_feature(name)
    if clean in _YES_NO_FEATURES:
        return f"{_YES_NO_FEATURES[clean]}: {'Yes' if number >= 0.5 else 'No'}"
    if clean == "LeadTime":
        return f"Days between booking and appointment: {int(number)}"
    if clean == "Age":
        return f"Patient age: {int(number)}"
    if clean == "Handcap":
        return "Disability category: " + ("none" if int(number) == 0 else str(int(number)))
    if clean == "AppointmentMonth" and 1 <= int(number) <= 12:
        return f"Month of the appointment: {_MONTHS[int(number) - 1]}"
    if clean in ("AppointmentWeekday", "ScheduledWeekday") and 0 <= int(number) <= 6:
        label = "Weekday of the appointment" if clean == "AppointmentWeekday" else "Weekday the appointment was booked"
        return f"{label}: {WEEKDAY_NAMES[int(number)]}"
    if clean.startswith("Neighbourhood_"):
        area = clean[len("Neighbourhood_"):].title()
        return f"Area: {area}" if number >= 0.5 else f"Area: not {area}"
    if clean.startswith("Gender_"):
        sex = {"F": "female", "M": "male"}.get(clean[len("Gender_"):], clean[len("Gender_"):])
        return f"Sex: {sex}" if number >= 0.5 else f"Sex: not {sex}"
    return friendly_feature(name)


# ----------------------------- Saved-appointment helpers -----------------------
WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def values_from_row(row) -> dict:
    """Rebuild the 13 model inputs from a saved appointment row (same derivation as a new entry)."""
    return derive_features(row["gender"], row["age"], row["neighbourhood"], row["scholarship"],
                           row["hypertension"], row["diabetes"], row["alcoholism"], row["handicap"],
                           date.fromisoformat(str(row["scheduled_date"])), date.fromisoformat(str(row["appointment_date"])))


def appointment_outcomes(df: pd.DataFrame) -> dict:
    """Counts for the clinic overview. No-show rate = missed / (attended + missed); None if nothing has an outcome."""
    if df is None or df.empty:
        return {"total": 0, "attended": 0, "missed": 0, "cancelled": 0, "awaiting": 0, "no_show_rate": None}
    attended = int((df.status == "Attended").sum())
    missed = int((df.status == "No-show").sum())
    return {"total": int(len(df)), "attended": attended, "missed": missed,
            "cancelled": int((df.status == "Cancelled").sum()),
            "awaiting": int(df.status.isin(AWAITING_STATUSES).sum()),
            "no_show_rate": (missed / (attended + missed)) if (attended + missed) else None}


def weekday_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missed-appointment rate by appointment weekday, using appointments with a recorded outcome only."""
    columns = ["Weekday", "Appointments with an outcome", "Missed", "Missed rate (%)"]
    if df is None or df.empty:
        return pd.DataFrame(columns=columns)
    done = df[df.status.isin(["Attended", "No-show"])].copy()
    if done.empty:
        return pd.DataFrame(columns=columns)
    done["weekday"] = pd.to_datetime(done.appointment_date).dt.weekday
    rows = []
    for day, group in done.groupby("weekday"):
        missed = int((group.status == "No-show").sum())
        rows.append({"Weekday": WEEKDAY_NAMES[int(day)], "Appointments with an outcome": int(len(group)),
                     "Missed": missed, "Missed rate (%)": round(100 * missed / len(group), 1)})
    return pd.DataFrame(rows, columns=columns)


# ----------------------------- CSV safety -------------------------------------
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value):
    """Neutralise spreadsheet formula injection in a single cell (strings only)."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def sanitize_df_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in out.columns:
        # Any non-numeric column may hold text (object, "string" or pandas 3's "str" dtype).
        if not pd.api.types.is_numeric_dtype(out[column]) and not pd.api.types.is_bool_dtype(out[column]):
            out[column] = out[column].map(sanitize_csv_cell)
    out.columns = [sanitize_csv_cell(str(c)) for c in out.columns]
    return out


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV bytes safe to open in Excel/Sheets (formula-injection protected)."""
    return sanitize_df_for_csv(df).to_csv(index=False).encode("utf-8")


def percent(value, digits: int = 1) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


# ----------------------------- Database ---------------------------------------
class DatabaseError(RuntimeError):
    """A storage problem, with a message that is safe to show to users."""


class DuplicateReferenceError(DatabaseError):
    pass


def default_db_path() -> Path:
    """Database file beside the app, or a temp-dir fallback if that is read-only."""
    configured = os.environ.get("CLINICFLOW_DB")
    if configured:
        return Path(configured)
    preferred = Path(__file__).resolve().parent / "clinicflow.db"
    try:
        with open(preferred, "a"):
            pass
        return preferred
    except OSError:
        return Path(tempfile.gettempdir()) / "clinicflow.db"


class Database:
    """Small SQLite wrapper. NOTE: on Streamlit Community Cloud this file is local to
    the running instance and is reset on reboot/redeploy; it is not suitable for
    persistent or real patient records."""

    def __init__(self, path: Path | str):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def _run(self, fn):
        try:
            with closing(self._connect()) as con:
                result = fn(con)
                con.commit()
                return result
        except sqlite3.IntegrityError as exc:
            raise DuplicateReferenceError("That appointment reference already exists.") from exc
        except sqlite3.Error as exc:
            LOGGER.exception("Database error")
            raise DatabaseError("The local demo database is temporarily unavailable. Please try again.") from exc

    def init(self) -> None:
        def go(con):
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
            con.execute("""CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                gender TEXT NOT NULL,
                age INTEGER NOT NULL,
                neighbourhood TEXT NOT NULL,
                scholarship INTEGER NOT NULL DEFAULT 0,
                hypertension INTEGER NOT NULL DEFAULT 0,
                diabetes INTEGER NOT NULL DEFAULT 0,
                alcoholism INTEGER NOT NULL DEFAULT 0,
                handicap INTEGER NOT NULL DEFAULT 0,
                is_sample INTEGER NOT NULL DEFAULT 0
            )""")
            existing = {row[1] for row in con.execute("PRAGMA table_info(appointments)")}
            for column, ddl in (("patient_id", "TEXT"), ("sms_received", "INTEGER NOT NULL DEFAULT 0"),
                                ("is_sample", "INTEGER NOT NULL DEFAULT 0")):
                if column not in existing:  # lightweight migration for databases made by earlier versions
                    con.execute(f"ALTER TABLE appointments ADD COLUMN {column} {ddl}")
            try:  # enforce unique references; skipped if an older database already has duplicates
                con.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_appointments_ref "
                            "ON appointments(patient_ref COLLATE NOCASE)")
            except sqlite3.IntegrityError:
                LOGGER.warning("Existing duplicate references; unique index not created.")
        self._run(go)

    # ---- appointments ----
    def reference_exists(self, ref: str) -> bool:
        def go(con):
            return con.execute("SELECT 1 FROM appointments WHERE lower(patient_ref)=lower(?) LIMIT 1",
                               (ref.strip(),)).fetchone() is not None
        return self._run(go)

    def add_appointment(self, ref: str, values: dict, result: dict | None, scheduled: date,
                        appointment: date, status: str = "Scheduled", patient_id: str | None = None,
                        sms_received: int = 0, is_sample: int = 0) -> int:
        """Save an appointment. ``result`` is the model output, or None if it has not been assessed yet."""
        ref = ref.strip()
        if status not in STATUSES:
            raise ValueError(f"Unknown status: {status}")
        if self.reference_exists(ref):
            raise DuplicateReferenceError("That appointment reference already exists. Use a different reference.")
        score, risk, decision, action = ((result["score"], result["risk"], result["decision"], result["action"])
                                         if result else (None, None, None, None))

        def go(con):
            cur = con.execute("""INSERT INTO appointments(
                patient_ref,gender,age,neighbourhood,scholarship,hypertension,diabetes,alcoholism,handicap,
                scheduled_date,appointment_date,lead_time,probability,risk,decision,status,recommendation,created_at,
                patient_id,sms_received,is_sample
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (ref, values["Gender"], values["Age"], values["Neighbourhood"], values["Scholarship"],
                 values["Hipertension"], values["Diabetes"], values["Alcoholism"], values["Handcap"],
                 scheduled.isoformat(), appointment.isoformat(), values["LeadTime"],
                 score, risk, decision, status, action,
                 clinic_now().isoformat(timespec="seconds"), patient_id, int(bool(sms_received)), int(bool(is_sample))))
            return cur.lastrowid
        return self._run(go)

    def assess_appointment(self, appointment_id: int, result: dict) -> None:
        """Store a model result for an appointment that had not been assessed yet."""
        def go(con):
            cur = con.execute("UPDATE appointments SET probability=?, risk=?, decision=?, recommendation=? WHERE id=?",
                              (result["score"], result["risk"], result["decision"], result["action"], int(appointment_id)))
            if cur.rowcount == 0:
                raise DatabaseError("That appointment record no longer exists.")
        self._run(go)

    def next_reference(self) -> str:
        """Next unused appointment reference such as APT-1031."""
        def go(con):
            return con.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        number = 1001 + self._run(go)
        while self.reference_exists(f"APT-{number}"):
            number += 1
        return f"APT-{number}"

    # ---- patients ----
    def add_patient(self, patient: dict) -> None:
        def go(con):
            con.execute("""INSERT INTO patients(patient_id,full_name,gender,age,neighbourhood,scholarship,hypertension,
                diabetes,alcoholism,handicap,is_sample) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (patient["patient_id"], patient["full_name"].strip(), patient["gender"], int(patient["age"]),
                         patient["neighbourhood"], int(patient.get("scholarship", 0)), int(patient.get("hypertension", 0)),
                         int(patient.get("diabetes", 0)), int(patient.get("alcoholism", 0)),
                         int(patient.get("handicap", 0)), int(patient.get("is_sample", 0))))
        try:
            self._run(go)
        except DuplicateReferenceError as exc:
            raise DatabaseError("That patient reference already exists.") from exc

    def list_patients(self) -> pd.DataFrame:
        return self._run(lambda con: pd.read_sql_query("SELECT * FROM patients ORDER BY full_name", con))

    def next_patient_id(self) -> str:
        def go(con):
            row = con.execute("SELECT MAX(CAST(SUBSTR(patient_id, 4) AS INTEGER)) FROM patients").fetchone()
            return (row[0] or 1000) + 1
        return f"PT-{self._run(go)}"

    def list_appointments(self) -> pd.DataFrame:
        def go(con):
            return pd.read_sql_query(
                "SELECT a.*, COALESCE(p.full_name, 'Unnamed patient') AS patient_name "
                "FROM appointments a LEFT JOIN patients p ON p.patient_id = a.patient_id "
                "ORDER BY a.appointment_date DESC, a.id DESC", con)
        return self._run(go)

    def update_status(self, appointment_id: int, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"Unknown status: {status}")

        def go(con):
            cur = con.execute("UPDATE appointments SET status=? WHERE id=?", (status, int(appointment_id)))
            if cur.rowcount == 0:
                raise DatabaseError("That appointment record no longer exists.")
        self._run(go)

    def count(self) -> int:
        return self._run(lambda con: con.execute("SELECT COUNT(*) FROM appointments").fetchone()[0])

    # ---- activity ----
    def log_activity(self, username: str, action: str, details: str = "") -> None:
        stamp = clinic_now().isoformat(timespec="seconds")
        self._run(lambda con: con.execute(
            "INSERT INTO activity(username,action,details,created_at) VALUES(?,?,?,?)",
            (username, action, details, stamp)))

    def list_activity(self, limit: int = 200) -> pd.DataFrame:
        def go(con):
            return pd.read_sql_query("SELECT * FROM activity ORDER BY id DESC LIMIT ?", con, params=(int(limit),))
        return self._run(go)

    # ---- sample data ----
    def seed_demo(self, scorer, today: date | None = None) -> int:
        """Insert clearly-labelled FICTIONAL sample patients and appointments when the table is empty.

        ``scorer(values) -> result dict`` scores each assessed record with the real model.
        Unassessed samples are stored without a score. Returns the number of appointments inserted.
        """
        def legacy(con):
            # Earlier versions seeded 8 DEMO-SEED-nn records with no patient; remove only those synthetic rows.
            con.execute("DELETE FROM appointments WHERE patient_ref LIKE 'DEMO-SEED-%' AND patient_id IS NULL")
            return con.execute("SELECT COUNT(*) FROM appointments WHERE is_sample = 1").fetchone()[0]
        if self._run(legacy) > 0:
            return 0
        today = today or clinic_today()
        existing = set(self.list_patients().patient_id) if self._run(
            lambda con: con.execute("SELECT COUNT(*) FROM patients").fetchone()[0]) else set()
        patients = {p["patient_id"]: p for p in sample_patients()}
        for patient in patients.values():
            if patient["patient_id"] not in existing:
                self.add_patient(patient)
        # (patient number 1-50, days from today for the appointment, days booked in advance, SMS, status, assessed?)
        recipes = [
            (1, -12, 5, 1, "Attended", True), (2, -10, 21, 0, "No-show", True), (3, -9, 2, 1, "Attended", True),
            (4, -8, 30, 0, "No-show", True), (5, -8, 9, 1, "Attended", True), (6, -7, 0, 0, "Attended", True),
            (7, -6, 14, 1, "Cancelled", True), (8, -6, 45, 0, "No-show", True), (9, -5, 3, 1, "Attended", True),
            (10, -4, 12, 1, "Attended", True), (11, -3, 28, 0, "No-show", True), (12, -2, 6, 1, "Attended", True),
            (13, -1, 1, 0, "Attended", True), (14, 0, 4, 1, "Confirmed", True), (15, 0, 18, 0, "Scheduled", True),
            (16, 1, 3, 1, "Confirmed", True), (17, 1, 35, 0, "Scheduled", True), (18, 1, 7, 0, "Scheduled", False),
            (19, 2, 2, 1, "Confirmed", True), (20, 2, 25, 0, "Scheduled", True), (21, 3, 14, 1, "Scheduled", True),
            (22, 3, 50, 0, "Scheduled", True), (23, 4, 8, 1, "Scheduled", False), (24, 5, 21, 0, "Scheduled", True),
            (25, 6, 60, 0, "Scheduled", True), (26, 7, 10, 1, "Scheduled", False), (27, 8, 30, 0, "Scheduled", True),
            (28, 9, 16, 1, "Scheduled", False),
            (2, 12, 4, 1, "Scheduled", True), (4, 14, 6, 1, "Scheduled", True),   # repeat visits keep the same identity
        ]
        inserted = 0
        for number, offset, advance, sms, status, assessed in recipes:
            patient = patients[f"PT-{1000 + number}"]
            appointment = today + timedelta(days=offset)
            scheduled = appointment - timedelta(days=advance)
            values = derive_features(patient["gender"], patient["age"], patient["neighbourhood"], patient["scholarship"],
                                     patient["hypertension"], patient["diabetes"], patient["alcoholism"],
                                     patient["handicap"], scheduled, appointment)
            result = scorer(values) if assessed else None
            self.add_appointment(self.next_reference(), values, result, scheduled, appointment, status,
                                 patient_id=patient["patient_id"], sms_received=sms, is_sample=1)
            inserted += 1
        return inserted
