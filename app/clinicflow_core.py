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
    "LeadTime": "Lead time (days)",
    "Age": "Age",
    "ScheduledWeekday": "Weekday the appointment was booked",
    "AppointmentWeekday": "Appointment weekday",
    "AppointmentMonth": "Appointment month",
    "Hipertension": "Hypertension",
    "Scholarship": "Social-programme indicator (Bolsa Família)",
    "Diabetes": "Diabetes",
    "Alcoholism": "Alcoholism",
    "Handcap": "Disability category (dataset coding)",
    "IsWeekend": "Weekend appointment",
}


def friendly_feature(name: str) -> str:
    """Readable label for a transformed feature name such as 'numerical__LeadTime'."""
    clean = str(name).replace("numerical__", "").replace("categorical__", "")
    if clean.startswith("Neighbourhood_"):
        return "Neighbourhood: " + clean[len("Neighbourhood_"):].title()
    if clean.startswith("Gender_"):
        return "Gender: " + clean[len("Gender_"):]
    return _FRIENDLY_FEATURES.get(clean, clean)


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

    def add_appointment(self, ref: str, values: dict, result: dict, scheduled: date,
                        appointment: date, status: str = "Scheduled") -> int:
        ref = ref.strip()
        if status not in STATUSES:
            raise ValueError(f"Unknown status: {status}")
        if self.reference_exists(ref):
            raise DuplicateReferenceError("That appointment reference already exists. Use a different reference.")

        def go(con):
            cur = con.execute("""INSERT INTO appointments(
                patient_ref,gender,age,neighbourhood,scholarship,hypertension,diabetes,alcoholism,handicap,
                scheduled_date,appointment_date,lead_time,probability,risk,decision,status,recommendation,created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (ref, values["Gender"], values["Age"], values["Neighbourhood"], values["Scholarship"],
                 values["Hipertension"], values["Diabetes"], values["Alcoholism"], values["Handcap"],
                 scheduled.isoformat(), appointment.isoformat(), values["LeadTime"],
                 result["score"], result["risk"], result["decision"], status, result["action"],
                 clinic_now().isoformat(timespec="seconds")))
            return cur.lastrowid
        return self._run(go)

    def list_appointments(self) -> pd.DataFrame:
        def go(con):
            return pd.read_sql_query("SELECT * FROM appointments ORDER BY appointment_date DESC, id DESC", con)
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

    # ---- demo data ----
    def seed_demo(self, scorer, today: date | None = None) -> int:
        """Insert clearly-labelled SYNTHETIC records when the table is empty.

        ``scorer(values) -> result dict`` scores each record with the real model.
        Returns the number of records inserted. References start with ``DEMO-SEED-``.
        """
        if self.count() > 0:
            return 0
        today = today or clinic_today()
        # (gender, age, neighbourhood, scholarship, hypertension, diabetes, alcoholism,
        #  handicap, days-before-appointment scheduled, days-from-today appointment, status)
        recipes = [
            ("F", 34, "JARDIM DA PENHA", 0, 0, 0, 0, 0, 3, 1, "Scheduled"),
            ("M", 22, "CENTRO", 1, 0, 0, 0, 0, 30, 1, "Scheduled"),
            ("F", 67, "MARIA ORTIZ", 0, 1, 1, 0, 0, 2, 2, "Confirmed"),
            ("M", 45, "ITARARÉ", 0, 1, 0, 1, 0, 45, 3, "Scheduled"),
            ("F", 19, "SANTOS DUMONT", 1, 0, 0, 0, 0, 21, 5, "Scheduled"),
            ("M", 58, "JARDIM CAMBURI", 0, 1, 1, 0, 1, 0, 0, "Attended"),
            ("F", 29, "CENTRO", 0, 0, 0, 0, 0, 60, 7, "Scheduled"),
            ("M", 73, "BONFIM", 0, 1, 1, 0, 0, 10, 4, "Cancelled"),
        ]
        inserted = 0
        for i, (g, age, nb, sch, hyp, dia, alc, hand, before, ahead, status) in enumerate(recipes, 1):
            appointment = today + timedelta(days=ahead)
            scheduled = appointment - timedelta(days=before)
            values = derive_features(g, age, nb, sch, hyp, dia, alc, hand, scheduled, appointment)
            self.add_appointment(f"DEMO-SEED-{i:02d}", values, scorer(values), scheduled, appointment, status)
            inserted += 1
        return inserted
