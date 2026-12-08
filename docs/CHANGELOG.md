# Changelog: final submission fixes (branch `fix/final-submission`)

Base: `main` @ `7f178ad`. The trained model, the training notebook content and all reported metrics are **unchanged**.

## Critical fixes
| Area | Before | After |
|---|---|---|
| Model download (`app/model_loader.py`) | Called the unauthenticated GitHub `releases/latest` API on every cold start; a rate limit or a newer release without the asset would stop the app | Downloads from a URL pinned to tag `v1.0.0` (asset name, size and SHA-256 verified against the real file); SHA-256 still verified before loading; 3 attempts with back-off; friendly error and "Try again" button; optional local copy for offline use |
| Risk labels | Score 40-49.99% showed **Medium** risk next to **Likely Attendance** | Risk categories derive from the 0.50 threshold: Low < 50% (Likely Attendance), Medium 50-69.9%, High >= 70% (both Potential No-show). Verified over 0-100% in steps of 0.1% |
| Score wording | "Estimated no-show probability" | "Model risk score" shown as a clean percentage, with a note that it is not a calibrated probability (precision at threshold is 32.06%) |
| Prediction workflow | Result vanished when you clicked Save; duplicate references allowed; dates passed through session-state hack | Result stays visible after saving with a confirmation; unique references (case-insensitive) enforced in code and by a unique index; dates passed explicitly |
| CSV export | Cells such as `=HYPERLINK(...)` exported unchanged (formula injection) | Cells starting with `= + - @` TAB CR are prefixed with `'` in every export (all four download buttons) |
| Session / logout | Logout left prediction state in the session | Logout and login clear the whole session; 5 failed sign-ins lock the form for 30 s |
| Error exposure | `st.exception()` showed tracebacks to the public | Friendly messages only; details go to the server log |
| Database | Connections never closed; errors surfaced raw; clock was server (UTC) | Connections closed; `DatabaseError` with safe messages; read-only fallback path; Riyadh time for "today", "tomorrow" and timestamps |

## Interface
- Orange **DEMO DATA ONLY - NOT FOR REAL PATIENT INFORMATION** banner on the login screen and every page.
- Percentages everywhere (tables, metrics, Model Performance, comparison tables); readable column names.
- Warnings: lead time > 179 days, appointment month outside April-June, unseen neighbourhood, scheduled date in the past.
- Neighbourhood is a drop-down of the 81 neighbourhoods the model knows, plus "Other (not in the training data)" (disclosed).
- SHAP explanation is on request with a spinner, friendly factor names and effect in percentage points; failure shows a short info message.
- Waitlist page: non-functional checkboxes replaced by a static guidance list; page states clearly that nothing is stored or contacted.
- Model Performance: documented metrics as percentages, the 0.50 threshold, "Why Random Forest despite lower accuracy?", lead-time dominance, limitations.
- First start with an empty database adds 8 clearly labelled synthetic `DEMO-SEED-01..08` records so dashboards are not empty.

## Repository and documentation
- Added `.gitignore` (databases, caches, secrets, local model copy).
- New root `README.md`; rewritten `app/README.md` (Python 3.12, correct paths, local run, Streamlit deploy, limitations); updated `MODEL_CARD.md`, `DEPLOYMENT_CHECKLIST.md`, folder READMEs.
- Removed (verified redundant): `app/notebooks_reference.ipynb` (byte-identical copy of the notebook, SHA-256 `ee18940f...`), `app/RUN_ME_FIRST.txt` (obsolete flat-upload note, repeated credentials). `app/VALIDATION_REPORT.md` was **rewritten** rather than removed: the old version pointed to wrong paths and listed checks that had not been run.
- Renamed `notebooks/CyberMed_ClinicFlow_AI (1).ipynb` to `notebooks/CyberMed_ClinicFlow_AI.ipynb` (content unchanged).
- Kept: `results/*.csv` (evidence) and the identical runtime copies in `app/` (a test fails if they drift).
- New: `app/clinicflow_core.py` (testable logic), `tests/` (40 unit tests + end-to-end harness), `docs/`.

## Not changed on purpose
Random Forest model, threshold file, metrics CSVs, training notebook, `requirements.txt` pins, demo credentials (still public and labelled demonstration-only), app navigation and visual style.

## Decisions for you to review
1. **Medium band now starts at 50%** (the notebook's demo function used 40%). Safest way to remove the contradiction; the notebook is untouched, so notebook cell 75 and the app differ here.
2. **Training months April-June 2016** come from the public dataset's date range, not from a printed notebook output. If you have `df_clean.AppointmentMonth.unique()` showing otherwise, change `TRAINING_MONTHS` in `app/clinicflow_core.py`.
3. A database that already contains duplicate references keeps working, but the unique index is only created on a clean database (the code-level duplicate check always applies).
4. `requirements.txt` was **not** changed because the pinned set could not be installed/tested here (see test report).
