# Clinic usability update (branch `feat/clinic-ux`)

Purpose: make ClinicFlow AI understandable to clinic staff without data-science background. The trained model, thresholds,
feature engineering, model input columns, metrics, artifact paths, Release URL, requirements and deployment configuration are **unchanged**.

## What changed
- **Fictional sample data:** 50 fictional patients (`PT-1001`…`PT-1050`, fixed identities) and 30 sample appointments
  (`APT-1001`…), tagged "Sample (fictional)". Repeat visits reuse the same patient. Four samples are left unassessed. Neighbourhoods are
  limited to areas the model knows, because it was trained on Brazilian data. The Kaggle dataset is untouched.
- **Booking:** pick or register a patient, appointment date, booking date, SMS reminder received (recorded only; the model does not use it),
  optional risk check. Appointment references are generated automatically. Required fields are marked *.
- **Appointments and predictions together:** the list shows risk level, score and status side by side, "Not assessed yet" for unassessed
  appointments, a "Run risk check" action, and "Why was this appointment flagged?" (SHAP). Only scores produced by the existing model are shown,
  and a High score never changes an appointment's status.
- **Plain language:** presentation-layer labels only (internal column names such as `LeadTime` are kept). Status "No-show" is shown as "Missed (no-show)".
- **Staff vs admin:** staff see Today's Dashboard, Book an Appointment, Appointment List, Waitlist Planning. Admin sees the same plus
  Clinic Analytics, Prediction Model, Dataset Information, Activity Log. The role structure is unchanged (admin was already a superset of staff).
- **Analytics:** overview (total, attended, missed, no-show rate, awaiting outcome), trends with a "what this shows" line per chart, model
  metrics explained in plain language, model comparison including the baseline, factors influencing predictions, and a Dataset Information page.
  Every section is tagged: historical dataset / sample appointments / predictions made in the app.
- **Disclosure:** long warnings were removed from the staff workflow. Brazil, 2016, "not validated for Saudi healthcare data" and
  "not clinically validated" remain on the login screen, Dataset Information, Prediction Model and the footer.
- **Database:** new `patients` table; `appointments` gains `patient_id`, `sms_received`, `is_sample` through a lightweight migration (older databases still open).

## Known gaps
- The historical weekday breakdown is not available (the repository holds only a lead-time/age/SMS summary of the Kaggle data), so the weekday chart uses the fictional sample appointments and says so.
- Real Streamlit rendering was not tested in the build sandbox (no packages could be installed). See the PR description for what was and was not tested.
