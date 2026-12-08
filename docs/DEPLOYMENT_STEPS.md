# Merge and redeploy

All fixes are on branch `fix/final-submission` and are reviewed through a Pull Request into `main`.
`main` and the GitHub Release `v1.0.0` are untouched until you merge. Deadline: 9 Dec 2026, 12:00 noon Riyadh time.

## 1. Optional: test the branch before merging
Streamlit Community Cloud -> your app -> **Settings**: set the branch to `fix/final-submission` (main file `app/app.py`, **Python 3.12**) and reboot.
Run the checks in [`app/DEPLOYMENT_CHECKLIST.md`](../app/DEPLOYMENT_CHECKLIST.md). If the build fails on a dependency, send the build-log line; do not change versions blindly (the model needs scikit-learn 1.6.1).

## 2. Merge
On GitHub open the Pull Request, review **Files changed**, then **Merge pull request**. Do not delete or edit Release `v1.0.0` (the app downloads its model asset).

## 3. Redeploy
Set the Streamlit app back to branch `main`, main file `app/app.py`, **Python 3.12**. It redeploys automatically after the merge; otherwise use **Reboot app**.

## 4. Verify (about 10 minutes)
Both logins, orange demo banner on every page, one prediction -> save -> status change -> CSV export, "Show explanation" shows a table,
admin pages open, Model Performance shows 62.36% / 73.65% / 37.75%, then reboot once and confirm a clean start.
