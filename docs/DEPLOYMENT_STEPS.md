# Update GitHub and redeploy Streamlit

`main` is untouched. All changes are on branch `fix/final-submission` (committed locally in the package; nothing was pushed).
Deadline: 9 Dec 2026, 12:00 noon Riyadh time. Allow time for one cold start and a reboot test.

## A. Command line (recommended)
```bash
git clone https://github.com/lamarmohammed2024/CyberMed-ClinicFlow-AI.git && cd CyberMed-ClinicFlow-AI
git checkout -b fix/final-submission
# unzip ClinicFlow_AI_final_package.zip over this folder (same structure), then remove the retired files:
git rm app/RUN_ME_FIRST.txt app/VALIDATION_REPORT.md app/notebooks_reference.ipynb "notebooks/CyberMed_ClinicFlow_AI (1).ipynb"
git add -A && git commit -m "Final submission fixes" && git push -u origin fix/final-submission
```
Then open a Pull Request into `main` on GitHub, review the diff, and merge.
(Alternatively apply `fix-final-submission.patch` from the package: `git checkout -b fix/final-submission && git am fix-final-submission.patch`.)

## B. GitHub website only
1. Repository -> branch drop-down -> type `fix/final-submission` -> Create branch.
2. On that branch use **Add file -> Upload files** and drag in the package folders (`app`, `tests`, `docs`, `notebooks`, `models`, `results`) and `README.md`, `.gitignore`. Folder structure is kept. Commit to the branch.
3. Delete these files on the branch (open each file -> trash icon): `app/RUN_ME_FIRST.txt`, `app/VALIDATION_REPORT.md`, `app/notebooks_reference.ipynb`, `notebooks/CyberMed_ClinicFlow_AI (1).ipynb`.
4. **Compare & pull request** -> review -> **Merge**.

## C. Redeploy on Streamlit Community Cloud
1. Open https://share.streamlit.io -> your app -> **Settings**: repository `lamarmohammed2024/CyberMed-ClinicFlow-AI`, branch `main`, main file `app/app.py`, **Python 3.12**.
2. After the merge the app redeploys automatically; otherwise **Reboot app**. Watch the build log for dependency errors.
   (Safer: first point the app at branch `fix/final-submission`, test, then merge and switch back to `main`.)
3. Do **not** delete or edit the GitHub Release `v1.0.0`; the app needs its model asset.

## D. Verify after deploying (about 10 minutes)
Follow `app/DEPLOYMENT_CHECKLIST.md`. Minimum: both logins, orange demo banner on every page, one prediction -> save -> status change -> CSV export,
"Show explanation" shows a table, admin pages open, Model Performance shows 62.36% / 73.65% / 37.75%, then reboot once and confirm a clean start.
If the build fails on `shap` or another pin, send me the build log line; do not change versions blindly (the model needs scikit-learn 1.6.1).
