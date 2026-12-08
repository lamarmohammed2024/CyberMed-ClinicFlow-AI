# Validation report

Final validation of branch `fix/final-submission` (base: `main` @ `7f178ad`). Every result below was produced by running the command or test named; items not run are listed under "blocked" and "not performed". This is a technical software check, **not** a clinical validation of the model.

Environment actually used: Python 3.13.18, pandas 3.0.5, numpy 2.5.3, scikit-learn 1.9.1, joblib 1.6.0 (Linux sandbox).
**This is not the deployment stack** (Streamlit Cloud: Python 3.12 with the pins in `app/requirements.txt`: pandas 2.2.3, numpy 2.1.3,
scikit-learn 1.6.1, streamlit 1.41.1, plotly 5.24.1, shap 0.54.1). Streamlit, plotly and shap were not installed and could not be installed.

## Tests passed (executed)
| # | Test | Result |
|---|---|---|
| 1 | Python syntax compile of all `.py` files (app and tests) | PASS |
| 3 | Pinned release URL reachable (HTTP 200, 90,713,314 bytes); full download; SHA-256 = `aaf64b20...627bc` (matches the loader) | PASS |
| 3 | Loader logic: valid checksum, mismatch rejected and cleaned up, corrupt cache replaced, retry then succeed, give up after 3 attempts with clear error, local copy only if checksum matches, URL pinned and API not used (7 tests, no network) | PASS |
| 4 | Real model loads: pipeline (preprocessor, classifier), classes [0,1], 300 trees, depth 20, balanced, 13 features in the app's order, 81 neighbourhoods | PASS |
| 5 | Sample prediction with the real model = 0.5400 (notebook recorded 0.54) -> Medium / Potential No-show; also via `python app/smoke_test.py` | PASS |
| 5 | 82 diverse inputs incl. unseen neighbourhood, ages 0 and 115, Dec 2026 dates, 2016 dates, same-day: all scores in [0,1], decision matches threshold, more than one category produced | PASS |
| 6-7 | Database: idempotent init, save/retrieve, case-insensitive duplicate rejection, all 5 status updates, invalid status and missing record rejected, SQL-injection string stored literally, activity log, seeding (8 labelled records, idempotent, scored with the real model), unusable path gives a safe message | PASS |
| 8 | CSV export neutralises `= + - @ TAB CR`; ordinary values, numbers and negative numbers untouched; source frame not mutated | PASS |
| 9 | Risk/threshold consistency over scores 0.000-1.000 (step 0.001): decision flagged exactly when score >= 0.50 and risk is Medium/High; boundaries 0.39999/0.40/0.49999/0.50/0.69999/0.70; invalid scores raise | PASS |
| E | Documented metrics equal `model_comparison.csv` (all 12 values you listed); threshold file = 0.50; `app/` and `results/` CSV copies identical; every requirement pinned | PASS |
| 11* | `app.py` executed end-to-end against a **fake** Streamlit with the real model and a real temp database (39 checks): login, wrong password, lockout, all 4 staff pages, all 3 admin pages, role guard, assess -> save -> still visible -> duplicate blocked, validation errors, warnings, unseen neighbourhood, SHAP-unavailable fallback, status update + confirmation, CSV export, logout clears state, Model Performance shows 62.36/73.65/37.75/32.06/77.24/45.31, activity log | PASS 39/39 |

\*This proves the page code runs without exceptions and behaves as intended through the workflows. It is **not** a real Streamlit run: nothing was rendered.

| 12 | Documentation check: 49 file/link references in the READMEs, model card, checklist and docs resolved against the repository tree (the only unresolved ones are the model file, which lives in Release `v1.0.0`, and two files the changelog says were removed) | PASS |
| 13 | Dependency coverage: every third-party package imported by `app/` and `tests/` (joblib, numpy, pandas, plotly, shap, scikit-learn, streamlit) is pinned in `app/requirements.txt` | PASS |

Totals: 40 unit tests OK, 39/39 harness checks, smoke test PASS, documentation and dependency-coverage checks PASS.

## Tests that failed (and were fixed)
- CSV formula protection **failed on first run** with pandas 3: text columns use a `str` dtype that my check skipped, so `=...` cells were not neutralised. Fixed to be dtype-independent; passes now. (With the pinned pandas 2.2.3 the original check would have worked; the fix removes the version dependence.)
- Two early harness checks failed because the fake Streamlit did not record column metrics (a test bug, not an app bug); a hard-coded `True` check was replaced by a real assertion.

## Tests blocked by the environment
- **Python 3.12 dependency compatibility** and installing `requirements.txt`: no package index access; Python 3.12 exists but has no packages. Unverified.
- **Running with the pinned versions** (streamlit 1.41.1, pandas 2.2.3, numpy 2.1.3, scikit-learn 1.6.1, plotly, shap).
- **Real Streamlit startup and page rendering**, widget behaviour (e.g. expander staying open), CSS/layout, plotly charts (stubbed).
- **SHAP loading and speed** (shap not installed): only the graceful fallback was exercised. The SHAP code itself is unchanged in logic from the original.

## Tests not performed
- The live website (the URL was not reachable from my tools) and any Streamlit Cloud cold start/reboot.
- Visual/UI review in a browser; mobile layout.
- Re-running the training notebook (metrics were checked against the stored notebook outputs and CSVs, which agree).
- Memory/performance measurement of the 300-tree model plus SHAP on Streamlit Cloud.
- Whether the GitHub Release page itself is marked "latest"/non-draft (the pinned download URL works, which requires it to be published).

## Why not "all green"
Passing here means the logic, model, checksum and database behave correctly under newer libraries. The remaining risk is the
Streamlit Cloud build (Python 3.12 + pins) and real rendering, so follow the verification steps in `docs/DEPLOYMENT_STEPS.md` and `app/DEPLOYMENT_CHECKLIST.md` after deploying.
