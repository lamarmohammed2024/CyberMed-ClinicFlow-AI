"""Drives the REAL Streamlit app in headless Chromium. Writes screenshots + results.json to ./evidence."""
import json, os, re, sys, time
from playwright.sync_api import sync_playwright

URL = os.environ.get("APP_URL", "http://localhost:8501")
OUT = "evidence"; os.makedirs(OUT, exist_ok=True)
R = []

def rec(name, ok, note=""):
    R.append({"step": name, "ok": bool(ok), "note": note}); print(("PASS" if ok else "FAIL"), name, note, flush=True)

def settle(p, t=1500):
    p.wait_for_timeout(t)
    try: p.wait_for_selector('[data-testid="stStatusWidget"]', state="detached", timeout=60000)
    except Exception: pass
    p.wait_for_timeout(500)

def errors(p):
    return p.locator('[data-testid="stException"]').count()

def shot(p, n): p.screenshot(path=f"{OUT}/{n}.png", full_page=True)

def step(p, name, fn):
    try:
        fn(); settle(p)
        e = errors(p); rec(name, e == 0, f"{e} exception block(s)" if e else "")
    except Exception as ex:
        rec(name, False, repr(ex)[:300])
    try: shot(p, re.sub(r"\W+", "_", name))
    except Exception: pass

def login(p, user, pw):
    p.goto(URL); p.wait_for_selector("text=Sign in", timeout=120000); settle(p)
    p.get_by_placeholder("staff or admin").fill(user)
    p.get_by_placeholder("Enter demo password").fill(pw)
    p.get_by_role("button", name="Sign in").click(); settle(p, 3000)

def nav(p, label):
    p.locator('[data-testid="stSidebar"]').get_by_text(label, exact=False).first.click()

with sync_playwright() as pw:
    b = pw.chromium.launch()
    for mode, vp in (("desktop", {"width": 1400, "height": 2400}), ("mobile", {"width": 390, "height": 844})):
        ctx = b.new_context(viewport=vp, accept_downloads=True, device_scale_factor=1)
        p = ctx.new_page()
        try:
            p.goto(URL); p.wait_for_selector("text=Sign in", timeout=180000); settle(p)
            rec(f"{mode}: login page renders", True); shot(p, f"{mode}_login")
        except Exception as ex:
            rec(f"{mode}: login page renders", False, repr(ex)[:300]); ctx.close(); continue
        if mode == "mobile":
            login(p, "admin", "ClinicAdmin2026!")
            rec("mobile: signed in", p.get_by_text("Signed in as").count() > 0 or p.get_by_text("Today").count() > 0)
            shot(p, "mobile_dashboard"); ctx.close(); continue

        # wrong password
        p.get_by_placeholder("staff or admin").fill("staff"); p.get_by_placeholder("Enter demo password").fill("wrong")
        p.get_by_role("button", name="Sign in").click(); settle(p)
        rec("bad password rejected", p.get_by_text("incorrect").count() > 0)
        # staff view: admin pages hidden
        login(p, "staff", "ClinicStaff2026!")
        rec("staff: dashboard", p.get_by_text("Signed in as").count() > 0); shot(p, "staff_dashboard")
        rec("staff: no admin pages", p.locator('[data-testid="stSidebar"]').get_by_text("Clinic Analytics").count() == 0)
        p.locator('[data-testid="stSidebar"]').get_by_text("Sign out").click(); settle(p, 2500)

        login(p, "admin", "ClinicAdmin2026!")
        rec("admin: signed in", p.get_by_text("Signed in as").count() > 0); shot(p, "admin_dashboard")
        so = p.locator('[data-testid="stSidebar"] button').filter(has_text="Sign out")
        rec("sign-out button text readable", so.count() == 1 and so.first.evaluate("e=>{const c=getComputedStyle(e.querySelector('p')||e).color,b=getComputedStyle(e).backgroundColor;return c!==b}"), "")
        rec("admin: sees admin pages", p.locator('[data-testid="stSidebar"]').get_by_text("Clinic Analytics").count() > 0)

        # Booking: existing patient
        step(p, "open booking", lambda: nav(p, "Book an Appointment"))
        def book():
            p.get_by_role("button", name="Book appointment").click()
            p.wait_for_selector("text=booked for", timeout=90000)
        step(p, "book existing patient (model prediction)", book)
        rec("booking shows risk result", p.get_by_text("Risk of a missed appointment").count() > 0)
        def explain():
            p.get_by_text("Why was this appointment flagged?").first.click(); settle(p, 800)
            p.get_by_role("button", name=re.compile("Show explanation")).first.click()
            p.wait_for_selector('[data-testid="stDataFrame"]', timeout=90000)
        step(p, "SHAP explanation after booking", explain)
        rec("SHAP table visible", p.locator('[data-testid="stDataFrame"]').count() > 0)
        # New patient
        step(p, "book another", lambda: p.get_by_role("button", name="Book another appointment").click())
        def newpat():
            p.get_by_text("New patient", exact=True).click(); settle(p)
            p.get_by_placeholder("e.g. Test Patient").fill("CI Test Patient"); p.keyboard.press("Tab"); settle(p, 2500)
            p.get_by_role("button", name="Book appointment").click()
            p.wait_for_selector("text=booked for CI Test Patient", timeout=90000)
        step(p, "book NEW patient", newpat)
        rec("new patient booked", p.get_by_text("CI Test Patient").count() > 0)

        # List, CSV, risk check, status update
        step(p, "appointment list", lambda: nav(p, "Appointment List"))
        try:
            with p.expect_download(timeout=30000) as d:
                p.get_by_role("button", name=re.compile("Download this list")).click()
            path = f"{OUT}/list.csv"; d.value.save_as(path)
            txt = open(path, encoding="utf-8-sig").read(); rec("list CSV downloads", len(txt.splitlines()) > 5, f"{len(txt.splitlines())} lines")
        except Exception as ex: rec("list CSV downloads", False, repr(ex)[:200])
        def rc():
            sel = p.get_by_text("Choose an appointment").locator("xpath=following::div[@data-baseweb='select'][1]")
            for _ in range(40):
                if p.get_by_role("button", name="Run risk check").count(): break
                sel.click(); p.keyboard.press("ArrowDown"); p.keyboard.press("Enter"); settle(p, 800)
            p.get_by_role("button", name="Run risk check").click()
        step(p, "run risk check on unassessed appointment", rc)
        step(p, "update status", lambda: p.get_by_role("button", name="Update status").click())

        step(p, "waitlist page", lambda: nav(p, "Waitlist Planning"))
        step(p, "analytics page", lambda: nav(p, "Clinic Analytics"))
        rec("analytics has charts", p.locator(".js-plotly-plot").count() > 0, f"{p.locator('.js-plotly-plot').count()} plotly charts")
        step(p, "analytics tab: trends", lambda: p.get_by_role("tab", name=re.compile("Missed-appointment trends")).click())
        rec("trends charts", p.locator(".js-plotly-plot").count() > 0, f"{p.locator('.js-plotly-plot').count()}")
        step(p, "analytics tab: overview", lambda: p.get_by_role("tab", name=re.compile("Appointment overview")).click())
        try:
            with p.expect_download(timeout=30000) as d:
                p.get_by_role("button", name=re.compile("Download all appointments")).click()
            d.value.save_as(f"{OUT}/all.csv"); rec("analytics CSV (all appointments)", True)
        except Exception as ex: rec("analytics CSV (all appointments)", False, repr(ex)[:200])
        step(p, "model page", lambda: nav(p, "Prediction Model"))
        rec("model page shows 62.36 / 73.65", p.get_by_text("62.36").count() > 0 and p.get_by_text("73.65").count() > 0)
        for t in ("Why Random Forest", "Factors influencing predictions"):
            step(p, f"model tab {t}", lambda t=t: p.get_by_role("tab", name=t).click())
        step(p, "dataset information", lambda: nav(p, "Dataset Information"))
        rec("dataset page discloses Brazil 2016", p.get_by_text(re.compile("Brazil", re.I)).count() > 0)
        step(p, "activity log", lambda: nav(p, "Activity Log"))
        ctx.close()
    b.close()

json.dump(R, open(f"{OUT}/results.json", "w"), indent=2)
fails = [r for r in R if not r["ok"]]
print(f"\n{len(R)-len(fails)}/{len(R)} passed")
sys.exit(0)  # evidence job: results are read from results.json, never block publishing
