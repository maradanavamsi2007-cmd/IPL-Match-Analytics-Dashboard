"""Verify live Streamlit app across all 5 pages & capture backup screenshots at 1366x768 and 1920x1080."""
from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import SCREENSHOTS_DIR

URL = "http://localhost:8501"
PAGES = [
    ("Overview", "01_overview"),
    ("Team Intelligence", "02_team_intelligence"),
    ("Player Intelligence", "03_player_intelligence"),
    ("Match Simulator", "04_match_simulator"),
    ("Data Science & Model Lab", "05_model_lab"),
]


def wait_for_streamlit(page) -> None:
    page.wait_for_selector("section[data-testid='stSidebar']", timeout=30000)
    time.sleep(2.2)
    # Wait until no Streamlit running spinner is visible
    for _ in range(25):
        running = page.locator("div[data-testid='stStatusWidget']").count()
        if running == 0:
            break
        time.sleep(0.5)
    time.sleep(1.0)


def main() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    overflow_issues: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for vp_name, vp in [("1366x768", {"width": 1366, "height": 768}), ("1920x1080", {"width": 1920, "height": 1080})]:
            context = browser.new_context(viewport=vp)
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(f"[{vp_name}] PAGEERROR: {e}"))
            page.goto(URL, wait_until="networkidle", timeout=60000)
            wait_for_streamlit(page)

            for nav_label, slug in PAGES:
                if nav_label != "Overview":
                    page.locator("section[data-testid='stSidebar'] label").filter(has_text=nav_label).click()
                    time.sleep(2.2)
                    wait_for_streamlit(page)

                # Check horizontal overflow
                scroll_w = page.evaluate("document.documentElement.scrollWidth")
                client_w = page.evaluate("document.documentElement.clientWidth")
                if scroll_w > client_w + 4:
                    overflow_issues.append(f"[{vp_name}] {nav_label}: scrollWidth={scroll_w} > clientWidth={client_w}")

                # Check Streamlit error boxes
                err_boxes = page.locator("div[data-testid='stException'], div.stAlert[data-baseweb='notification']").count()
                if err_boxes > 0:
                    txt = page.locator("div[data-testid='stException']").first.inner_text() if page.locator("div[data-testid='stException']").count() else "alert"
                    if "Exception" in txt or "Traceback" in txt:
                        errors.append(f"[{vp_name}] {nav_label} EXCEPTION: {txt[:200]}")

                out_path = SCREENSHOTS_DIR / f"{slug}_{vp_name}.png"
                page.screenshot(path=str(out_path), full_page=True)
                print(f"Saved {out_path.name} (overflow={scroll_w - client_w}px)")

                # Interactive Match Simulator button test on 1366x768
                if vp_name == "1366x768" and nav_label == "Match Simulator":
                    for btn_text in ["+6 Runs", "Wicket", "+4 Runs", "Dot Ball", "+1 Run"]:
                        page.get_by_role("button", name=btn_text).click()
                        time.sleep(1.1)
                    page.screenshot(path=str(SCREENSHOTS_DIR / "04_match_simulator_after_events_1366x768.png"), full_page=True)
                    print("Saved 04_match_simulator_after_events_1366x768.png")
                    page.get_by_role("button", name="Reset").click()
                    time.sleep(1.1)

                if vp_name == "1366x768" and nav_label == "Data Science & Model Lab":
                    page.get_by_role("tab", name="Model Evaluation & Curves").click()
                    time.sleep(2.0)
                    page.screenshot(path=str(SCREENSHOTS_DIR / "05_model_lab_evaluation_1366x768.png"), full_page=True)
                    print("Saved 05_model_lab_evaluation_1366x768.png")

            context.close()
        browser.close()

    print("\n=== SCREENSHOT & UI CHECK SUMMARY ===")
    print("Errors:", len(errors), errors)
    print("Overflow issues:", len(overflow_issues), overflow_issues)


if __name__ == "__main__":
    main()

