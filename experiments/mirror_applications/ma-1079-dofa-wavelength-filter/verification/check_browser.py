"""Optional offline check. Requires Playwright and Chromium."""
from pathlib import Path
import json
import shutil
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
source = (root / "EXPLORER.html").read_text()
stats = json.loads((root / "runs" / "DECISION.json").read_text())
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True,
                                      args=["--no-sandbox"])
    for width in (390, 1280):
        page = browser.new_page(viewport=dict(width=width, height=960))
        errors, requests = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda req: requests.append(req.url))
        page.set_content(source)
        assert page.locator("#status").inner_text() == stats["decision"]
        for k in "AB":
            page.click("#"+k.lower())
            assert page.locator("#body tr").count() == 10
            for method in stats["means"][k]:
                page.select_option("#method", method)
                assert page.locator("#bars .bar").count() == 6
                n = stats["means"][k][method]["total_bytes"]
                assert f"{n:,} B" in page.locator("#detail").inner_text()
            page.click('button[data-name="mirror"]')
            assert page.locator("#method").input_value() == "mirror"
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            print(width, k, page.locator("#support").inner_text())
        assert not errors and not requests, (errors, requests)
        page.close()
    browser.close()
