"""Offline comparison smoke tests for both studies."""
from pathlib import Path
import json
import shutil
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
source = (root/"EXPLORER.html").read_text()
d = json.loads((root/"runs"/"DECISION.json").read_text())
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True, args=["--no-sandbox"])
    for width in [390,1280]:
        page = browser.new_page(viewport={"width":width,"height":970})
        requests, errors = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda req: requests.append(req.url))
        page.set_content(source)
        assert page.locator("#status").inner_text() == "NOT ESTABLISHED"
        assert page.locator("#second").inner_text() == d["decision"]
        assert page.locator("#diag tr").count() == 3
        page.click("#b")
        page.select_option("#method","ls_map")
        assert page.locator("#bars .bar").count() == 6
        page.click('a[href="#matched"]')
        for k in "DC":
            page.click("#region"+k)
            assert page.locator("#secondBody tr").count() == 10
            p = d["panels"][k]["means"]["mirror"]
            assert ("%.2f%%"%(100*p["matched"]["accuracy"])) in page.locator("#secondBody tr.chosen").inner_text()
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            print(width, k, page.locator("#n2").inner_text())
        assert requests == [] and errors == [], (requests, errors)
        page.close()
    browser.close()
