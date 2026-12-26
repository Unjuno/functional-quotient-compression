from pathlib import Path
import json
import shutil
from playwright.sync_api import sync_playwright

here=Path(__file__).resolve().parents[1]
data=json.loads((here/"runs"/"DECISION.json").read_text())
page_source=(here/"EXPLORER.html").read_text()
with sync_playwright() as driver:
    browser = driver.chromium.launch(executable_path=shutil.which("chromium"), headless=True, args=["--no-sandbox"])
    for width in [390,1280]:
        page=browser.new_page(viewport={"width":width,"height":1080})
        errors, requests = [], []
        page.on("pageerror",lambda e: errors.append(str(e)))
        page.on("request",lambda r: requests.append(r.url))
        page.set_content(page_source)
        assert not errors,errors
        assert page.locator("#mtable tr").count()==11
        assert page.locator("#repairrows tr").count()==4
        assert page.locator("#diag tr").count()==3
        for k in "DC":
            page.click("#m"+k)
            value=data["lists"][k]["means"]["rank8_dc"]["accuracy"]
            assert f"{100*value:.2f}%" in page.locator("#achange").inner_text()
            assert page.locator("#mtests .seg").count()==7
            assert page.locator("#mothertests .seg").count()==4
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            print(width,k,page.locator("#achange").inner_text())
        page.click('a[href="#matched"]')
        page.click("#regionD")
        assert page.locator("#secondBody tr").count()==10
        page.click('a[href="#original"]')
        page.click("#b")
        page.select_option("#method","mirror")
        assert page.locator("#bars .bar").count()==6
        assert requests==[] and errors==[], (requests,errors)
        page.close()
    browser.close()
