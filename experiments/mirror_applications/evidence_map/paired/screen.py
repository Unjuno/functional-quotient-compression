from playwright.sync_api import sync_playwright
from pathlib import Path
import shutil

with sync_playwright() as p:
    b = p.chromium.launch(
        executable_path=shutil.which("chromium"), args=["--no-sandbox"]
    )
    for width in [375, 1280]:
        page = b.new_page(viewport={"width": width, "height": 800})
        page.set_content(Path("PAIRED.html").read_text())
        assert page.locator("output").inner_text() == "46 件"
        page.select_option("select", "FAIL")
        assert page.locator("output").inner_text() == "16 件"
        page.fill("input", "MA-048")
        assert page.locator("details:visible").count() == 1
        page.locator("summary:visible").click()
        assert page.locator("table:visible").count() == 1
        assert page.evaluate("document.documentElement.scrollWidth") <= width
        print(width, "OK")
        page.close()
    b.close()
