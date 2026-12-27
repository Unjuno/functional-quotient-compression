"""Check displayed numbers, selectors, responsive layout and offline loading in Chromium."""

from pathlib import Path
from playwright.sync_api import sync_playwright
from tables import gather


def exercise(src, data, widths=(375, 768, 1360), shots=None):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True, args=["--no-sandbox"]
        )
        for width in widths:
            page = browser.new_page(viewport={"width": width, "height": 960})
            issues = []
            page.on("pageerror", lambda e, errs=issues: errs.append(str(e)))
            page.on("request", lambda req, errs=issues: errs.append(req.url))
            page.set_content(src)
            assert not issues, issues
            checks = 0
            for study, doc in data.items():
                page.locator(f'#study [data-key="{study}"]').click()
                assert doc["verdict"]["decision"] in page.locator("#status").inner_text()
                if shots:
                    page.evaluate("scrollTo(0,0)")
                    page.screenshot(path=str(Path(shots) / f"anysat-{width}-{study}.png"))
                for name, g in doc["groups"].items():
                    page.locator(f'#panel [data-key="{name}"]').click()
                    assert page.locator("#chart .bar").count() == len(doc["methods"])
                    assert page.locator("#breakdown tbody tr").count() == len(g["cells"])
                    assert page.locator("#regions tbody tr").count() == len(doc["area"])
                    assert page.locator("#cost tbody tr").count() == len(doc["methods"])
                    for other, item in g["vs"].items():
                        page.select_option("#ref", other)
                        num = page.locator("#range .big").inner_text().split()[0]
                        assert abs(float(num) / 100 - item["delta"]) < 0.00000501, (
                            name,
                            other,
                            num,
                        )
                        assert (
                            abs(
                                float(page.locator(".bar.view b").inner_text())
                                - g["scores"]["view"]["miou"]
                            )
                            < 0.00000501
                        )
                        assert (
                            abs(
                                float(page.locator(".bar.ref b").inner_text())
                                - g["scores"][other]["miou"]
                            )
                            < 0.00000501
                        )
                        assert page.locator("#seeds tbody tr").count() == 3
                        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                        assert not any(
                            w in page.locator("body").inner_text()
                            for w in ["undefined", "NaN", "null", "Infinity"]
                        )
                        checks += 1
                    for sensor, record in doc["clock"].items():
                        page.select_option("#timing", sensor)
                        time = float(page.locator("#cost tr.focus td").nth(5).inner_text())
                        assert abs(time - record["view"]["ms"]) < 0.00501
                        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                assert not issues, issues
            print(width, checks, "paired choices checked", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    exercise((Path(__file__).resolve().parents[1] / "EXPLORER.html").read_text(), gather())
