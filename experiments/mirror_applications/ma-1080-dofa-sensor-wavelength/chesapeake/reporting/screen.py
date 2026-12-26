from pathlib import Path

from playwright.sync_api import sync_playwright
from summary import gather


def main():
    data = gather()
    src = (Path(__file__).resolve().parents[1] / "EXPLORER.html").read_text()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True, args=["--no-sandbox"]
        )
        for size in (375, 768, 1366):
            page = browser.new_page(viewport={"width": size, "height": 960})
            failures = []
            page.on("request", lambda req, failures=failures: failures.append(req.url))
            page.on("pageerror", lambda err, failures=failures: failures.append(str(err)))
            page.set_content(src)
            assert not failures, failures
            n = 0
            for s in "LS":
                page.click('#sensor button[data-s="' + s + '"]')
                for c in ["fit", "test"]:
                    page.click('#context button[data-s="' + c + '"]')
                    key = c + "-" + s
                    assert page.locator("#rows tr").count() == len(data["rows"][key])
                    assert page.locator("#angles .row").count() == 8
                    assert page.locator("#decoders .row").count() == 6
                    assert page.locator("#classes tr").count() == 7
                    assert page.locator("#switches tbody tr").count() == 8
                    measured = float(
                        page.locator("#classes tr").nth(2).locator("td").nth(2).inner_text()
                    )
                    assert abs(measured - data["classes"][key]["shared"][2]) < 0.000051
                    for code, cell in data["diagnostic"][s]["cells"].items():
                        page.locator('#switches tr[data-id="' + code + '"]').click()
                        assert page.locator("#switches .now").get_attribute("data-id") == code
                        score = page.locator("#switches .now td").nth(2).inner_text()
                        assert abs(float(score) - cell["tree canopy"]) < 0.000051
                        assert score in page.locator("#effect").inner_text()
                    page.locator("#switch-controls input").first.click()
                    assert page.locator("#switches .now").get_attribute("data-id") == "011"
                    val = float(page.locator("#decoders .shared b").inner_text())
                    assert abs(val - data["rows"][key]["shared"]["miou"]) < 0.000005
                    for k in page.locator("option").evaluate_all("els=>els.map(el=>el.value)"):
                        page.select_option("#choice", value=k)
                        num = float(page.locator("#interval").inner_text().split()[0])
                        diff = data["metrics"][key]["contrasts"][k]["delta"]
                        assert abs(num / 100 - diff) < 0.0000051
                        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                        assert "undefined" not in page.locator("body").inner_text()
                        assert "NaN" not in page.locator("body").inner_text()
                        n += 1
            assert not failures, failures
            print(size, n, flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
