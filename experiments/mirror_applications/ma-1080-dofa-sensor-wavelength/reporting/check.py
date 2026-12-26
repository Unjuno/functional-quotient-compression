"""Exercise the offline comparison across viewports and all controls."""

from pathlib import Path

from playwright.sync_api import sync_playwright

from report import gather


def main():
    src = (Path(__file__).resolve().parents[1] / "EXPLORER.html").read_text()
    data = gather()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True, args=["--no-sandbox"]
        )
        for width in (375, 768, 1366):
            page = browser.new_page(viewport={"width": width, "height": 980})
            errors = []
            requests = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda req: requests.append(req.url))
            page.set_content(src)
            assert not errors
            assert page.locator("#status").inner_text() == data["decision"]["decision"]
            checks = 0
            for s in ["L", "S"]:
                page.click(f'#sensor button[data-id="{s}"]')
                for context in ["test", "fit"]:
                    page.click(f'#context button[data-id="{context}"]')
                    ref = data["panels"][context + "-" + s]
                    assert len(ref["rows"]) == page.locator("#table tr").count()
                    assert len(ref["rows"]) == page.locator(".graphrow").count()
                    assert page.locator("#bands .held").count() == int(context == "test")
                    result = page.locator("#mirror").inner_text()
                    assert result == f"{ref['rows']['mirror']['miou']:.5f}"
                    assert page.locator("#ablation dd").count() == 4
                    assert page.locator("#table .key-best").count() == 1
                    assert page.locator("#bars .key-best").count() == 1
                    for mode in page.locator("#metric option:enabled").evaluate_all(
                        "ops=>ops.map(o=>o.value)"
                    ):
                        page.select_option("#metric", mode)
                        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                        body = page.locator("body").inner_text()
                        assert not any(w in body for w in ["undefined", "NaN", "null"])
                        checks += 1
                    assert page.locator("#metric option:disabled").count() == (
                        0 if context == "test" else 2
                    )
            assert not errors and not requests
            print(width, checks, "views", flush=True)
            page.close()
        browser.close()


if __name__ == "__main__":
    main()
