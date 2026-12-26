"""Check data bindings, eligibility filters, mode switches and responsive layout."""

import json
import sys
from itertools import product

import frontier as f
from playwright.sync_api import sync_playwright


def screen(subset=False):
    studies = list(f.PANELS)[:3] if subset else list(f.PANELS)
    data = {k: f.collect(k) for k in studies}
    if subset:
        page_html = (f.ROOT / "template.html").read_text().replace("__FRONT__", json.dumps(data))
    else:
        page_html = (f.ROOT / "DOFA.html").read_text()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/chromium", headless=True, args=["--no-sandbox"]
        )
        for width in [375, 810, 1350]:
            pg = browser.new_page(viewport={"width": width, "height": 980})
            fails = []
            pg.on("pageerror", lambda msg, fails=fails: fails.append(str(msg)))
            pg.on("request", lambda req, fails=fails: fails.append(req.url))
            pg.set_content(page_html)
            assert not fails, fails
            assert pg.locator("#focus").input_value() == "rank8_dc"
            pg.check("#zoom")
            assert pg.locator("circle[data-item]").count() == sum(
                v["saving"] > 0 for v in data["mean"]["points"].values()
            )
            pg.uncheck("#zoom")
            pg.locator("#list tr").last.click()
            assert pg.locator("#list tr").last.get_attribute("class") == "selected"
            count = 0
            for name, key in product(studies, ["bytes", "mac", "gen", "batch", "all"]):
                tab = data[name]
                tests = []
                for opened, filtered, frontier, limit in product(
                    [True, False], [True, False], [True, False], [0.0, 0.5, 5.0]
                ):
                    available = tab["dominators"][key + ("-dynamic" if opened else "-any")]
                    methods = {m: tab["points"][m] for m in available}
                    eligible = [
                        k for k, v in methods.items() if v["worst_delta"] >= -limit - 1.0e-10
                    ]
                    shown = [
                        k
                        for k in available
                        if (not frontier or not available[k]) and (not filtered or k in eligible)
                    ]
                    tests.append(
                        {
                            "tag": name,
                            "key": key,
                            "opened": opened,
                            "filtered": filtered,
                            "frontier": frontier,
                            "limit": limit,
                            "shown": sorted(shown),
                            "best": min(methods[k]["bytes"] for k in eligible),
                        }
                    )
                result = pg.evaluate(
                    """args=>args.map(t=>{
                     const pin=id=>document.getElementById(id);
                     pin('study').value=t.tag;pin('mode').value=t.key;pin('dynamic').checked=t.opened;
                     pin('filter').checked=t.filtered;pin('front').checked=t.frontier;
                     pin('limit').value=String(t.limit);
                     pin('limit').dispatchEvent(new Event('input'));
                     const ids=Array.from(document.querySelectorAll('#list tr')).map(r=>r.dataset.key).sort();
                     const text=document.body.innerText;
                     return [JSON.stringify(ids)===JSON.stringify(t.shown),pin('outcome').innerText.includes(t.best.toLocaleString('ja-JP')),
                       pin('plot').querySelectorAll('[data-item]').length===ids.length,
                       document.documentElement.scrollWidth<=window.innerWidth,
                       !text.includes('undefined')&&!text.includes('NaN')&&!text.includes('null')]
                })""",
                    tests,
                )
                assert all(all(v) for v in result), [
                    (i, v) for i, v in enumerate(result) if not all(v)
                ][:3]
                count += len(tests)
            assert not fails, fails
            print(width, count, "combinations", flush=True)
            pg.close()
        browser.close()


if __name__ == "__main__":
    screen("--subset" in sys.argv)
