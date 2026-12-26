"""Build the Japanese, self-contained registry viewer from checked paths and live claims."""
import argparse
from collections import Counter,defaultdict
import json

from verify import MA,ROOT,read,key,validate,check_coverage,file_digest

REPO = "https://github.com/Unjuno/functional-quotient-compression/blob/"


def assemble():
    pins = read(ROOT/"PINS.csv")
    verification = json.loads((ROOT/"VERIFICATION.json").read_text())
    assert all(file_digest(ROOT/name)==sha for name,sha in verification["hashes"].items())
    ideas = read(MA/"IDEA_REGISTRY.csv")
    claims = read(MA/"CLAIM_LEDGER.csv")
    check_coverage(pins,claims,ideas)
    byid = {r["id"]:r for r in claims}
    tests = {key(r):r for r in json.loads((ROOT/"HISTORICAL_CHECKS.json").read_text())["tests"]}
    checks = {key(r):r for r in read(ROOT/"CHECKS.csv")}
    assert len(checks)==len(pins)==verification["pins"]
    variants = defaultdict(list)
    for p in pins:
        meta = checks[key(p)]
        item = dict(variant=p["variant"],scope=p["scope"],source=p["source"],status=p["local_status"],
                    revision=p["revision"],folder=p["folder"],note=p["note"],rows=meta["table_rows"],
                    replay=meta["reported_replay"],roundtrip=meta["reported_roundtrip"],
                    tests=tests.get(key(p),{}).get("tests_passed"),stage=tests.get(key(p),{}).get("stage"))
        assert item["revision"] and meta["id"]==p["id"]
        item["files"] = {kind:[rev,path] for kind,rev,path,_ in validate(p)}
        variants[p["id"]].append(item)
    entries = []
    for r in ideas:
        c = byid.get(r["id"],{})
        item = dict(r,claim=c.get("scoped_claim",""),limits=c.get("notes",""),
                    lane=c.get("evidence_lane",""),variants=variants[r["id"]])
        if item["claim"] and item["claim"] in item["worker_note"]:
            item["worker_note"] = item["worker_note"].replace(item["claim"],"").strip()
        entries.append(item)
    return dict(entries=entries,registry=Counter(r["status"] for r in ideas),references=REPO,
                ledger=len(claims),pins=len(pins),date="2026-12-26",rechecked=len(tests))


def render():
    data = json.dumps(assemble(),ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    template = (ROOT/"viewer.html").read_text()
    assert template.count("__MAP_JSON__")==1
    return template.replace("__MAP_JSON__",data)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    output = ROOT/"MAP.html"
    page = render()
    if args.check:
        assert page==output.read_text()
    else:
        output.write_text(page)
    print(output.name,len(page.encode()),file_digest(output))
