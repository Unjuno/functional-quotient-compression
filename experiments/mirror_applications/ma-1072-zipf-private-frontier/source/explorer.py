"""Build a portable, local explorer from the checked panel aggregates. No event data."""
from pathlib import Path
import csv
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]


def build(destination):
    data=ROOT/"PANEL_MEANS.csv"
    with data.open(newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==266
    audit=ROOT/"runs/audit.json"
    sha=hashlib.sha256(audit.read_bytes()).hexdigest()
    check=json.loads((ROOT/"VERIFICATION.json").read_text())
    assert check["evidence_sha256"]==sha and check["metric_replay"]["checked"]
    for row in rows:
        for k,v in list(row.items()):
            if k=="selected":
                row[k]=v=="True"
            elif k not in ("panel","method"):
                row[k]=float(v) if v else None
    assert sum(bool(r["selected"]) for r in rows)==2
    packed=json.dumps(rows,separators=(",",":"),ensure_ascii=False).replace("<","\\u003c")
    template=Path(__file__).with_name("explorer.html").read_text()
    result=template.replace("__PANEL_DATA__",packed).replace("__DECISION__",check["decision"]).replace("__HASH__",sha)
    destination.write_text(result)
    print(destination, len(result.encode("utf8")), "bytes")


if __name__=="__main__":
    build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"EXPLORER.html")
