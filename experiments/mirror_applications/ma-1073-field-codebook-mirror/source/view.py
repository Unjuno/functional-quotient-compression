"""Create an offline, aggregate-only view of verified AM-01 and AM-02 files."""
from pathlib import Path
import argparse
import csv
import json
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render():
    pack = ROOT / "packaging"
    check = json.loads((ROOT / "VERIFICATION.json").read_text())
    extra = json.loads((pack / "VERIFICATION.json").read_text())
    assert check["audit_sha256"] == digest(ROOT / "runs/audit.json")
    assert extra["benchmark_sha256"] == digest(pack / "runs/benchmark.json")
    assert check["metric_replay"]["checked"] and extra["metric_replay"]["checked"]
    with (pack / "runs/summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (ROOT / "runs/summary.csv").open(newline="") as stream:
        source = {(r["panel"], r["method"]): r for r in csv.DictReader(stream)}
    assert len(rows) == 304 and len(source) == 76
    for r in rows:
        ref = source[r["panel"], r["method"]]
        assert abs(float(ref["overall_auc"]) - float(r["auc"])) < 1e-12
        for k in ("warm_loss", "fallback_user_bce_delta", "fallback_movie_bce_delta"):
            r[k] = ref[k]
        for key, v in list(r.items()):
            if key not in ("mode", "method", "panel"):
                r[key] = float(v)
    data = dict(rows=rows, selected=check["selected"], decision=check["decision"],
                sha=check["audit_sha256"], deploy=extra["benchmark_sha256"])
    packed = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("view.html").read_text()
    return template.replace("__AGGREGATES__", packed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    target = ROOT / "EXPLORER.html"
    if args.check:
        assert target.read_text() == render()
    else:
        target.write_text(render())
    print(target.name, target.stat().st_size)
