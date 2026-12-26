"""Paired measurement reduction for AM-02."""
import argparse
from collections import defaultdict
import csv
import io
import json
import statistics

import numpy as np

from pack import THIS, MODES
from bench import RUN
from panels import AUDIT


def csv_text(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def metrics(record, original):
    r = {k: v for k, v in record.items() if k not in ("gcd", "ns")}
    ns = record["ns"]
    r.update(gcd="|".join(map(str, record["gcd"])),
             batch=512, repeats=len(ns), p50_ms=np.median(ns) / 1e6,
             p95_ms=np.quantile(ns, .95) / 1e6, qps=512e9 / statistics.mean(ns),
             auc=original["metrics"]["overall"]["auc"], warm=original["metrics"]["warm"]["auc"],
             loss=original["metrics"]["overall"]["loss"])
    return r


def reduce_rows(records, originals):
    pairs = defaultdict(dict)
    groups = defaultdict(list)
    rows = []
    for r in records:
        key = (r["panel"], r["seed"], r["method"])
        row = metrics(r, originals[key])
        pairs[(*key[:2], r["mode"])][r["method"]] = row
        groups[(key[0], key[2], r["mode"])].append(row)
        rows.append(row)
    assert len(pairs) == 24 and all(len(g) == 38 for g in pairs.values())
    assert len(groups) == 2 * 38 * 4 and all(len(v) == 3 for v in groups.values())
    checks = []
    for (panel, seed, mode), models in sorted(pairs.items()):
        ref = models["qr_add"]
        for k, r in sorted(models.items()):
            if ".compact." not in k or k.split(".")[-1] not in ("plain", "rotate"):
                continue
            b = r["bytes"] / ref["bytes"]
            t = r["qps"] / ref["qps"]
            d1, d2, d3 = (r[metric] - ref[metric] for metric in ("auc", "warm", "loss"))
            ok = b <= .90 and t >= .80
            quality = d1 >= -.005 and d2 >= -.005 and d3 <= .002
            checks.append(dict(panel=panel, seed=seed, mode=mode, method=k, size_ratio=b, speed_ratio=t,
                               without_stride_ratio=r["bytes_without_stride"] / ref["bytes_without_stride"],
                               d_auc=d1, d_warm=d2, d_loss=d3,
                               storage=b <= .90, speed=t >= .80, performance=ok,
                               quality=quality, joint=ok and quality))
    totals = []
    for mode in MODES:
        for method in sorted({c["method"] for c in checks}):
            block = [c for c in checks if (c["mode"], c["method"]) == (mode, method)]
            assert len(block) == 6
            totals.append(dict(mode=mode, method=method,
                               **{k: sum(c[k] for c in block)
                                  for k in ["storage", "speed", "performance", "quality", "joint"]},
                               worst_size=max(c["size_ratio"] for c in block),
                               worst_stride_one=max(c["without_stride_ratio"] for c in block),
                               worst_qps=min(c["speed_ratio"] for c in block)))
    summaries = []
    for (panel, method, mode), g in sorted(groups.items()):
        base = groups[(panel, method, "native")]
        constant = ("bytes", "tensor_bytes", "index_bytes", "resident_index", "header_bytes", "bytes_without_stride")
        assert all(len({r[k] for r in g}) == 1 for k in constant)
        summaries.append(dict(panel=panel, method=method, mode=mode,
                              **{k: g[0][k] for k in constant},
                              **{k: statistics.mean(r[k] for r in g)
                                 for k in ["auc", "warm", "loss", "qps", "p50_ms", "p95_ms"]},
                              vs_native_bytes=g[0]["bytes"] / base[0]["bytes"],
                              vs_native_speed=sum(r["qps"] for r in g) / sum(r["qps"] for r in base)))
    return {"RESULTS_CORE.csv": csv_text(rows), "runs/checks.csv": csv_text(checks),
            "runs/counts.csv": csv_text(totals), "runs/summary.csv": csv_text(summaries)}


def table_files():
    bench = json.loads(RUN.read_text())
    a = json.loads(AUDIT.read_text())
    originals = {(r["panel"], r["seed"], r["name"]): r for r in a["records"] + a["folded"]}
    return reduce_rows(bench["records"], originals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for key, text in table_files().items():
        path = THIS / key
        if args.check:
            assert path.read_bytes() == text.encode()
        else:
            path.write_bytes(text.encode())
        print(key, len(text))
