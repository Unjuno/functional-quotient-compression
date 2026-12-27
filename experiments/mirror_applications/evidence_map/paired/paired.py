"""Descriptive within-study contrasts on fixed historical outputs."""

import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def rows(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def read_table(pin, i):
    name = "FRESH_RESULTS.csv" if i in (258, 312) else pin["table"]
    spec = pin["revision"] + ":" + pin["folder"] + "/" + name

    def git(*args):
        return subprocess.check_output(
            ["git", "--git-dir=" + os.environ["ARCHIVE"], *args]
        )

    blob = git("rev-parse", spec).decode().strip()
    data = git("cat-file", "blob", blob)
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == blob
    if name == pin["table"]:
        assert blob == pin["table_blob"]
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")))), name, blob


def cell(i, r):
    w = r.get("world_or_seed") or r.get("seed") or r.get("world")
    c = r.get("teacher_mode") or r.get("condition")
    if i == 1120:
        w, c = w.split("-")
    if "mode" in r:
        if c != "fresh":
            return
        c = r["mode"]
    if "teacher_mode" in r and r["stage"] != "fresh":
        return
    if 12 <= i <= 15 and int(w) - 10000 * i not in (1, 2, 3):
        return
    if i in (76, 79, 121, 156) and int(w) % 100 not in (11, 12, 13):
        return
    if i == 111 and (
        r["split_role"] != "fresh"
        or r["stage_role"] != "3"
        or r["method"] == "exact_teacher"
    ):
        return
    if "split" in r and not r["split"].startswith("fresh"):
        return
    if i == 186 and r["stage"] != "4":
        return
    if i == 189 and r["budget_examples"] != "64":
        return
    if i in (258, 312):
        assert int(w) in range(100 * i + 11, 100 * i + 14)
    if i == 325:
        c = r["status_note"]
    stress = c.startswith(("independent", "unrelated"))
    assert stress or c.startswith(
        ("aligned", "shared", "correlated", "factorized", "rotation-aligned")
    ), c
    return w, "independent" if stress else "aligned", r["method"]


def rate(i, r):
    if i == 1120:
        return 1e6 / float(r["infer_us_per_score"])
    if 12 <= i <= 15:
        return float(json.loads(r["status_note"])["inference_examples_per_second"])
    if i == 282:
        assert r["secondary_metric"] == "inference_examples_per_s"
        return float(r["secondary_value"])
    if i in (121, 276, 288, 292):
        return float(
            re.search(
                r"(?:tokens_per_s|inference_examples_per_s)=([.0-9e+\-]+)",
                r["status_note"],
            )[1]
        )
    for k in [
        "inference_examples_per_s",
        "inference_examples_per_second",
        "examples_per_s",
    ]:
        if k in r:
            return float(r[k])


def measure(i, group):
    r = group[0]
    if i == 8:
        assert len(group) == 2
        assert all(
            len({t[k] for t in group}) == 1
            for k in r
            if k not in ("training_wall_seconds", "inference_examples_per_second")
        )
    elif i == 111:
        assert sorted(t["evaluated_role"] for t in group) == list("0123")
    else:
        assert len(group) == 1, (i, len(group), r["method"])
    k = next(
        (
            k
            for k in [
                "heldout_mse",
                "teacher_kl",
                "activation_mse",
                "mean_seen_mse",
                "heldout_task1_mse",
                "normalized_mse",
                "task_output_norm_mse",
                "filtered_mrr",
            ]
            if k in r
        ),
        "primary_value",
    )
    if i == 156:
        k = "secondary_value"
    metric = {
        "primary_value": r.get("primary_metric"),
        "secondary_value": r.get("secondary_metric"),
    }.get(k, k)
    size = {
        int(
            t.get("serialized_bytes")
            or t.get("serialized_model_bytes")
            or t.get("inference_payload_bytes")
        )
        for t in group
    }
    q = mean(float(t[k]) for t in group)
    assert len(size) == 1 and min(size) > 0 and math.isfinite(q)
    hz = median(rate(i, t) for t in group) if rate(i, r) is not None else None
    if hz is not None:
        assert math.isfinite(hz) and hz > 0
    return dict(metric=metric, quality=q, bytes=min(size), rate=hz)


def study(d, p):
    i = int(d["id"][3:])
    raw, table, blob = read_table(p, i)
    groups = defaultdict(list)
    for r in raw:
        key = cell(i, r)
        if key:
            groups[key].append(r)
    worlds = sorted({w for w, c, m in groups})
    methods = sorted({m for w, c, m in groups})
    assert len(worlds) == (
        1 if i == 325 else 4 if i in (260, 261, 265, 271, 272, 273) else 3
    ), (i, worlds)
    obs = []
    gaps = []
    for w in worlds:
        g = []
        for c in ("aligned", "independent"):
            values = {m: measure(i, groups[w, c, m]) for m in methods}
            assert len({v["metric"] for v in values.values()}) == 1
            assert len({v["rate"] is None for v in values.values()}) == 1
            a, b, s = [values[d[k]] for k in ("proposed", "reference", "simple")]
            sign = -1 if i in (260, 1120) else 1
            loss = lambda v: sign * v["quality"]
            g.append(loss(a) - loss(b))
            for m, v in values.items():
                dominated = [
                    n
                    for n, t in values.items()
                    if t["bytes"] <= v["bytes"]
                    and loss(t) <= loss(v)
                    and (t["bytes"] < v["bytes"] or loss(t) < loss(v))
                ]
                obs.append(
                    dict(
                        id=d["id"],
                        world=w,
                        condition=c,
                        method=m,
                        **v,
                        frontier=int(not dominated),
                        dominators="|".join(dominated),
                    )
                )
        gaps.append(g[1] - g[0])
    result = dict(
        **d,
        status=p["local_status"],
        metric=a["metric"],
        higher=int(sign == -1),
        pairs=len(worlds) if i != 325 else 0,
        delta=mean(gaps),
        positive=sum(x > 1e-9 for x in gaps) if i != 325 else None,
        revision=p["revision"],
        folder=p["folder"],
        table=table,
        blob=blob,
    )
    for c in ("aligned", "independent"):

        def pick(k):
            return [o for o in obs if o["condition"] == c and o["method"] == d[k]]

        x = pick("proposed")
        for k in ("proposed", "reference", "simple"):
            y = pick(k)
            result[c + "_" + k] = mean(t["quality"] for t in y)
            result[c + "_" + k + "_bytes"] = median(t["bytes"] for t in y)
        result[c + "_frontier"] = sum(v["frontier"] for v in x)
        result[c + "_rate_ratio"] = (
            median(u["rate"] / v["rate"] for u, v in zip(x, pick("reference")))
            if x[0]["rate"]
            else None
        )
    return result, obs


def build():
    pins = {p["id"]: p for p in rows(ROOT.parent / "PINS.csv") if p["variant"] == "1"}
    summary = []
    allobs = []
    for d in rows(ROOT / "DESIGN.csv"):
        r, o = study(d, pins[d["id"]])
        summary.append(r)
        allobs.extend(o)
    for path, data in [("SUMMARY.csv", summary), ("OBSERVATIONS.csv", allobs)]:
        with (ROOT / path).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print(len(summary), len(allobs), Counter(t["status"] for t in summary))


if __name__ == "__main__":
    build()
