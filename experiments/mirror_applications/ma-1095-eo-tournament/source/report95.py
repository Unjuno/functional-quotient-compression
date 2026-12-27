import json, csv, hashlib
from pathlib import Path
import numpy as np


def mark(rows, lower=False):
    for a in rows:
        for field, keys in [
            ("storage_front", ("quality", "bytes")),
            ("pareto", ("quality", "bytes", "seconds")),
        ]:

            def vector(r):
                return tuple(r[k] if k != "quality" or lower else -r[k] for k in keys)

            x = vector(a)
            candidates = [vector(b) for b in rows if None not in vector(b)]
            a[field] = (
                None
                if None in x
                else not any(
                    x != y and all(j <= i for i, j in zip(x, y)) for y in candidates
                )
            )


def f1(y, p):
    return sum(
        ((y == c) & (p == c)).sum() / max(1, (y == c).sum() + (p == c).sum())
        for c in [0, 1]
    )


def current():
    enc, rows = [
        json.loads(Path("runs/" + s + ".json").read_text())
        for s in ["fresh", "fresh-heads"]
    ]
    out = []
    for dst in ["L30", "S30"]:
        panel = []
        for k, m in sorted(set((r["k"], r["m"]) for r in rows if r["dst"] == dst)):
            a = [r for r in rows if (r["dst"], r["k"], r["m"]) == (dst, k, m)]
            g = np.array(a[0]["sites"])
            y = np.array(a[0]["y"])

            def score(p, g=g, y=y):
                return np.mean([f1(y[g == s], p[g == s]) for s in np.unique(g)])

            fs = [score(np.array(r["pred"])) for r in a]
            e = enc[("substitute" if m == "substitute" else k) + dst]
            panel.append(
                dict(
                    target=dst,
                    model=k,
                    method=m,
                    quality=np.mean(fs),
                    majority=score(np.zeros_like(y)),
                    bytes=e["price"][0] + a[0]["head"],
                    seconds=e["wall"] + np.mean([r["wall"] for r in a]),
                    head=a[0]["head"],
                    fit_s=sum(
                        r["fit"]
                        for r in rows
                        if (r["dst"], r["k"]) == (dst, k)
                        and r["m"]
                        in {
                            "lora": ["native", "lora"],
                            "wrong": ["view"],
                            "substitute": ["native"],
                        }.get(m, [m])
                    )
                    / len(a),
                    updates=200 if m == "lora" else 100,
                    n=len(y),
                    sites=len(set(g)),
                    tokens=len(y) * 10,
                    seed_f1=json.dumps(fs),
                )
            )
        mark(panel)
        out.extend(panel)
    return out


def archive():
    out = []
    pins = {}
    for i in range(1079, 1095):
        p = next(Path("..").glob(f"ma-{i}*/RESULTS_CORE.csv"))
        pins[str(i)] = hashlib.sha256(p.read_bytes()).hexdigest()
        rows = list(csv.DictReader(p.read_text().splitlines()))
        group = {
            1079: ["condition"],
            1080: ["panel"],
            1081: ["sensor", "ratio"],
            1083: ["condition"],
            1084: ["target"],
            1088: ["source"],
            1089: ["sensor", "ratio"],
            1093: ["condition"],
            1094: ["target", "shift"],
        }.get(i, [])
        metric = {
            1079: "secondary_value",
            1082: "macro_f1",
            1084: "mae",
            1085: "site_f1",
            1086: "f1",
            1087: "f1",
            1090: "f1",
            1091: "f1",
            1092: "f1",
            1094: "mae",
        }.get(i, "miou")
        if i in (1087, 1088):
            group.append("access")
            for r in rows:
                r["access"] = (
                    "reference" if r["method"] in ("cal", "reference") else "standard"
                )
        for key in sorted(set(tuple(r[g] for g in group) for r in rows)):
            panel = []
            pool = [r for r in rows if tuple(r[g] for g in group) == key]
            for name in sorted(set((r["method"], r.get("rows", "")) for r in pool)):
                a = [r for r in pool if (r["method"], r.get("rows", "")) == name]

                def timing(r, i=i):
                    if i == 1079:
                        return float(r["wall_time_s"])
                    if i in (1080, 1081):
                        return float(r["batch_ms"]) / 1000
                    if i in (1082, 1083):
                        return float(r["full_ms"]) / 1000
                    if i in (1085, 1086, 1087, 1091, 1092):
                        return float(r.get("encoder_s", r.get("read_s"))) + float(
                            r["head_s"]
                        )
                    return float(r.get("wall_s", r.get("wall")))

                costs = {
                    int(r.get("bytes", r.get("total_bytes", r.get("serialized_bytes"))))
                    for r in a
                }
                times = [
                    timing(r) for r in a if r.get("batch_ms", r.get("full_ms", "1"))
                ]
                panel.append(
                    dict(
                        id=i,
                        panel="/".join(key),
                        method=name[0],
                        budget=name[1],
                        metric=metric,
                        quality=np.mean([float(r[metric]) for r in a]),
                        bytes=max(costs),
                        timed=len(times),
                        seconds=np.mean(times) if times else None,
                        rows=len(a),
                    )
                )
            mark(panel, metric == "mae")
            out.extend(panel)
    return out, pins


def write(file, rows):
    with open(file, "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    write("RESULTS_CORE.csv", current())
    a, b = archive()
    write("runs/archive.csv", a)
    Path("runs/pins.json").write_text(json.dumps(b, indent=2))
