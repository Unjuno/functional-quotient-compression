"""Development-only selection, predefined scorers, paired gate accounting."""
import numpy as np

from cohorts import P, TRAIN, BASES, BUDGETS, PANELS, OPS
from serving import NAMES, cached, direct
from metrics import summary


def base_selection(records):
    eps = TRAIN["base_epochs"]
    assert {(r["panel"], r["seed"]) for r in records} == {
        (w["name"], s) for w in PANELS for s in P["development"]["worlds_or_seeds"]}
    assert len(records) == 4
    def mean_loss(k, e):
        return np.mean([r["methods"][k]["hist"][str(e)]["loss"] for r in records])
    return {k: 0 if k == "prior" else min(eps, key=lambda e: (mean_loss(k, e), e)) for k in BASES}


def select(records):
    by_k = {}
    for k in BUDGETS:
        rows = [r["private"][direct("rotate", k)]["metrics"]["overall"] for r in records]
        by_k[str(k)] = {field: float(np.mean([r[field] for r in rows])) for field in ("auc", "loss")}
    choice = min(BUDGETS, key=lambda k: (-by_k[str(k)]["auc"], by_k[str(k)]["loss"], k))
    return dict(epochs=base_selection(records), k=choice, development_by_k=by_k)


def masks(train, sample, keys):
    items = sample.x[:, 1].numpy()
    warm = np.isin(items, train.x[:, 1].numpy())
    parts = dict(overall=np.ones(len(items), bool), seen=warm, cold=~warm)
    for k, ids in keys.items():
        hit = np.isin(items, ids.numpy())
        parts["hit" + str(k)] = hit
        parts["miss" + str(k)] = ~hit
    return parts


def quality(y, z, subsets):
    return {k: summary(y[mask], z[mask]) for k, mask in subsets.items()}


def assess(records, times, f):
    k = f["k"]
    checks = []
    for w in PANELS:
        for seed in f["seeds"]:
            panel = w["name"]
            def matching(r):
                return (r["panel"], r["seed"]) == (panel, seed)
            g = {r["name"]: r for r in records if matching(r)}
            t = {r["name"]: r for r in times if matching(r) and r["batch"] == 512}
            assert set(g) == set(t) == set(NAMES)
            def val(n, key="auc"):
                return g[n]["metrics"]["overall"][key]
            def speed(n):
                return t[n]["qps"]
            def size(n):
                return g[n]["bytes"]
            lazy = direct("rotate", k)
            candidate = cached("rotate", k)
            comparable = {op: [direct(op, k), cached(op, k)] for op in ["dhe", *OPS] if op != "rotate"}
            for method in BASES:
                if method not in ("prior", "full", "dhe") and size(method) <= size(candidate) * 1.01:
                    comparable[method] = [method]
            winner = min(comparable, key=lambda op: (-max(val(n) for n in comparable[op]),
                                                       min(val(n, "loss") for n in comparable[op]), op))
            best = min(comparable[winner], key=lambda n: (-val(n), val(n, "loss"), n))
            fastest = max(comparable[winner], key=speed)
            check = g[candidate]["replay"]
            fidelity = (check["equivalent"] and
                        abs(val(candidate) - val(lazy)) <= 1e-4 and
                        abs(val(candidate, "loss") - val(lazy, "loss")) <= 1e-5)
            materialized = dict(fidelity=fidelity, storage=size(candidate) <= 2 * size(lazy)
                               and size(candidate) < size("full"), speed=speed(candidate) >= 1.15 * speed(lazy),
                               p99=t[candidate]["p99_ms"] <= 1.1 * t[lazy]["p99_ms"])
            views = dict(auc=val(candidate) - val(best) >= .003,
                         loss=val(candidate, "loss") - val(best, "loss") <= .001,
                         throughput=speed(candidate) >= speed(fastest) * .8)
            checks.append(dict(panel=panel, seed=seed, k=k, materialized=materialized, views=views,
                               reference=best, fastest_reference=fastest,
                               auc_delta=val(candidate) - val(best),
                               loss_delta=val(candidate, "loss") - val(best, "loss"),
                               speed_vs_best=speed(candidate) / speed(fastest),
                               speedup=speed(candidate) / speed(lazy),
                               p99_ratio=t[candidate]["p99_ms"] / t[lazy]["p99_ms"]))
    count = sum(all(c["materialized"].values()) for c in checks)
    joint = sum(all(c["materialized"].values()) and all(c["views"].values()) for c in checks)
    return dict(cpu="PROMISING" if joint == len(checks) else "FAIL", checks=checks,
                passes_conversion=count, passes_joint=joint, device="CPU")
