"""Predeclared accuracy/footprint/runtime gates. Cluster inference averages the fixed probes."""
from collections import defaultdict
import numpy as np
from common import METHODS, P


def bootstrap(correct, cells, seed):
    # One unit per occupied 0.5-degree cell. Preserve paired methods and shared test images.
    ids, group = np.unique(cells, return_inverse=True)
    rng = np.random.default_rng(seed)
    n = len(ids)
    sizes = np.bincount(group, minlength=n)
    hits = np.column_stack([np.bincount(group, weights=correct[m].mean(0), minlength=n)
                            for m in METHODS])
    draws = rng.multinomial(n, [1/n]*n, size=2000)
    avg = (draws @ hits)/(draws @ sizes)[:, None]
    idx = METHODS.index("mirror")
    return {m: np.quantile(avg[:, idx]-avg[:, j], [.025, .975]).tolist()
            for j, m in enumerate(METHODS)}


def decision(result):
    files = result["generators"]
    gm = files["mirror"]["bytes"]
    gn = files["native"]["bytes"]
    summary = {}
    gate_rows = {}
    confident = True
    valid = True
    for name in ["A", "B"]:
        panel = result["panels"][name]
        stats, ms, times = panel["sites"], panel["methods"], panel["timing"]
        def mean(m, k):
            return float(np.mean([e[k] for e in ms[m]["seeds"].values()]))
        native = mean("native", "accuracy")
        simple = [m for m in METHODS if m not in ("native", "mirror", "compiled")
                  and files[m]["bytes"] <= 1.01*gm]
        best = max(simple, key=lambda m: mean(m, "accuracy"))
        gap = mean("mirror", "accuracy") - mean(best, "accuracy")
        ci = panel["bootstrap_mirror_minus"][best]
        confident &= ci[0] > 0
        support = (native >= .55 and stats["n"] >= 200 and stats["spatial_cells"] >= 12
                   and sum(v > 0 for v in stats["per_class"].values()) >= 8)
        valid &= support
        def speed(m, kind):
            return times["native"][kind]["median_ms"] / times[m][kind]["median_ms"]
        parts = {}
        for m in METHODS:
            diff = {k: min(row[k] - ms["native"]["seeds"][s][k] for s, row in ms[m]["seeds"].items())
                    for k in ["accuracy", "macro_f1"]}
            parts[m] = dict(accuracy=mean(m, "accuracy"), macro_f1=mean(m, "macro_f1"),
                            mse=mean(m, "mse"), agreement=mean(m, "agreement"),
                            worst_accuracy_delta=diff["accuracy"], worst_f1_delta=diff["macro_f1"],
                            kernel_error=ms[m]["kernel"]["relative"],
                            feature_error=ms[m]["feature_relative"], generator_bytes=files[m]["bytes"],
                            total_bytes=ms[m]["total_bytes"], generation_speed=speed(m, "generator"),
                            batch_speed=speed(m, "batch16"))
        q = parts["mirror"]
        gates = dict(support=support, quality=min(q["worst_accuracy_delta"], q["worst_f1_delta"]) >= -.015,
                     kernel=q["kernel_error"] <= .15, generator_bytes=gm <= .4*gn,
                     total_bytes=q["total_bytes"] <= .85*parts["native"]["total_bytes"],
                     generator_speed=q["generation_speed"] >= 1.10, batch_speed=q["batch_speed"] >= .90,
                     simple_gain=gap >= .005, ablation=q["kernel_error"] < parts["rank_r"]["kernel_error"])
        summary[name] = parts
        gate_rows[name] = dict(best=best, eligible=simple, gap=gap, ci95=ci, gates=gates)
    ok = all(all(v["gates"].values()) for v in gate_rows.values())
    label = "NOT ESTABLISHED" if not valid else (
        "FAIL" if not ok else ("PASS" if confident else "PROMISING"))
    return dict(decision=label, gates=gate_rows, means=summary)
