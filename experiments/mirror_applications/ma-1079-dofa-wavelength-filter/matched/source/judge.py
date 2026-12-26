"""AM-02 decision includes quality versus ordinary controls at comparable bytes."""
import numpy as np
from common import METHODS


def support(sites, native):
    return sites["n"] >= 150 and sites["spatial_cells"] >= 10 and (
        sum(v > 0 for v in sites["per_class"].values()) >= 8 and native >= 0.55)


def summarize(result):
    files = result["generators"]
    compact = [m for m in METHODS if m not in ("mirror", "native", "compiled") and
               files[m]["bytes"] <= 1.01*files["mirror"]["bytes"]]
    out = {}
    for key, panel in result["panels"].items():
        by_method = panel["methods"]
        latency = panel["timing"]
        means = {}
        for m, row in by_method.items():
            means[m] = {
                mode: {metric: float(np.mean([v[metric] for v in seeds.values()]))
                       for metric in ["accuracy", "macro_f1", "mse"]}
                for mode, seeds in row["scores"].items()}
            means[m].update(bytes=row["bytes"], kernel=row["kernel"]["relative"],
                            gen_speed=latency["native"]["generator"]["median_ms"] /
                            latency[m]["generator"]["median_ms"],
                            batch_speed=latency["native"]["batch16"]["median_ms"] /
                            latency[m]["batch16"]["median_ms"])
        best = max(compact, key=lambda m: means[m]["matched"]["accuracy"])
        q, n = means["mirror"], means["native"]
        gap = q["matched"]["accuracy"] - means[best]["matched"]["accuracy"]
        worse = {metric: min(t[metric]-by_method["native"]["scores"]["matched"][s][metric]
                             for s, t in by_method["mirror"]["scores"]["matched"].items())
                 for metric in ["accuracy","macro_f1"]}
        gates = dict(support=support(panel["sites"], n["matched"]["accuracy"]),
                     quality=min(worse.values()) >= -0.015, kernel=q["kernel"] <= 0.15,
                     storage=(files["mirror"]["bytes"] <= 0.4*files["native"]["bytes"]
                              and q["bytes"]["matched"] <= 0.85*n["bytes"]["matched"]),
                     generator_speed=q["gen_speed"] >= 1.1, batch_speed=q["batch_speed"] >= 0.90,
                     incremental=gap >= .005, ablation=q["kernel"] < means["rank_r"]["kernel"])
        out[key] = dict(means=means, best=best, gap=gap, ci95=panel["paired"][best],
                        worst_seed_delta=worse, gates=gates)
    label = "PASS" if all(v["ci95"][0] > 0 for v in out.values()) else "PROMISING"
    if not all(all(v["gates"].values()) for v in out.values()):
        label = "FAIL"
    if not all(v["gates"]["support"] for v in out.values()):
        label = "NOT ESTABLISHED"
    return {"decision": label, "panels": out, "eligible": compact}
