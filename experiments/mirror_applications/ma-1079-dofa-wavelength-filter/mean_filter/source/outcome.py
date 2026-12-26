"""Evaluate the ordinary moment and the orthogonal addition separately."""
import numpy as np
from moment import NAMES


def paired(v, cells, seed):
    groups, ids = np.unique(cells, return_inverse=True)
    counts = np.bincount(ids)
    boot = np.random.default_rng(seed).multinomial(len(groups), np.full(len(groups),1/len(groups)), 2000)
    weights = boot/(boot@counts)[:,None]
    totals = np.column_stack([np.bincount(ids,weights=v[m].mean(axis=0)) for m in NAMES])
    means = weights @ totals
    return {target:{m:np.quantile(means[:,NAMES.index(target)]-means[:,i],[.025,.975]).tolist()
                    for i,m in enumerate(NAMES)} for target in ["rank8_dc","mirror_dc"]}


def summary(raw):
    output = {}
    primary_ok, special_ok, strict, valid = True, True, True, True
    locations = raw["sites"]
    files = raw["files"]
    for name, p in raw["lists"].items():
        stats = {}
        for m,row in p["methods"].items():
            a = {metric:float(np.mean([v[metric] for v in row["scores"].values()]))
                 for metric in ("accuracy","macro_f1","agreement","mse")}
            clocks=p["timing"][m]
            a.update(bytes=row["bytes"], feature=row["feature"], kernel=row["kernel"],
                     generator_ms=clocks["generator"]["median_ms"], batch_ms=clocks["batch16"]["median_ms"])
            stats[m]=a
        q,n,r8,ac,r9,r11,rot,free = [stats[k] for k in (
            "rank8_dc","native","rank8","rank8_ac","rank9","rank11","mirror_dc","free_dc")]
        eligible = (locations["n"] >= 150 and locations["spatial_cells"] >= 10
                    and sum(v>0 for v in locations["per_class"].values()) >= 8
                    and n["accuracy"]>=.55 and p["max_moment_error"]<=1e-6)
        valid &= eligible
        def utility(obj):
            return obj["accuracy"]>=n["accuracy"]-.015 and obj["macro_f1"]>=n["macro_f1"]-.015 and obj["agreement"]>=.94
        gates = dict(quality=utility(q), feature=q["feature"]<=.70*min(r8["feature"],ac["feature"]),
                     agreement=q["agreement"]>=max(r8["agreement"],ac["agreement"])+.02,
                     bytes=q["bytes"]<r9["bytes"] and q["bytes"]<=.85*n["bytes"],
                     gen=q["generator_ms"]<=.9*n["generator_ms"],
                     batch=n["batch_ms"]>=.85*q["batch_ms"],
                     vs_rank11=q["accuracy"]>=r11["accuracy"]-.01)
        secondary = dict(quality=utility(rot),
                    accuracy=rot["accuracy"]>=max(r11["accuracy"],free["accuracy"])+.005,
                    bytes=files["mirror_dc"]["bytes"]<=1.01*files["free_dc"]["bytes"],
                    time=rot["generator_ms"]<=1.1*free["generator_ms"])
        strict_here = (q["agreement"]>=r9["agreement"] and
                       all(p["intervals"]["rank8_dc"][v][0]>0 for v in ("rank8","rank8_ac")))
        primary_ok &= all(gates.values())
        special_ok &= all(secondary.values())
        strict &= strict_here
        output[name] = dict(means=stats, eligible=eligible, primary=gates, secondary=secondary,
                            additional_pass=strict_here)
    if valid:
        first = ("PASS" if strict else "PROMISING") if primary_ok else "FAIL"
        second = "PROMISING" if special_ok else "FAIL"
    else:
        first = second = "NOT ESTABLISHED"
    return dict(experiment_id="MA-1079", amendment="AM-04", decision=first,
                orthogonal_decision=second, lists=output)
