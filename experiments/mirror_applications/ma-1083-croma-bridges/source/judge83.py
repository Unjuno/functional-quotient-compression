import numpy as np
import torch
from io83 import CONDS, SIMPLE, TAGS
from torch.nn import functional as F
from train83 import metrics, stats


def retrieval(st):
    a = F.normalize(st["sar"])
    b = F.normalize(st["opt"])
    score = a @ b.T
    r = {}
    for side, s in [("sar", score), ("opt", score.T)]:
        order = torch.argsort(s, descending=True, stable=True)
        ids = torch.arange(len(s))
        rank = (order == ids[:, None]).int().argmax(1) + 1
        for k in (1, 5):
            r[f"{side}_r{k}"] = int((rank <= k).sum()) / len(s)
        r[side + "_ranks"] = rank.tolist()
    return r


def bootstrap(cm, events):
    e = np.array(events)
    rng = np.random.default_rng(108310)
    weights = np.zeros((2000, len(e)), dtype=np.float64)
    for name in sorted(set(events)):
        idx = np.where(e == name)[0]
        weights[:, idx] = rng.multinomial(
            len(idx), np.full(len(idx), 1 / len(idx)), 2000
        )
    d = {}
    omit = {}
    for k, x in cm.items():
        m = torch.from_numpy(weights) @ x.double().reshape(len(e), 4)
        d[k] = stats(m.reshape(-1, 2, 2))[:, 0].numpy()
        omit[k] = {z: metrics(x[e != z])["miou"] for z in sorted(set(events))}
    return {
        k: {
            "ci": np.quantile(d["view"] - d[k], [0.025, 0.975]).tolist(),
            "omit": {z: omit["view"][z] - omit[k][z] for z in omit[k]},
        }
        for k in cm
        if k != "view"
    }


def judge(rows, media, gaps, ci):
    index = {(r["condition"], r["method"]): r for r in rows}
    assert len(index) == len(rows) == len(TAGS) * len(CONDS)
    table = {k: index["clean", k] for k in TAGS}
    n, v = table["native"], table["view"]
    support = {
        "events": len(set(media["events"])) >= 3,
        "sites": len(media["events"]) >= 50,
        "geo": min(gaps.values()) >= 100,
        "labels": min(media["counts"][1] / 5000, media["counts"][2] / 500) >= 1,
        "miou": n["miou"] >= 0.55,
        "water": n["water"] >= 0.15,
        "retrieval": (n["sar_r5"] + n["opt_r5"]) / 2 > 5 / len(media["events"]),
    }
    storage = {
        "native": v["bridge_bytes"] <= 0.55 * n["bridge_bytes"],
        "lowrank": v["bridge_bytes"] <= 1.05 * table["lowrank"]["bridge_bytes"],
        "total": v["total_bytes"] < n["total_bytes"],
    }
    points = {k: v["miou"] - table[k]["miou"] >= 0.005 for k in SIMPLE}
    points.update(
        native=v["miou"] - n["miou"] >= -0.010,
        water=v["water"] - n["water"] >= -0.020,
        private=v["miou"] - table["private"]["miou"] >= -0.010,
        transpose=v["miou"] - table["transpose"]["miou"] >= 0.002,
    )
    delta = {z: index[z, "view"]["miou"] - index[z, "native"]["miou"] for z in CONDS}
    points.update(
        shift=delta["shift"] >= -0.020,
        mismatch=delta["mismatch"] >= -0.020,
        speckle=sum(delta[k] for k in CONDS[3:]) / 3 >= -0.020,
        retrieval=all(
            index[z, k][m] == index[z, "native"][m]
            for z in CONDS
            for k in TAGS
            for m in ["sar_r1", "opt_r1", "sar_r5", "opt_r5"]
        ),
    )
    extra = {
        "uncertainty": all(ci[k]["ci"][0] > 0 for k in SIMPLE),
        "omission": min(ci["native"]["omit"].values()) >= -0.02,
        "latency": v["full_ms"] <= 1.15 * n["full_ms"],
    }
    decision = (
        "NOT ESTABLISHED"
        if not all(support.values())
        else "FAIL"
        if not all([*storage.values(), *points.values()])
        else "PASS"
        if all(extra.values())
        else "PROMISING"
    )
    return {
        "decision": decision,
        "support": support,
        "storage": storage,
        "points": points,
        "extra": extra,
        "delta": delta,
    }


def compute(k):
    n, d = 64, 768
    stem = n * 14 * 64 * d + 18 * (12 * n * d * d + 2 * n * n * d) + 2 * 8 * d * d
    fusion = 6 * (16 * n * d * d + 4 * n * n * d)
    bridge = 6 * 2 * n * d * d
    plus = 0
    if k in ("view", "free", "transpose", "private"):
        plus += 6 * n * d * 48
    if k in ("lowrank", "private", "rank60"):
        plus += 6 * n * 4 * d * {"lowrank": 12, "private": 48, "rank60": 60}[k]
    return {
        "total_macs": stem + fusion + plus + n * d,
        "bridge_macs": bridge + plus,
        "gain_ops": 6 * n * 2 * d if k == "gain" else 0,
    }


def summarize(doc, test, times, cm, rc):
    rows = []
    e = np.array(test["events"])
    days = np.array(test["days"])
    parts = {name: e == name for name in sorted(set(e))}
    parts.update({f"day{d}": days == d for d in sorted(set(days))})
    for cond in CONDS:
        for k in TAGS:
            c = cm[cond][k]
            sub = {
                name + "_" + metric: value
                for name, mask in parts.items()
                for metric, value in metrics(c[0][mask]).items()
            }
            elapsed = {
                w + "_" + stat: d[k][stat] if cond == "clean" else ""
                for w, d in times.items()
                for stat in ["ms", "p95", "images_s"]
            }
            b = doc["banks"][k]["bytes"]
            h = doc["records"][k]["head"]["bytes"]
            total = doc["common"]["bytes"] + b + h
            rows.append(
                dict(
                    experiment_id="MA-1083",
                    method=k,
                    condition=cond,
                    **metrics(c[0]),
                    **sub,
                    native_probe_miou=metrics(c[1])["miou"],
                    **{m: v for m, v in rc[cond].items() if "_ranks" not in m},
                    bridge_bytes=b,
                    readout_bytes=h,
                    common_bytes=doc["common"]["bytes"],
                    total_bytes=total,
                    training_examples=58,
                    valid_exposures=sum(doc["media"]["train"]["counts"][1:]),
                    optimizer_updates=0,
                    held_examples=len(e),
                    **compute(k),
                    **elapsed,
                )
            )
    return rows
