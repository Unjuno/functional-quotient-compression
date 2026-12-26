"""One row per policy, held instrument condition and fit. Conditional uncertainty by event."""

import csv
import io
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from clocks import proxy, times
from contract import atomic, read, sha, write
from events import inputs
from frozen import ALL, ALT, LOG, ROOT, SEEDS, SENSORS, D, allowed, cells
from heads import highpass
from readout import restore_policy
from representation import features
from water import count, facts, stats

SIMPLE = ["native", "gate", "linear", "scalar", "common", "spatial", "direct"]
RICH = ["private", "interpolate", "independent"]
ACT = ["zero", "swap", "fixed"]


def panel(s, r):
    return s + ("_known" if r in D["known"] else "_held")


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def reverse(probe, x, s, r):
    # FP64 identity diagnostic on the fitted direct classifier. Never exported.
    w, b = probe.weight.double(), probe.bias.double()
    c = probe.c[int(s == "s2")].double()
    mask = w[0] != 0
    a = torch.zeros_like(c)
    a[mask] = c[mask] / w[0, mask]
    z = x.double()
    dx = highpass(z)
    alpha = (r - 1) * 0.5
    factored = F.linear(z + dx * (alpha * a), w, b)
    direct = F.linear(z, w, b) + alpha * F.linear(dx, c[None])
    return {
        "zero_columns": int((~mask).sum()),
        "nonrepresentable_columns": int(((~mask) & (c != 0)).sum()),
        "max_coefficient": float(a.abs().max()),
        "max_inverse_logit_error": float((direct - factored).abs().max()),
    }


@torch.inference_mode()
def score(clock):
    allowed("test")
    test = read(LOG / "TEST.json")["media"]["test"]
    data = inputs("test", test)
    target, events = data["y"], data["events"]
    fits = read(LOG / "FIT.json")["final"]
    enc = read(LOG / "PREPARE.json")["encoder"]
    rows, identities = [], []
    counts = np.zeros((len(ALL), len(SEEDS), 8, 60, 2, 2), dtype=np.int64)
    for j, (s, r) in enumerate(cells("test")):
        z = features("test", s, r)
        for h, seed in enumerate(SEEDS):
            rec = fits[str(seed)]
            identity = []
            predictions = {}
            for i, k in enumerate(ALL):
                file = rec["policies"][k]
                net, tag = restore_policy(file)
                assert tag == k
                out = []
                for x in z.split(4):
                    q = net(x, s, r, k)
                    assert torch.isfinite(q).all()
                    out.append(q)
                    if k == "direct":
                        identity.append(reverse(net, x, s, r))
                logits = torch.cat(out)
                pred = logits >= 0
                if k in {"view", "folded"}:
                    predictions[k] = logits
                cm = count(target, pred)
                counts[i, h, j] = cm
                trained = rec["training"][ALT.get(k, k)]
                rows.append(
                    {
                        "experiment_id": "MA-1081",
                        "amendment": "AM-01",
                        "sensor": s,
                        "ratio": r,
                        "gsd_m": r * 10,
                        "panel": panel(s, r),
                        "seed": seed,
                        "method": k,
                        **facts(cm.sum(0)),
                        **{
                            f"{event}_{stat}": v
                            for a, event in enumerate(D["test"])
                            for stat, v in facts(cm[events.numpy() == a].sum(0)).items()
                        },
                        "head_bytes": file["bytes"],
                        "encoder_bytes": enc["bytes"],
                        "total_bytes": file["bytes"] + enc["bytes"],
                        "train_examples": trained["images"],
                        "optimizer_updates": trained["updates"],
                        "valid_tokens": trained["valid_pixels"],
                        "training_s": trained["optimization_s"],
                        **proxy(s, k, r),
                        **times(clock, s, r, k),
                        "prediction_sha256": sha(pred.byte().numpy().tobytes()),
                        "paid_sha256": file["sha256"],
                    }
                )
            a, b = predictions["view"], predictions["folded"]
            different = (a >= 0) != (b >= 0)
            identities.append(
                {
                    "sensor": s,
                    "ratio": r,
                    "seed": seed,
                    "max_abs_logit": float((a - b).abs().max()),
                    "positions": int(a.numel()),
                    "changed_all": int(different.sum()),
                    "changed_valid": int((different & (target >= 0)).sum()),
                    **{k: max(item[k] for item in identity) for k in identity[0]},
                }
            )
        print("scored", s, r, flush=True)
    assert len(rows) == 360 and len(identities) == 24
    return rows, identities, counts, events.numpy()


def weights(events):
    assert np.bincount(events).tolist() == [15, 15, 15, 15]
    g = np.random.default_rng(1081130)
    draws = np.concatenate(
        [g.choice(np.flatnonzero(events == a), size=(2000, 15), replace=True) for a in range(4)],
        axis=1,
    )
    return (np.arange(60) == draws[:, :, None]).sum(1)


def condense(cm, events):
    index = defaultdict(list)
    for j, c in enumerate(cells("test")):
        index[panel(*c)].append(j)
    res = {}
    boot = weights(events)
    for name, idx in index.items():
        assert len(idx) == 2
        scores = {}
        dist = {}
        omit = {}
        for i, k in enumerate(ALL):
            mat = cm[i][:, idx]
            m, w, f = stats(mat.sum(axis=2))
            scores[k] = {
                "miou": float(m.mean()),
                "water_iou": float(w.mean()),
                "macro_f1": float(f.mean()),
                "by_seed": m.mean(axis=1).tolist(),
                "by_event": {
                    q: float(stats(mat[:, :, events == a].sum(2))[0].mean())
                    for a, q in enumerate(D["test"])
                },
            }
            draws = (boot @ mat.reshape(3, 2, 60, 4)).reshape(3, 2, 2000, 2, 2)
            dist[k] = stats(draws)[0].mean(axis=(0, 1))
            omit[k] = np.array([stats(mat[:, :, events != a].sum(2))[0].mean() for a in range(4)])
        cmp = {}
        for k in ALL:
            if k == "view":
                continue
            cmp[k] = {
                "delta": scores["view"]["miou"] - scores[k]["miou"],
                "ci": np.quantile(dist["view"] - dist[k], [0.025, 0.975]).tolist(),
                "omit": (omit["view"] - omit[k]).tolist(),
            }
        res[name] = {
            "scores": scores,
            "simple": max(SIMPLE, key=lambda k: scores[k]["miou"]),
            "strong": max(RICH, key=lambda k: scores[k]["miou"]),
            "vs": cmp,
        }
    return res


def judge(metrics, rows, test):
    counts = test["media"]["test"]["event_counts"]
    support = {
        "all_events": set(counts) == set(D["test"])
        and all(sum(e.values()) == 15 * 576 for e in counts.values()),
        "geography": min(test["gap_km"].values()) >= 100,
        "classes": sum(v["0"] for v in counts.values()) >= 1500
        and sum(v["1"] for v in counts.values()) >= 150,
        "miou": all(x["scores"]["native"]["miou"] >= 0.5 for x in metrics.values()),
        "water": all(metrics[s + "_held"]["scores"]["native"]["water_iou"] >= 0.1 for s in SENSORS),
    }
    head = {k: {r["head_bytes"] for r in rows if r["method"] == k} for k in ALL}
    total = {k: {r["total_bytes"] for r in rows if r["method"] == k} for k in ALL}
    assert all(len(v) == 1 for v in [*head.values(), *total.values()])
    h = {k: v.pop() for k, v in head.items()}
    size = {
        "private": h["view"] <= 0.55 * h["private"],
        "direct": h["view"] <= 1.05 * h["direct"],
        "total": min(total["view"]) < min(total["private"]),
    }
    points, clocks, ci = {}, {}, {}
    for s in SENSORS:
        held = metrics[s + "_held"]
        vs = held["vs"]
        points[s] = {
            "simple": vs[held["simple"]]["delta"] >= 0.005,
            "private": vs[held["strong"]]["delta"] >= -0.01,
            "interventions": all(vs[k]["delta"] >= 0.002 for k in ACT),
            "known": metrics[s + "_known"]["vs"]["native"]["delta"] >= -0.01,
            "omitted": sum(v > 0 for v in vs["direct"]["omit"]) >= 3,
        }
        ci[s] = all(vs[k]["ci"][0] > 0 for k in SIMPLE)
        t = {r["method"]: r for r in rows if r["sensor"] == s and r["ratio"] == 4}
        clocks[s] = {
            "pipeline": t["view"]["full_ms"] <= 1.15 * t["native"]["full_ms"],
            "head": t["view"]["head_ms"] <= 1.5 * t["direct"]["head_ms"],
        }
    if not all(support.values()):
        decision = "NOT ESTABLISHED"
    elif not all(size.values()) or not all(all(v.values()) for v in points.values()):
        decision = "FAIL"
    elif not all(ci.values()) or not all(all(v.values()) for v in clocks.values()):
        decision = "PROMISING"
    else:
        decision = "PASS"
    return {
        "decision": decision,
        "support": support,
        "points": points,
        "storage": size,
        "intervals": ci,
        "clocks": clocks,
    }


def finish(clock):
    rows, identity, cm, regions = score(clock)
    metrics = condense(cm, regions)
    dec = judge(metrics, rows, read(LOG / "TEST.json"))
    (ROOT / "RESULTS_CORE.csv").write_text(csv_text(rows))
    (ROOT / "IDENTITIES.csv").write_text(csv_text(identity))
    write(LOG / "METRICS.json", metrics)
    write(LOG / "DECISION.json", dec)
    buf = io.BytesIO()
    assert 0 <= cm.min() <= cm.max() <= 576
    np.savez_compressed(
        buf,
        counts=cm.astype("<u2"),
        event=regions,
        methods=ALL,
        seeds=SEEDS,
        ratio=[r for _, r in cells("test")],
        sensor=[s for s, _ in cells("test")],
        layout="method,seed,cell,site,true,prediction",
    )
    atomic(LOG / "SITES.npz", buf.getvalue())
    print(dec, flush=True)
    for name, x in metrics.items():
        print(name, {k: round(t["miou"], 5) for k, t in x["scores"].items()}, flush=True)
