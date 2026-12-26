"""Paired estimates and separate decisions for readout and angular tests."""

import csv
import io
import numpy as np
import torch

from study import NAMES, SENSORS, WORK, SEEDS, SPEC, LOG, HOME, write
from features80 import loaded
from readout import confusion, miou
from assess import bootstrap, interval
from clocks_ch import head
from decoders import predict
from physical import feature_id

LIMITED = ["half_mix", "half_flip"]
SHARING = [
    ("shared", "private"),
    ("limited", "private"),
    ("shared", "by_role"),
    ("limited", "by_role"),
    ("shared", "mean"),
]
SIMPLE = ["rank8", "gate", "free"]
ROTATIONS = ["rotate", "constant_S"]


def bytes_paid(dev, tag, seed):
    obj = dev["heads"][tag][str(seed)]
    costs = dict(
        trunk_bytes=dev["trunk"]["bytes"],
        stem_bytes=dev["generators"][tag]["bytes"],
        head_bytes=obj["bytes"],
    )
    return {**costs, "bytes": sum(costs.values())}


def timing(trace, tag):
    return {
        **{
            f"{section}_{stat}": trace[section][tag][stat]
            for section in ["gen", "head", "batch"]
            for stat in ["median_ms", "p95_ms"]
        },
        "ips": trace["batch"][tag]["ips"],
    }


@torch.inference_mode()
def tables(dev, events, clocks):
    rows, matrices = [], {}
    for ctx, ps in events.items():
        labels = loaded(WORK, ps["truth"])
        y, scene = labels["y"], labels["scene"]
        for sensor in SENSORS:
            group = ctx + "-" + sensor
            meta = matrices[group] = {}
            for tag in NAMES:
                if ctx == "fit" and tag == "compiled":
                    continue
                record = ps["features"][sensor][feature_id(tag, sensor)]
                x = loaded(WORK, record)["x"]
                meta[tag] = {}
                for seed in SEEDS:
                    out = predict(x, head(dev, tag, seed), sensor, ctx)
                    cms, token = confusion(out.argmax(-1), y, scene)
                    cm = cms.sum(0)
                    meta[tag][str(seed)] = dict(scene=cms.tolist(), token=token.tolist())
                    times = timing(clocks[sensor], tag)
                    rows.append(
                        dict(
                            experiment_id=SPEC["experiment_id"],
                            amendment=SPEC["amendment"],
                            panel=group,
                            method=tag,
                            seed=seed,
                            miou=float(miou(cm)),
                            token_miou=float(miou(token)),
                            pixel_acc=float(np.trace(cm) / cm.sum()),
                            **bytes_paid(dev, tag, seed),
                            **(times if ctx == "test" else {k: "" for k in times}),
                            **clocks[sensor]["mac"][tag],
                            patch_rel=record["patch_rel"],
                            feature_rel=record["feature_rel"],
                        )
                    )
    return rows, matrices


def paired(matrices):
    out = {}
    for key, items in matrices.items():
        draws = np.random.default_rng(108120).integers(0, 8, (4000, 8))
        mean, dist = {}, {}
        for tag, values in items.items():
            counts = np.array([values[str(s)]["scene"] for s in SEEDS])
            assert counts.shape == (5, 8, 7, 7)
            mean[tag] = float(miou(counts.sum(1)).mean())
            dist[tag] = bootstrap(counts, draws)
        mean["limited"] = float(np.mean([mean[k] for k in LIMITED]))
        dist["limited"] = np.mean([dist[k] for k in LIMITED], axis=0)
        best = max(SIMPLE, key=mean.get)
        pairs = [
            *SHARING,
            *(
                (k, b)
                for k in [*LIMITED, "shared", "limited"]
                for b in ["private", "by_role", "shared", "mean"]
                if k != b
            ),
            *(
                (k, b)
                for k in [*ROTATIONS, "inverse_fixed", "constant_fixed", "zero_fixed"]
                for b in [*SIMPLE, "rotate", "constant_S", "shared"]
                if k != b
            ),
        ]
        contrasts = {
            k + "-" + b: dict(delta=mean[k] - mean[b], ci=interval(dist[k] - dist[b])) for k, b in pairs
        }
        out[key] = dict(mean=mean, best=best, contrasts=contrasts)
    return out


def judge(stats, events, rows):
    support = events["test"]["facts"]
    tests = {}
    for s in SENSORS:
        key = "test-" + s
        current = stats[key]
        mean, diff = current["mean"], current["contrasts"]
        old = stats["fit-" + s]["mean"]
        by = {r["method"]: r for r in rows if r["panel"] == key}
        allowed = (
            mean["shared"] >= 0.15
            and sum(v > 0 for v in support["class_support"]) >= 5
            and support["tiles"] >= 120
            and sum(v > 0 for v in support["valid_per_scene"]) >= 7
        )

        def deltas(a, b, diff=diff):
            return diff[a + "-" + b]

        checks = dict(
            support=allowed,
            improves=all(deltas(a, b)["delta"] >= 0.005 for a, b in SHARING),
            halves_positive=all(mean[a] > mean["private"] for a in LIMITED),
            savings=all(by[a]["bytes"] < by["private"]["bytes"] for a in ["shared", *LIMITED]),
            uncertainty=all(deltas(a, b)["ci"][0] > 0 for a, b in SHARING),
            runtime=by["shared"]["batch_median_ms"] <= by["private"]["batch_median_ms"] * 1.15,
        )
        trade = {tag: old[tag] - old["private"] for tag in ["shared", *LIMITED]}
        tests[s] = {
            "sharing": checks,
            "known_minus_private": trade,
            "known_tradeoff": any(v < -0.01 for v in trade.values()),
        }
        for tag, other in [("rotate", "constant_S"), ("constant_S", "rotate")]:
            best = current["best"]
            tests[s][tag] = dict(
                support=allowed,
                beats_other=mean[tag] - mean[other] >= 0.005,
                beats_simple=mean[tag] - mean[best] >= 0.005,
                uncertainty=deltas(tag, best)["ci"][0] > 0,
                preserves=mean[tag] >= mean["shared"] - 0.01,
                savings=by[tag]["bytes"] <= 0.85 * by["shared"]["bytes"],
                runtime=by[tag]["batch_median_ms"]
                <= 1.10 * min(by[b]["batch_median_ms"] for b in ["shared", "gate"]),
            )

    def classify(tag):
        cols = [tests[s][tag] for s in SENSORS]
        if not all(r["support"] for r in cols):
            return "NOT ESTABLISHED"
        if all(all(r.values()) for r in cols):
            return "PASS"
        if all(all(v for k, v in r.items() if k not in ("runtime", "uncertainty")) for r in cols):
            return "PROMISING"
        return "FAIL"

    return dict(
        decision=classify("sharing"),
        sensor_rotation=classify("rotate"),
        constant_orientation=classify("constant_S"),
        checks=tests,
    )


def as_csv(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def finalize(dev, events, clocks):
    rows, matrices = tables(dev, events, clocks)
    metrics = paired(matrices)
    decision = judge(metrics, events, rows)
    (HOME / "RESULTS_CORE.csv").write_text(as_csv(rows))
    for name, obj in [("CONFUSION", matrices), ("METRICS", metrics), ("DECISION", decision)]:
        write(LOG / (name + ".json"), obj)
    print(decision, flush=True)
    for k, r in metrics.items():
        print(k, {m: round(v, 5) for m, v in r["mean"].items()}, flush=True)
