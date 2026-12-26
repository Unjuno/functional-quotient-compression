"""Post-outcome diagnostic. No fitting, filtering, new masks or change to any gate."""

import csv
import io
import json
import sys
from hashlib import sha256
from itertools import permutations, product
from statistics import mean

import numpy as np
import torch
from clocks_ch import head
from decoders import predict
from features80 import compute, loaded
from physical import models, panel
from readout import confusion
from scenes import normalize
from sensitivity import iou
from study import HOME, LOG, SEEDS, SENSORS, WORK, D, digest, get, require_audit, setup

REFERENCES = get(LOG / "METRICS.json")
ORDER = ["page", "normalization", "generator"]
CONFIGS = ["fit", "test"]
TREE = D["classes"].index("tree canopy")
LOW = D["classes"].index("low vegetation")


def stats(plane):
    return {"mean": plane.double().mean().item(), "sd": plane.double().std(correction=0).item()}


def measure(sensor, key, x, labels, group, heads):
    rows = []
    for seed, h in heads.items():
        votes = predict(x, h, sensor, CONFIGS[int(key[2])]).argmax(-1)
        cms, _ = confusion(votes, labels, group)
        cm = cms.sum(0)
        per_class, score = iou(cm)
        if key in ("000", "111"):
            area = CONFIGS[int(key[2])] + "-" + sensor
            record = get(LOG / "CONFUSION.json")[area]["shared"][str(seed)]
            np.testing.assert_array_equal(cms, record["scene"])
        rows.append(
            dict(
                sensor=sensor,
                switches=key,
                seed=seed,
                miou=float(score),
                predicted_tree=float(cm[:, TREE].sum() / cm.sum()),
                tree_to_low=float(cm[TREE, LOW] / cm[TREE].sum()),
                **dict(zip(D["classes"], per_class, strict=True)),
            )
        )
    return rows


def paths(rows):
    results = []
    for sensor in SENSORS:
        for metric in ["miou", "tree canopy"]:
            table = {(r["seed"], r["switches"]): r[metric] for r in rows if r["sensor"] == sensor}
            assert len(table) == 5 * 8
            effects = np.empty((5, 6, 3))
            total = []
            for i, seed in enumerate(SEEDS):
                delta = table[seed, "111"] - table[seed, "000"]
                total.append(delta)
                for j, order in enumerate(permutations(range(3))):
                    point = "000"
                    for k in order:
                        to = point[:k] + "1" + point[k + 1 :]
                        effects[i, j, k] = table[seed, to] - table[seed, point]
                        point = to
                    assert abs(effects[i, j].sum() - delta) < 1e-12
            assert abs(effects.mean((0, 1)).sum() - mean(total)) < 1e-12
            for k, axis in enumerate(ORDER):
                a = effects[:, :, k]
                results.append(
                    {
                        "sensor": sensor,
                        "metric": metric,
                        "axis": axis,
                        "total": mean(total),
                        "mean_effect": a.mean(),
                        "min_order": a.mean(0).min(),
                        "max_order": a.mean(0).max(),
                        "min_seed": a.mean(1).min(),
                        "max_seed": a.mean(1).max(),
                    }
                )
    return results


def encoded(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


@torch.inference_mode()
def diagnostic():
    require_audit()
    fit = get(LOG / "FIT.json")
    net, norm, gs = models(fit["trunk"])
    heads = {seed: head(fit, "shared", seed) for seed in SEEDS}
    for h in heads.values():
        assert all(h[1]["routes"][c][s] == ["shared"] for c in CONFIGS for s in SENSORS)
    events = [get(LOG / ("AUDIT_" + c.upper() + ".json")) for c in CONFIGS]
    raw = []
    labels = groups = None
    for ev, c in zip(events, CONFIGS, strict=True):
        planes, y, g, meta = panel("audit", c)
        assert meta == ev["facts"]
        old = loaded(WORK, ev["truth"])
        assert torch.equal(y, old["y"]) and torch.equal(g, old["scene"])
        if raw:
            assert torch.equal(y, labels) and torch.equal(g, groups)
        raw.append(planes)
        labels, groups = y, g
    report = {
        "design": digest(HOME / "reporting/FACTORS.json"),
        "sources": {
            f: digest(LOG / f)
            for f in [
                "FIT.json",
                "CONFUSION.json",
                "METRICS.json",
                "AUDIT_FIT.json",
                "AUDIT_TEST.json",
            ]
        },
        "sensors": {},
    }
    normalized = [normalize(r, norm, c) for r, c in zip(raw, CONFIGS, strict=True)]
    rows = []
    for s in SENSORS:
        assert torch.equal(raw[0][s][:, [0, 2]], raw[1][s][:, [0, 2]])
        generators = [gs["native"](s, c) for c in CONFIGS]
        entry = report["sensors"][s] = {}
        for axis, c in enumerate(CONFIGS):
            mid = SENSORS[s][c][1]
            entry[c] = {
                "band": D_ROLES[mid],
                "raw": stats(raw[axis][s][:, 1]),
                "paid_stats": norm[mid].tolist(),
                "standardized": stats(normalized[axis][s][:, 1]),
                "kernel": [sha256(z.numpy().tobytes()).hexdigest() for z in generators[axis]],
            }
            assert all(
                torch.equal(a, b) for a, b in zip(generators[axis], gs["native"](s, c), strict=True)
            )
        for i, j, k in product([0, 1], repeat=3):
            key = f"{i}{j}{k}"
            x = normalize(raw[i], norm, CONFIGS[j])[s]
            assert torch.equal(x[:, [0, 2]], normalized[0][s][:, [0, 2]])
            if i == j == k:
                assert torch.equal(x, normalized[i][s])
                z = loaded(WORK, events[i]["features"][s]["native"])["x"]
                for a in (0, (len(z) - 1) // 12 * 12):
                    sample = slice(a, a + 12)
                    torch.testing.assert_close(
                        z[sample],
                        compute(net, x[sample], generators[k]),
                        rtol=0,
                        atol=1e-6,
                    )
            else:
                z = compute(net, x, generators[k])
            batch = measure(s, key, z, labels, groups, heads)
            if key in ("000", "111"):
                expected = REFERENCES[CONFIGS[k] + "-" + s]["mean"]["shared"]
                assert abs(mean(r["miou"] for r in batch) - expected) < 1e-12
            rows.extend(batch)
            print(s, key, "checked", flush=True)
    assert len(rows) == 80
    out = {"FACTORS.csv": encoded(rows), "PATHS.csv": encoded(paths(rows))}
    report["outputs"] = {k: sha256(v.encode()).hexdigest() for k, v in out.items()}
    report["feature_evaluations_new"] = 12 * 193
    report["seeds"] = SEEDS
    report["fixed_endpoint_rows"] = 20
    out["reporting/FACTORS_CHECK.json"] = json.dumps(report, indent=2) + "\n"
    for file, body in out.items():
        path = HOME / file
        if "--check" in sys.argv:
            assert path.read_text() == body
        else:
            path.write_text(body)


D_ROLES = ["blue", "green", "red", "nir"]
if __name__ == "__main__":
    setup()
    diagnostic()
