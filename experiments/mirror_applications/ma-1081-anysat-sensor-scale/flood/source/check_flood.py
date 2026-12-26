"""Result verification independent of the recorded benchmark. Never recalibrate from test."""

import argparse
import csv
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from bundle import load
from contract import digest, environment, read, sha, write
from dispatch import verify_paid
from effects import condense, csv_text, judge, score
from events import inputs, plan
from frozen import ALL, DEV, LOCK, LOG, OPEN, ROOT, SEEDS, SENSORS, WORK, cells, init
from representation import features


def independent_state(tensors, k, s, r, x, dx):
    i = int(s == "s2")
    f = 0.5 * (r - 1)
    if k == "fixed" or k == "spatial":
        f = 1.0
    if k == "swap":
        i = 1 - i
    if k == "zero":
        f = 0.0
    w, b = tensors["weight"], tensors["bias"]

    def dot(z, index):
        return F.linear(z, w[index : index + 1], b[index : index + 1]).squeeze(-1)

    if k == "private":
        return dot(x, 2 * i + int(r >= 3))
    if k == "interpolate":
        base = dot(x, 2 * i)
        return base + f * (dot(x, 2 * i + 1) - base)
    if k == "native":
        return dot(x, 0)
    if k == "independent":
        c, d = tensors["c"], tensors["d"]
        a = F.linear(dx, c[2 * i : 2 * i + 1], d[2 * i : 2 * i + 1])
        q = F.linear(dx, c[2 * i + 1 : 2 * i + 2], d[2 * i + 1 : 2 * i + 2])
        return dot(x, 0) + (a + f * (q - a)).squeeze(-1)
    if k in ["linear", "direct", "folded"]:
        add = F.linear(x if k == "linear" else dx, tensors["c"][i : i + 1]).squeeze(-1)
        return dot(x, 0) + f * add
    g = tensors["gain"][0 if k == "common" else i]
    return dot(x + (f * g) * (x if k == "gate" else dx), 0)


def alt_metric(x):
    a, b, c, d = np.moveaxis(x.reshape(*x.shape[:-2], 4), -1, 0)
    u = a + b + c
    v = d + b + c
    n = np.maximum(1, (u > 0).astype(int) + (v > 0).astype(int))
    water = d / np.maximum(v, 1)
    return (
        (a / np.maximum(u, 1) + water) / n,
        water,
        (2 * a / np.maximum(u + a, 1) + 2 * d / np.maximum(v + d, 1)) / n,
    )


@torch.inference_mode()
def crosscheck(cm, geo, rows):
    actual = inputs("test", read(LOG / "TEST.json")["media"]["test"])
    y = actual["y"].numpy()
    assert np.array_equal(geo, actual["events"].numpy())
    records = {(r["sensor"], int(r["ratio"]), int(r["seed"]), r["method"]): r for r in rows}
    assert len(records) == len(rows) == 360
    fit = read(LOG / "FIT.json")
    weights = {
        (seed, k): load(fit["final"][str(seed)]["policies"][k])[0] for seed in SEEDS for k in ALL
    }
    for h in SEEDS:
        assert torch.equal(
            weights[h, "view"]["weight"] * weights[h, "view"]["gain"], weights[h, "folded"]["c"]
        )
    errors = []
    for j, (s, r) in enumerate(cells("test")):
        x = features("test", s, r)
        ds = []
        for z in x.split(4):
            # Clamp sample indices explicitly and pool, independent of the head implementation.
            ids = torch.arange(-1, 25).clamp(0, 23)
            p = z.index_select(1, ids).index_select(2, ids)
            ds.append(z - F.avg_pool2d(p.movedim(-1, 1), 3, 1).movedim(1, -1))
        for a, seed in enumerate(SEEDS):
            for i, k in enumerate(ALL):
                row = records[s, r, seed, k]
                z = torch.cat(
                    [
                        independent_state(weights[seed, k], k, s, r, t, dx)
                        for t, dx in zip(x.split(4), ds, strict=True)
                    ]
                )
                assert torch.isfinite(z).all()
                pred = (z >= 0).byte().numpy()
                assert sha(pred.tobytes()) == row["prediction_sha256"]
                m = np.zeros((60, 2, 2), dtype=np.int64)
                for u in [0, 1]:
                    for v in [0, 1]:
                        m[:, u, v] = ((y == u) & (pred == v)).sum((1, 2))
                assert np.array_equal(m, cm[i, a, j])
                assert int(row["valid"]) == m.sum()
                for t, v in zip(
                    ["miou", "water_iou", "macro_f1"], alt_metric(m.sum(0)), strict=True
                ):
                    errors.append(abs(v - float(row[t])))
        del x, ds
        print("checked", s, r, flush=True)
    assert max(errors) <= 1e-13
    return {
        "checked": True,
        "prediction_hashes": 360,
        "site_confusions": 21600,
        "max_difference": float(max(errors)),
    }


def intervals(cm, geo, reference):
    rng = np.random.Generator(np.random.PCG64(1081130))
    indices = np.hstack(
        [np.flatnonzero(geo == a)[rng.integers(15, size=(2000, 15))] for a in range(4)]
    )
    max_err = 0.0
    pairs = 0
    for s in SENSORS:
        for g in ["known", "held"]:
            group = s + "_" + g
            ix = [
                j
                for j, (q, r) in enumerate(cells("test"))
                if q == s and (r % 2 == 1) == (g == "known")
            ]
            scores = []
            dropped = []
            for i, k in enumerate(ALL):
                mat = cm[i][:, ix]
                vals = []
                for block in np.array_split(indices, 20):
                    q = np.take(mat, block, axis=2).sum(3)
                    vals.extend(alt_metric(q)[0].mean((0, 1)))
                scores.append(np.array(vals))
                dropped.append(
                    np.array([alt_metric(mat[:, :, geo != a].sum(2))[0].mean() for a in range(4)])
                )
            for i, k in enumerate(ALL):
                if k == "view":
                    continue
                ref = reference[group]["vs"][k]
                diff = scores[ALL.index("view")] - scores[i]
                err = max(abs(np.percentile(diff, [2.5, 97.5]) - ref["ci"]))
                err2 = max(abs(dropped[ALL.index("view")] - dropped[i] - ref["omit"]))
                max_err = max(max_err, float(err), float(err2))
                pairs += 1
    assert max_err < 1e-12 and pairs == 56
    return {"intervals": pairs, "omission_contrasts": 4 * pairs, "max_error": max_err}


def clocks(doc):
    n = 0
    assert doc["seed"] == SEEDS[0] and doc["batch"] == 4
    rng = np.random.default_rng(1081140)
    for s in SENSORS:
        obj = doc["sensors"][s]
        assert obj["open"] == read(OPEN) and obj["order"] == rng.permutation(ALL).tolist()
        for path, samples in [("head", 51), ("full", 7)]:
            assert set(obj[path]) == set(ALL + ["encoder"] if path == "full" else ALL)
            for v in obj[path].values():
                a = sorted(v["ns"])
                assert len(a) == samples and a[0] > 0
                assert abs(a[samples // 2] / 1e6 - v["ms"]) < 1e-8
                assert abs(4.0e9 / a[samples // 2] - v["images_s"]) < 1e-8
                assert abs(np.percentile(a, 95) / 1e6 - v["p95"]) < 1e-8
                n += samples
    assert n == 1754
    return n


def checked():
    verify_paid()
    docs = {}
    for stage in ("development", "fit", "test"):
        q = read(WORK / ("checked-" + stage + ".json"))
        assert q["stage"] == stage and q["environment"] == environment()
        assert q["lock"] == digest(LOCK) and q["fit"] == digest(LOG / "FIT.json")
        docs[stage] = q["replay"]
    for stage, n, parity, total in [("development", 264, 16, 352), ("test", 180, 16, 480)]:
        v = docs[stage]
        assert v["objects"] == n and v["release_parity"] == parity
        assert v["feature_images"] == total and v["feature_examples_replayed"] == 64
        assert v["encoder_roundtrip"]
    assert docs["fit"]["policies"] == 45 and docs["fit"]["matched_orders_losses_and_hashes"]
    fit = read(LOG / "FIT.json")
    curve = fit["development"]["native"]["dev"]
    assert fit["dev_seed"] == DEV and fit["epochs"] == int(
        max(curve, key=lambda k: curve[k]["mean"])
    )
    assert set(fit["final"]) == set(map(str, SEEDS))
    for seed in SEEDS:
        t = fit["final"][str(seed)]["training"]
        assert len(t) == 10 and len({v["order"] for v in t.values()}) == 1
        for row in t.values():
            assert row["epochs"] == fit["epochs"] and row["seed"] == seed and not row["dev"]
            assert row["updates"] == fit["epochs"] * 8 and row["images"] == fit["epochs"] * 256
    sites = plan()["sites"]
    events = {k: {r["event"] for r in v} for k, v in sites.items()}
    assert sum(len(t) for t in events.values()) == len(set.union(*events.values())) == 10
    return docs


def main(record):
    start = perf_counter()
    docs = checked()
    cmd = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"]
    p = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT)
    text = p.stdout + p.stderr
    tests = int(re.search(r"Ran (\d+) tests", text).group(1))
    assert tests >= 17 and text.strip().endswith("OK")
    print(tests, "tests", flush=True)
    src = ROOT / "RESULTS_CORE.csv"
    with src.open() as f:
        rows = list(csv.DictReader(f))
    with np.load(LOG / "SITES.npz", allow_pickle=False) as data:
        cm = data["counts"].astype(np.int64)
        geo = data["event"]
        assert data["methods"].tolist() == ALL and data["seeds"].tolist() == SEEDS
        assert list(zip(data["sensor"].tolist(), data["ratio"].tolist(), strict=True)) == cells(
            "test"
        )
        assert cm.shape == (15, 3, 8, 60, 2, 2)
    metrics = read(LOG / "METRICS.json")
    trace = read(LOG / "CLOCK.json")
    result = crosscheck(cm, geo, rows)
    stats = intervals(cm, geo, metrics)
    assert condense(cm, geo) == metrics
    window_count = clocks(trace)
    rows, alg, mat, regions = score(trace)
    assert np.array_equal(cm, mat) and np.array_equal(geo, regions)
    assert src.read_text() == csv_text(rows)
    assert (ROOT / "IDENTITIES.csv").read_text() == csv_text(alg)
    decision = judge(metrics, rows, read(LOG / "TEST.json"))
    assert decision == read(LOG / "DECISION.json")
    files = [
        LOCK,
        ROOT / "PROTOCOL.json",
        src,
        ROOT / "IDENTITIES.csv",
        *sorted(LOG.glob("*.json")),
        LOG / "SITES.npz",
    ]
    v = {
        "experiment_id": "MA-1081",
        "amendment": "AM-01",
        "verification_passed": True,
        "decision": decision["decision"],
        "audit_opened": True,
        "tests": {
            "passed": tests,
            "failed": 0,
            "command": "PYTHONPATH=source:../source python -B -m unittest discover -s tests",
        },
        "serialization": {"roundtrip_checked": True, "byte_exact": True, "files": 46},
        "fresh_split_integrity_checked": True,
        "metric_replay": result,
        "code_revision": read(LOCK)["code"],
        "freeze_revision": read(OPEN)["revision"],
        "hashes": {str(p.relative_to(ROOT)): digest(p) for p in files},
        "checks": {
            "rebuild": docs,
            "timed_windows": window_count,
            "uncertainty": stats,
            "full_csv_exact": True,
            "algebra_csv_exact": True,
        },
        "wall_s": perf_counter() - start,
    }
    if record:
        write(ROOT / "VERIFICATION.json", v)
    else:
        prev = read(ROOT / "VERIFICATION.json")
        for k, w in v.items():
            if k not in ("wall_s", "checks"):
                assert prev[k] == w
        for k, w in v["checks"].items():
            if k != "rebuild":
                assert w == prev["checks"][k]
    print("verified", v["decision"], result, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    init()
    main(parser.parse_args().record)
