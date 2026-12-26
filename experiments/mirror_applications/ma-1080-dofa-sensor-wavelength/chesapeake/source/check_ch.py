"""Rebuild the new deployment files, check parent costs, and replay held area metrics."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

from study import (
    HOME,
    LOG,
    WORK,
    SEEDS,
    SPEC,
    FREEZE,
    OPEN,
    SENSORS,
    NAMES,
    DEST,
    get,
    check,
    read,
    digest,
    require_audit,
    versions,
    setup,
    write,
)
from physical import make_trunk, models, feature_id, panel, distinct
from decoders import heads
from features80 import loaded
from scenes import normalize
from spectral import encode
from eval_ch import paired, tables, as_csv, judge
from verify80 import reference_iou


def file_ok(root, row):
    p = check(root / row["file"], row["sha256"])
    assert p.stat().st_size == row["bytes"]
    return p


def artifacts(development):
    rows = [development["trunk"]]
    rows.extend(r for h in development["heads"].values() for r in h.values())
    return rows


def regenerate(dev):
    reuses = {r["file"]: file_ok(DEST, r).stat().st_size for r in dev["generators"].values()}
    ref = artifacts(dev)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        root = Path(tmp)
        start = dict(trunk=make_trunk(root), training=dev["training"], opened=False)
        reconstructed = heads(start, dest=root)
        for original, rebuilt in zip(ref, artifacts(reconstructed), strict=True):
            assert original == rebuilt
            file_ok(root, rebuilt)
            file_ok(WORK, original)
    assert len({r["file"] for r in ref}) == len(ref) == 81
    return {"new_exact": len(ref), "reused_generators": reuses}


def check_features(dev, events):
    net, stats, gs = models(dev["trunk"])
    checked, n, err = 0, 0, 0.0
    for event in [dev["training"], *events.values()]:
        split, context = [event["facts"][k] for k in ("split", "context")]
        inputs, y, scene, metadata = panel(split, context)
        assert metadata == event["facts"]
        stored = loaded(WORK, event["truth"])
        assert torch.equal(stored["y"], y) and torch.equal(stored["scene"], scene)
        normalized = normalize(inputs, stats, context)
        for sensor in SENSORS:
            assert sorted(distinct(sensor, split)) == sorted(event["features"][sensor])
            for sid, rec in event["features"][sensor].items():
                z = loaded(WORK, rec)["x"]
                params = gs[sid](sensor, context)
                for start in [0, (len(z) - 1) // 12 * 12]:
                    crop = slice(start, start + 12)
                    result = encode(net, normalized[sensor][crop], params)
                    err = max(err, float((result - z[crop]).abs().max()))
                    n += len(result)
                checked += 1
            if context == "test":
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(gs["compiled"](sensor, context), gs["native"](sensor, context))
                )
    assert checked == 41 and err <= 1.0e-6
    return dict(features_hashed=checked, first_and_last_examples=n, max_feature_error=err)


def choice(tag, s):
    if tag in ["shared", "private", "mean", "by_role", "compiled", "half_flip", "half_mix"]:
        return "native"
    if tag == "constant_fixed" or tag == "constant_S":
        return "mirror" if s == "S" else "reverse"
    return {
        "zero_fixed": "rank8",
        "rank8": "rank8",
        "offset": "native_sensor",
        "gate": "gate",
        "free": "free",
        "inverse_fixed": "reverse",
        "rotate": "mirror",
    }[tag]


def predict_new(feat, tag, s, ctx, head):
    first = s
    if tag == "by_role" and ctx == "test":
        first = "L" if s == "S" else "S"
    addresses = (
        ["L", "S"] if tag == "mean" else [first] if tag in ["private", "by_role"] else ["shared"]
    )
    f = feat.flatten(0, 1)
    z = [torch.addmm(head[k + ".b"], f, head[k + ".w"].T) for k in addresses]
    return torch.stack(z).mean(0).argmax(-1).view(len(feat), 64).numpy()


def independent_confusion(weights, scenes, pred):
    out = np.empty((8, 7, 7), np.int64)
    majority = np.zeros((7, 7), np.int64)
    arg = weights.argmax(-1)
    valid = weights.sum(-1) > 0
    for cls in range(7):
        take = pred == cls
        for g in range(8):
            out[g, :, cls] = weights[take & (scenes[:, None] == g)].sum(0)
        majority[:, cls] = np.bincount(arg[take & valid], minlength=7)
    return out, majority


def replay(dev, events, truth):
    with (HOME / "RESULTS_CORE.csv").open() as f:
        rows = {(r["panel"], r["method"], r["seed"]): r for r in csv.DictReader(f)}
    err = 0.0
    count = 0
    for ctx, ps in events.items():
        labels = loaded(WORK, ps["truth"])
        y, scenes = labels["y"].numpy(), labels["scene"].numpy()
        for s in SENSORS:
            group = ctx + "-" + s
            for tag in NAMES:
                if tag == "compiled" and ctx == "fit":
                    continue
                sid = choice(tag, s)
                assert sid == feature_id(tag, s)
                z = loaded(WORK, ps["features"][s][sid])["x"]
                for seed in map(str, SEEDS):
                    row = rows[group, tag, seed]
                    h = dev["heads"][tag][seed]
                    state = read(file_ok(WORK, h))[0]
                    pred = predict_new(z, tag, s, ctx, state)
                    cm, token = independent_confusion(y, scenes, pred)
                    np.testing.assert_array_equal(cm, truth[group][tag][seed]["scene"])
                    np.testing.assert_array_equal(token, truth[group][tag][seed]["token"])
                    total = cm.sum(0)
                    err = max(
                        err,
                        abs(reference_iou(total) - float(row["miou"])),
                        abs(reference_iou(token) - float(row["token_miou"])),
                        abs(total.trace() / total.sum() - float(row["pixel_acc"])),
                    )
                    size = sum(
                        (root / r["file"]).stat().st_size
                        for root, r in ((WORK, dev["trunk"]), (DEST, dev["generators"][tag]), (WORK, h))
                    )
                    assert size == int(row["bytes"])
                    count += 1
    assert count == len(rows) == 310 and err < 1e-12
    return dict(rows=count, max_quality_difference=float(err))


def bootstrap_again(truth, metrics):
    draws = np.random.default_rng(108120).integers(0, 8, (4000, 8))
    high = 0.0
    n = 0
    for group, panel_data in truth.items():
        distributions = {}
        for tag, records in panel_data.items():
            by_seed = []
            for seed in map(str, SEEDS):
                cm = np.asarray(records[seed]["scene"])[draws].sum(1)
                diag = cm.diagonal(axis1=-2, axis2=-1)
                union = cm.sum(1) + cm.sum(2) - diag
                by_seed.append((diag / np.maximum(1, union)).sum(1) / np.maximum(1, (union > 0).sum(1)))
            distributions[tag] = np.mean(by_seed, axis=0)
        distributions["limited"] = 0.5 * (distributions["half_mix"] + distributions["half_flip"])
        for key, c in metrics[group]["contrasts"].items():
            a, b = key.split("-")
            interval = np.percentile(distributions[a] - distributions[b], [2.5, 97.5])
            high = max(high, float(np.max(np.abs(interval - c["ci"]))))
            n += 1
    assert high < 1.0e-12 and n > 0
    return dict(intervals=n, max_interval_error=high)


def time_rows(clock):
    count = 0
    for s in SENSORS:
        for tag in NAMES:
            for mode, n in [("batch", 9), ("gen", 15), ("head", 31)]:
                obj = clock[s][mode][tag]
                obs = obj["nanoseconds"]
                assert len(obs) == n and min(obs) > 0
                assert np.median(obs) * 1.0e-6 == obj["median_ms"]
                assert np.quantile(obs, 0.95) * 1.0e-6 == obj["p95_ms"]
                if mode == "batch":
                    assert obj["ips"] == 4000.0 / obj["median_ms"]
                count += n
    assert count == 1760
    return count


@torch.inference_mode()
def main():
    t = perf_counter()
    require_audit()
    dev, timer, truth, metrics, dec = [
        get(LOG / (k + ".json")) for k in ["FIT", "TIMING", "CONFUSION", "METRICS", "DECISION"]
    ]
    events = {c: get(LOG / ("AUDIT_" + c.upper() + ".json")) for c in ["fit", "test"]}
    rows, confusion = tables(dev, events, timer)
    assert as_csv(rows) == (HOME / "RESULTS_CORE.csv").read_text()
    assert truth == confusion and metrics == paired(truth) and dec == judge(metrics, events, rows)
    sizes = replay(dev, events, truth)
    intervals = bootstrap_again(truth, metrics)
    traces = time_rows(timer)
    print(sizes, intervals, traces, flush=True)
    rebuilt = regenerate(dev)
    features = check_features(dev, events)
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
        cwd=HOME,
        capture_output=True,
        text=True,
        check=True,
    )
    test_count = int(proc.stderr.split("Ran ")[1].split()[0])
    assert test_count >= 9
    report = dict(
        experiment_id=SPEC["experiment_id"],
        amendment=SPEC["amendment"],
        decision=dec["decision"],
        sensor_rotation=dec["sensor_rotation"],
        constant_orientation=dec["constant_orientation"],
        verification_passed=True,
        tests=dict(
            command="PYTHONPATH=source:../source python -B -m unittest discover -s tests",
            passed=test_count,
            failed=0,
        ),
        serialization=dict(roundtrip_checked=True, byte_exact=True, **rebuilt),
        features=features,
        metric_replay=dict(checked=True, **sizes, **intervals),
        timing_windows=traces,
        environment=versions(),
        fresh_split_integrity_checked=True,
        commit=get(OPEN)["revision"],
        hashes={
            str(p.relative_to(HOME)): digest(p)
            for p in sorted(
                [*LOG.glob("*.json"), FREEZE, HOME / "RESULTS_CORE.csv", HOME / "PROTOCOL.json"]
            )
        },
        wall_s=perf_counter() - t,
    )
    write(HOME / "VERIFICATION.json", report)
    print(dec["decision"], rebuilt, features, test_count, flush=True)


if __name__ == "__main__":
    setup()
    main()
