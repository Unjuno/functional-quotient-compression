"""Rebuild exports, independently tabulate pixel confusion and check causal and cost records."""

from pathlib import Path
from time import perf_counter
import tempfile
import csv
import subprocess
import sys

import numpy as np
import torch

from settings import (
    HERE,
    RUN,
    DEST,
    P,
    NAMES,
    SENSORS,
    MARK,
    LOCK,
    get,
    write,
    digest,
    require_audit,
    setup,
    versions,
    check,
)
from spectral import build, generators, load_trunk, encode
from features80 import keys, panel, normalize, radiometry, loaded, feature_key
from readout import prepare_heads
from assess import evaluate, csv_text, SEEDS, SIMPLE
from fresh80 import intervene
from clock80 import mac


def stable_rows(dev):
    return [
        dev["models"]["trunk"],
        *dev["models"]["gens"].values(),
        *(s for rows in dev["heads"].values() for s in rows.values()),
    ]


def payloads(dev):
    rows = {}
    for item in stable_rows(dev):
        fp = check(DEST / item["file"], item["sha256"])
        assert fp.stat().st_size == item["bytes"]
        rows[fp.name] = item["sha256"]
    return rows


def check_fit(dev):
    """Use the original verified feature cache, regenerate every exported head."""
    first = panel("train")
    stats = radiometry(first[0])
    assert stats.tolist() == dev["stats"]
    with tempfile.TemporaryDirectory(dir=DEST) as tmpdir:
        tmp = Path(tmpdir)
        rebuilt = build(normalize(first[0], stats, "fit"), stats, tmp)
        for obj in dev["panels"].values():
            for row in [obj["counts"], *(v for s in obj["features"].values() for v in s.values())]:
                source = check(DEST / row["file"], row["sha256"])
                (tmp / source.name).symlink_to(source)
        fitted = prepare_heads(
            {
                "models": rebuilt,
                "panels": dev["panels"],
                "stats": stats.tolist(),
                "audit_opened": False,
            },
            dest=tmp,
            store=False,
        )
        assert dev["alpha"] == fitted["alpha"]
        assert dev["dev_fit_spectrum"] == fitted["dev_fit_spectrum"]
        assert dev["models"]["parity"] == rebuilt["parity"]
        for a, b in zip(stable_rows(dev), stable_rows(fitted)):
            assert (a["file"], a["bytes"], a["sha256"]) == (b["file"], b["bytes"], b["sha256"])
            assert check(tmp / a["file"], a["sha256"]).stat().st_size == a["bytes"]
    return len(payloads(dev))


def check_features(dev, panels):
    trunk, stats, _ = load_trunk(DEST / "trunk.st")
    gens = generators(dev["models"], DEST)
    n = 0
    samples = 0
    max_error = 0.0
    for ps in [*dev["panels"].values(), *panels.values()]:
        facts = ps["facts"]
        ctx = facts["context"]
        raw, y, scene, info = panel(facts["split"], ctx)
        assert facts == info
        labels = loaded(DEST, ps["counts"])
        assert torch.equal(labels["y"], y) and torch.equal(labels["scene"], scene)
        x = normalize(raw, stats, ctx)
        for s in SENSORS:
            if ctx == "test":
                assert all(
                    torch.equal(a, b) for a, b in zip(gens["compiled"](s, ctx), gens["native"](s, ctx))
                )
            for tag in keys(facts["split"]):
                saved = loaded(DEST, ps["features"][s][tag])["x"]
                assert tuple(saved.shape) == (len(scene), 64, 768)
                kernel = gens[tag](s, ctx)
                end = (len(scene) - 1) // 12 * 12
                for offset in (0, end):
                    part = slice(offset, offset + 12)
                    z = encode(trunk, x[s][part], kernel)
                    err = float((z - saved[part]).abs().max())
                    assert err <= 1.0e-6
                    max_error = max(max_error, err)
                    samples += len(z)
                n += 1
    return dict(
        feature_files_checked=n,
        examples_reencoded=samples,
        coverage="all file hashes and first and final original minibatches of each",
        maximum_feature_error=max_error,
    )


def reference_iou(cm):
    ans = []
    for i in range(7):
        union = cm[i].sum() + cm[:, i].sum() - cm[i, i]
        if union:
            ans.append(cm[i, i] / union)
    return float(np.mean(ans))


def reference_scores(panels, rows, dev, details):
    gap = 0.0
    bundles = {}
    counts = 0
    for kind, ps in panels.items():
        ref = loaded(DEST, ps["counts"])
        a = ref["y"].numpy()
        groups = ref["scene"].numpy()
        assert len(set(groups)) == 9
        for sensor in SENSORS:
            panel_key = kind + "-" + sensor
            for method in NAMES:
                if method == "compiled" and kind == "fit":
                    continue
                feat = loaded(DEST, ps["features"][sensor][feature_key(method)])["x"]
                for seed in SEEDS:
                    item = rows[(panel_key, method, seed)]
                    report = details[panel_key][method][seed]
                    head_rec = dev["heads"][method][seed]
                    files = [dev["models"]["trunk"], dev["models"]["gens"][method], head_rec]
                    actual = sum((DEST[k["file"]]).stat().st_size for k in files)
                    assert actual == int(item["bytes"])
                    bundles.setdefault(method, actual)
                    assert bundles[method] == actual
                    head = loaded(DEST, head_rec)
                    name = sensor if method == "independent" else "shared"
                    z = torch.addmm(head[name + ".b"], feat.reshape(-1, 768), head[name + ".w"].T)
                    pred = z.argmax(-1).reshape(len(a), 64).numpy()
                    table = np.zeros((9, 7, 7), dtype=np.int64)
                    majority = np.zeros((7, 7), dtype=np.int64)
                    valid = a.sum(-1) > 0
                    for col in range(7):
                        mask = pred == col
                        for g in range(9):
                            table[g, :, col] = a[mask & (groups[:, None] == g)].sum(0)
                        majority[:, col] = np.bincount(a.argmax(-1)[mask & valid], minlength=7)
                    np.testing.assert_array_equal(table, report["scenes"])
                    np.testing.assert_array_equal(majority, report["majority_confusion"])
                    cm = table.sum(0)
                    gap = max(
                        gap,
                        abs(reference_iou(cm) - float(item["miou"])),
                        abs(reference_iou(majority) - float(item["token_miou"])),
                        abs(np.trace(cm) / cm.sum() - float(item["pixel_acc"])),
                    )
                    if method == "compiled":
                        assert item["score_sha256"] == rows[(panel_key, "native", seed)]["score_sha256"]
                    counts += 1
    assert counts == len(rows) == 126 and gap < 1e-12
    return dict(
        exact_pixel_and_token_confusion_rows=counts,
        max_quality_error=float(gap),
        observed_bytes=bundles,
    )


def check_bootstrap(metrics, details):
    rng = np.random.default_rng(108040)
    draws = rng.integers(0, 9, (2000, 9))
    checks = 0
    worst = 0.0
    for key, methods in details.items():
        by = {}
        for method, records in methods.items():
            values = []
            for s in SEEDS:
                t = np.asarray(records[s]["scenes"])
                cm = t[draws].sum(1)
                diag = cm.diagonal(axis1=1, axis2=2)
                u = cm.sum(1) + cm.sum(2) - diag
                values.append(np.nanmean(np.where(u > 0, diag / np.maximum(u, 1), np.nan), axis=1))
            by[method] = np.mean(values, axis=0)
        for method, d in by.items():
            reference = metrics[key]["metrics"][method]
            for k in ["mirror", "rank8"]:
                diff = by[k] - d
                interval = np.percentile(diff, [2.5, 97.5])
                worst = max(worst, float(np.max(np.abs(interval - reference[k + "_ci"]))))
                checks += 1
        ranges = np.percentile(by["mirror"] - np.max([by[t] for t in SIMPLE], axis=0), [2.5, 97.5])
        np.testing.assert_allclose(ranges, metrics[key]["mirror_best_envelope_ci"], atol=1e-12, rtol=0)
    assert worst < 1.0e-12
    return dict(interval_pairs=checks, max_interval_error=worst, envelope_checks=len(details))


def timing_checks(clock):
    total = 0
    for s in SENSORS:
        for k in NAMES:
            assert clock["macs"][k] == mac(k)
            for block, num in [("gen", 21), ("batch4", 9)]:
                t = clock["clock"][s][block][k]
                raw = t["nanoseconds"]
                assert len(raw) == num and min(raw) > 0
                assert np.median(raw) * 1.0e-6 == t["median_ms"]
                assert np.percentile(raw, 95) * 1.0e-6 == t["p95_ms"]
                if block == "batch4":
                    assert t["images_s"] == 4000.0 / t["median_ms"]
                total += num
    return total


@torch.inference_mode()
def main():
    start = perf_counter()
    require_audit()
    dev = get(RUN / "DEVELOPMENT.json")
    panels = {k: get(RUN / ("AUDIT_" + k.upper() + ".json")) for k in ["fit", "test"]}
    clock, metrics, details, result = [
        get(RUN / (k + ".json")) for k in ["CLOCK", "METRICS", "SCORES", "DECISION"]
    ]
    with (HERE / "RESULTS_CORE.csv").open() as f:
        rows = {(r["panel"], r["method"], r["seed"]): r for r in csv.DictReader(f)}
    checks = dict(
        all_file_hashes=payloads(dev),
        payloads_recreated_exactly=check_fit(dev),
        **check_features(dev, panels),
        **reference_scores(panels, rows, dev, details),
        **check_bootstrap(metrics, details),
        timing_windows=timing_checks(clock),
    )
    fresh, point, pairs, decision = evaluate(dev, panels, clock)
    assert (HERE / "RESULTS_CORE.csv").read_text() == csv_text(fresh)
    assert decision == result and point == details and pairs == metrics
    assert intervene(dev, panels) == get(RUN / "FIXED_MIRROR_HEAD.json")
    test = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
        cwd=HERE,
        capture_output=True,
        text=True,
        check=True,
    )
    count = int(test.stderr.split("Ran ")[1].split()[0])
    assert count >= 16
    report = dict(
        experiment_id=P["experiment_id"],
        verification_passed=True,
        tests=dict(
            command="PYTHONPATH=source python -B -m unittest discover -s tests", passed=count, failed=0
        ),
        serialization=dict(
            roundtrip_checked=True, byte_exact=True, files=checks["payloads_recreated_exactly"]
        ),
        metric_replay=dict(checked=True, max_difference=checks["max_quality_error"]),
        fresh_split_integrity_checked=True,
        decision=result["decision"],
        audit_opened=True,
        unit_tests_passed=count,
        hashes={
            str(p.relative_to(HERE)): digest(p)
            for p in sorted(
                [*RUN.glob("*.json"), LOCK, HERE / "PROTOCOL.json", HERE / "RESULTS_CORE.csv"]
            )
        },
        code_revision=get(LOCK)["revision"],
        freeze_revision=get(MARK)["revision"],
        checks=checks,
        environment=versions(),
        wall_s=perf_counter() - start,
    )
    write(HERE / "VERIFICATION.json", report)
    print(
        result["decision"],
        "verified",
        count,
        checks["payloads_recreated_exactly"],
        checks["examples_reencoded"],
        checks["exact_pixel_and_token_confusion_rows"],
        flush=True,
    )


if __name__ == "__main__":
    setup()
    main()
