"""Rebuild CPU study report and replay all measured deployments."""
import argparse
import hashlib
import json
import unittest

import numpy as np
import torch

from paths import HERE, CONFIG, NAMES, TARGET, BATCHES, encode_path, decode_path
from measure import RAW, models_for, features
from cohorts import init, PANELS, AUDIT, frozen, dataset, sha, save
from cache_report import csv_bytes
from trial import predictions

RATIOS = {"dhe.stored_over_gather": ("dhe.stored", "dhe.gather"),
          "dhe.stored_over_direct": ("dhe.stored", "dhe.direct"),
          "rotate.stored_over_gather": ("rotate.stored", "rotate.gather"),
          "rotate.stored_over_lazy": ("rotate.stored", "rotate.lazy"),
          "rotate.precomputed_over_lazy": ("rotate.precomputed", "rotate.lazy"),
          "rotate.gather_over_lazy": ("rotate.gather", "rotate.lazy")}


def rate(ns, batch):
    return 1e9 * batch * len(ns) / sum(ns)


def reduce(data):
    core, ratios = [], []
    for block in data["records"]:
        p, s = block["panel"], block["seed"]
        assert [t["batch"] for t in block["timings"]] == BATCHES
        for t in block["timings"]:
            batch = t["batch"]
            counts = np.repeat(t["hits"], 2)
            assert len(counts) == 384 and 0 <= counts.min() <= counts.max() <= batch
            assert set(t["ns"]) == set(NAMES)
            for name in NAMES:
                ns = np.asarray(t["ns"][name])
                assert ns.min() > 0 and len(ns) == 384
                p50, p95, p99 = np.quantile(ns, [.50, .95, .99]) / 1e6
                core.append(dict(panel=p, seed=s, batch=batch, method=name, qps=rate(ns, batch),
                                 p50_ms=p50, p95_ms=p95, p99_ms=p99, hit_rate=counts.mean() / batch,
                                 calls=len(ns), **block["files"][name]))
            groups = {"all": np.ones(len(counts), bool)}
            if batch == 1:
                groups.update(hits=counts == 1, misses=counts == 0)
            for segment, mask in groups.items():
                assert mask.any()
                for key, (left, right) in RATIOS.items():
                    n1 = np.array(t["ns"][left])[mask]
                    n2 = np.array(t["ns"][right])[mask]
                    ratios.append(dict(panel=p, seed=s, batch=batch, segment=segment,
                                       comparison=key, calls=len(n1),
                                       speed=rate(n1, batch) / rate(n2, batch),
                                       median_paired_ratio=np.median(n2 / n1)))
    assert len(core) == 6 * len(BATCHES) * len(NAMES)
    assert len(ratios) == 6 * (len(BATCHES) + 2) * len(RATIOS)
    result = {}
    for key in RATIOS:
        measures = {}
        for batch in BATCHES:
            subset = [r["speed"] for r in ratios if r["comparison"] == key and r["batch"] == batch
                      and r["segment"] == "all"]
            assert len(subset) == 6
            measures[batch] = dict(min=min(subset), max=max(subset), median=np.median(subset))
        first = next((b for b in BATCHES if all(measures[i]["min"] >= 1.05 for i in BATCHES if i >= b)), None)
        result[key] = dict(first_persistent_5percent=first, ratios=measures)
    return {"RESULTS_CORE.csv": csv_bytes(core), "runs/speed.csv": csv_bytes(ratios),
            "runs/thresholds.json": (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()}


@torch.inference_mode()
def verify(data):
    init()
    f = frozen()
    assert data["original_sha256"] == sha(AUDIT) and data["config_sha256"] == sha(CONFIG)
    assert data["sources"] == {k: sha(HERE / "source" / k) for k in ("measure.py", "paths.py")}
    assert len(data["records"]) == len(PANELS) * len(f["seeds"])
    rows = {(r["panel"], r["seed"], r["name"]): r for r in json.loads(AUDIT.read_text())["records"]}
    n, error = 0, 0.
    for w in PANELS:
        p = w["name"]
        _, test, keys, _ = dataset(w, audit=True)
        for s in f["seeds"]:
            block, = [b for b in data["records"] if (b["panel"], b["seed"]) == (p, s)]
            models = models_for(p, s, rows)
            scores = {}
            for name in NAMES:
                meta = block["files"][name]
                raw = encode_path(models[name])
                path = TARGET / f"{p}_{s}" / (name + ".bin")
                if path.exists():
                    assert raw == path.read_bytes()
                assert len(raw) == meta["bytes"] and hashlib.sha256(raw).hexdigest() == meta["sha256"]
                m = decode_path(raw)
                assert sum(t.numpy().nbytes for t in m.state_dict().values()) == meta["resident"]
                assert encode_path(m) == raw
                scores[name] = z = predictions(m, test)
                assert hashlib.sha256(z.astype("<f4").tobytes()).hexdigest() == meta["logit_sha256"]
                ref = "dhe.direct" if name.startswith("dhe.") else "rotate.lazy"
                diff = float(np.abs(z - scores[ref]).max())
                assert diff == meta["max_error"] and diff <= 2e-5
                error = max(error, diff)
                n += 1
            for t in block["timings"]:
                _, counts = features(test.x, keys[1024], t["batch"])
                assert counts == t["hits"]
            print(p, s, len(scores), flush=True)
    tests = unittest.TextTestRunner().run(unittest.defaultTestLoader.discover(str(HERE / "tests")))
    assert tests.wasSuccessful() and tests.testsRun == 1 and not tests.skipped
    return dict(experiment_id="MA-1076", amendment="AM-01", decision="DESCRIPTIVE",
                tests=dict(command="python -B -m unittest discover -s decomposition/tests -v", passed=1, failed=0),
                serialization=dict(roundtrip_checked=True, byte_exact=True, files=n),
                metric_replay=dict(checked=True, logit_hashes=n, timings=n * len(BATCHES) * 384,
                                   max_source_logit_error=error),
                evidence_sha256=sha(RAW), fresh_split_integrity_checked=False,
                notes=["Original labels and predictor files reused. No new training or fresh claim."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads(RAW.read_text())
    checks = verify(data)
    for key, body in reduce(data).items():
        if args.write:
            (HERE / key).write_bytes(body)
        else:
            assert (HERE / key).read_bytes() == body
    if args.write:
        save(HERE / "VERIFICATION.json", checks)
    else:
        assert json.loads((HERE / "VERIFICATION.json").read_text()) == checks
    print(json.dumps(checks, indent=2))
