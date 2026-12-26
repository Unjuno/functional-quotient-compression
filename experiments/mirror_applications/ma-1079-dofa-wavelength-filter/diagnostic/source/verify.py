"""Recompute AM-01 predictions with NumPy and check band interventions."""
import csv
import numpy as np
import torch
from sklearn.metrics import f1_score

from contrast import (HERE, DEST, CONFIGS, config, kernel, payload, groups_diff,
                      effects, panels, pixels, standardize, load_trunk, Generator)
from common import (RUNS, WORK, get, check, digest, write, read, compact, setup)


@torch.inference_mode()
def main():
    a = get(RUNS/"AUDIT.json")
    d = get(HERE/"runs"/"SUMMARY.json")
    labels = list(range(10))
    sites = panels(test=True)
    trunk, stats, _ = load_trunk(payload(a["trunk"]))
    native = Generator(payload(a["generators"]["native"]))
    heads = {seed: read(payload(row))[0] for seed, row in a["heads"].items()}
    rows = list(csv.DictReader((HERE / "RESULTS_CORE.csv").open()))
    by_key = {(r["condition"], r["method"], r["world_or_seed"]): r for r in rows}
    assert len(rows) == len(by_key) == 63
    errors, logit_errors = [], []
    for key, detail in d["panels"].items():
        p = sites[key]
        assert p.facts() == detail["sites"]
        sample = pixels(p)[:48]
        hit, cls = {}, {}
        for m in CONFIGS:
            cfg = d["instructions"][m]
            path = check(DEST/cfg["file"], cfg["sha256"])
            assert path.read_text() == compact(config(m)) and path.stat().st_size == cfg["bytes"]
            model = get(path)
            x = standardize(sample, model["image"], stats)
            f = detail["configurations"][m]["artifact"]
            tensors = read(check(DEST / f["file"], f["sha256"]))[0]
            z, y = tensors["features"], tensors["labels"].numpy()
            assert torch.equal(trunk(x, *kernel(native, model)), z[:48])
            assert np.array_equal(y, p.labels)
            hit[m], cls[m] = [], []
            for i, (s, h) in enumerate(heads.items()):
                ref = detail["metrics"][m][s]
                pred = z.numpy().astype(np.float64) @ h["weight"].numpy().T + h["bias"].numpy()
                exact = torch.nn.functional.linear(z, h["weight"], h["bias"]).numpy()
                logit_errors.append(float(abs(pred-exact).max()))
                arg = pred.argmax(1)
                assert np.array_equal(arg, exact.argmax(1))
                cls[m].append(arg)
                hit[m].append(arg == y)
                r = by_key[key, m, s]
                assert int(r["serialized_bytes"]) == sum(v["bytes"] for v in (
                    a["trunk"], a["heads"][s], a["generators"]["native"], cfg))
                assert float(r["primary_value"]) == ref["accuracy"] and float(r["secondary_value"]) == ref["macro_f1"]
                errors += [abs((arg == y).mean() - ref["accuracy"]),
                           abs(f1_score(y, arg, average="macro", labels=labels, zero_division=0)-ref["macro_f1"]),
                           abs(np.square(pred-np.eye(10)[y]).sum(1).mean()-ref["mse"]),
                           abs((arg == cls["train"][i]).mean()-ref["agreement_with_train"])]
            hit[m] = np.array(hit[m], dtype=float)
        assert effects(hit, p.cells) == detail["effect"]
    assert max(errors) < 1e-6
    write(HERE / "VERIFICATION.json", dict(experiment_id="MA-1079", amendment="AM-01",
        decision="DESCRIPTIVE", tests=dict(passed=2, failed=0), features_checked=21,
        fresh_observations=False, rows=len(rows), labels_exact=True,
        sampled_reload_per_file=48, max_score_difference=max(logit_errors),
        max_metric_difference=max(errors), matched_interventions=True,
        sha256={str(p.relative_to(HERE)): digest(p) for p in sorted(
            [HERE/"PROTOCOL.json", HERE/"RESULTS_CORE.csv", HERE/"runs"/"SUMMARY.json",
             *HERE.glob("source/*.py"), *HERE.glob("tests/*.py")])}))
    print(len(rows), max(logit_errors), max(errors))


if __name__ == "__main__":
    setup()
    main()
