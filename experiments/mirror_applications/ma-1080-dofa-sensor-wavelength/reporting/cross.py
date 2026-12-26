"""After-outcome diagnostic only. Never train, select or update the primary scores."""

import csv
import io
from pathlib import Path

import numpy as np
import torch

from settings import P, DEST, RUN, HERE, SENSORS, setup, require_audit, get, write, digest
from features80 import loaded
from assess import bootstrap, interval, SEEDS
from readout import logits, confusion, miou


def tabulate(values, y, scene):
    cm, _ = confusion(values.argmax(-1), y, scene)
    return cm


def whole(metrics, key, method):
    return metrics[key]["metrics"][method]["miou"]


@torch.inference_mode()
def run():
    require_audit()
    ref = get(RUN / "DEVELOPMENT.json")
    baseline = get(RUN / "METRICS.json")
    rows = []
    errors = []
    for ctx in ["fit", "test"]:
        ev = get(RUN / ("AUDIT_" + ctx.upper() + ".json"))
        data = loaded(DEST, ev["counts"])
        labels, scene = data["y"], data["scene"]
        for k in SENSORS:
            other = "S" if k == "L" else "L"
            role = "L" if SENSORS[k][ctx][1] == 1 else "S"
            key = ctx + "-" + k
            features = {
                m: loaded(DEST, ev["features"][k][m])["x"]
                for m in ["native", "rank8", "mirror", "reverse"]
            }
            matrices = {}
            for seed in SEEDS:
                shared, private, h = [
                    loaded(DEST, ref["heads"][tag][seed]) for tag in ["native", "independent", "mirror"]
                ]
                a = {s: logits(features["native"], private, s) for s in SENSORS}
                r = {s: logits(features[tag], h, k) for s, tag in [(k, "mirror"), (other, "reverse")]}
                scores = {
                    "shared": logits(features["native"], shared, k),
                    "private": a[k],
                    "exchanged": a[other],
                    "by_role": a[role],
                    "mean": (a[k] + a[other]) * 0.5,
                    "u_sensor": r[k],
                    "u_inverse": r[other],
                    "u_role": r[role],
                    "u_const_L": r["L"],
                    "u_const_S": r["S"],
                    "u_zero": logits(features["rank8"], h, k),
                }
                for label, value in scores.items():
                    matrices.setdefault(label, []).append(tabulate(value, labels, scene))
            draws = np.random.default_rng(108040).integers(0, 9, (2000, 9))
            dist = {method: bootstrap(values, draws) for method, values in matrices.items()}
            mean = {
                method: float(miou(np.sum(values, axis=1)).mean())
                for method, values in matrices.items()
            }
            for tag, name in [
                ("shared", "native"),
                ("private", "independent"),
                ("u_sensor", "mirror"),
                ("u_inverse", "reverse"),
            ]:
                errors.append(abs(mean[tag] - whole(baseline, key, name)))
            for method, vals in mean.items():
                base = "u_sensor" if method.startswith("u_") else "private"
                diff = dist[method] - dist[base]
                lo, hi = interval(diff)
                rows.append(
                    {
                        "panel": key,
                        "condition": method,
                        "miou": vals,
                        "baseline": base,
                        "delta": vals - mean[base],
                        "q025": lo,
                        "q975": hi,
                        "delta_native": vals - mean["shared"],
                    }
                )
            print(key, {tag: round(v, 5) for tag, v in mean.items()})
    assert max(errors) < 1e-12 and len(rows) == 44
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path = HERE / "CROSS.csv"
    path.write_text(f.getvalue())
    write(
        HERE / "reporting" / "CROSS_CHECK.json",
        dict(
            experiment_id=P["experiment_id"],
            status="DESCRIPTIVE",
            spec_hash=digest(HERE / "reporting" / "CROSS.json"),
            table_sha256=digest(path),
            script_sha256=digest(Path(__file__)),
            unchanged_comparisons=len(errors),
            max_primary_disagreement=max(errors),
        ),
    )


if __name__ == "__main__":
    setup()
    run()
