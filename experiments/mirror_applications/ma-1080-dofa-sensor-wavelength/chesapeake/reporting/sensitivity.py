"""Descriptive sensitivity only. The omitted group is varied over the entire list."""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


def iou(m):
    tp = m.diagonal(axis1=-2, axis2=-1)
    union = m.sum(-1) + m.sum(-2) - tp
    values = np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0)
    return values, values.sum(-1) / np.maximum(1, (union > 0).sum(-1))


def entry(key, m, counts):
    assert m.shape == (5, 8, 7, 7)
    assert np.all(m.sum((-1, -2)) == counts)
    full = m.sum(1)
    by_class, main = iou(full)
    leave = iou(full[:, None] - m)[1].mean(0)
    individual = iou(m)[1].mean(0)
    return np.r_[main.mean(), individual.mean(), leave, individual], by_class.mean(0)


def collect():
    data = read("runs/CONFUSION.json")
    facts = read("runs/AUDIT_TEST.json")["facts"]
    metrics = read("runs/METRICS.json")
    protocol = read("reporting/SENSITIVITY.json")
    labels = read("PROTOCOL.json")["data"]["classes"]
    out = []
    classes = []
    summary = {}
    for panel, entries in data.items():
        stats = {}
        support = None
        for method, record in entries.items():
            m = np.array([v["scene"] for v in record.values()], dtype=np.int64)
            stats[method], mi = entry(method, m, facts["valid_per_scene"])
            assert abs(stats[method][0] - metrics[panel]["mean"][method]) < 1.0e-12
            assert (m.sum(-1) == m[:1].sum(-1)).all()
            if support is None:
                support = m.sum(-1)
            np.testing.assert_array_equal(support, m.sum(-1))
            classes.append(dict(panel=panel, method=method, **dict(zip(labels, mi, strict=True))))
        stats["limited"] = 0.5 * (stats["half_mix"] + stats["half_flip"])
        # The training majority is tree canopy. Use only the label counts to score this constant.
        train_counts = read("runs/FIT.json")["training"]["facts"]["class_support"]
        dominant = int(np.argmax(train_counts))
        majority = np.zeros_like(m)
        majority[:, :, :, dominant] = support
        stats["train_majority"], mi = entry("majority", majority, facts["valid_per_scene"])
        classes.append(
            dict(panel=panel, method="train_majority", **dict(zip(labels, mi, strict=True)))
        )
        pairs = protocol["contrasts"]
        for first, base in pairs:
            other = metrics[panel]["best"] if base == "best" else base
            name = first + "-" + other
            stats[name] = stats[first] - stats[other]
            if name in metrics[panel]["contrasts"]:
                assert abs(stats[name][0] - metrics[panel]["contrasts"][name]["delta"]) < 1.0e-12
        for k, values in stats.items():
            loo = values[2:10]
            individual = values[10:]
            out.append(
                dict(
                    panel=panel,
                    method_or_contrast=k,
                    full=values[0],
                    equal_scene=values[1],
                    leave_one_min=loo.min(),
                    leave_one_max=loo.max(),
                    **{"omit_" + s: v for s, v in zip(facts["scenes"], loo, strict=True)},
                    **{"only_" + s: v for s, v in zip(facts["scenes"], individual, strict=True)},
                )
            )
        summary[panel] = {
            "best_from_full": metrics[panel]["best"],
            "train_majority_label": labels[dominant],
        }
    return out, classes, summary


def render(values):
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=list(values[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(values)
    return text.getvalue()


def main():
    out, classes, meta = collect()
    info = {
        "experiment_id": "MA-1080",
        "amendment": "AM-01",
        "type": "descriptive",
        "inputs": meta,
        "hashes": {},
    }
    tables = {"SENSITIVITY.csv": render(out), "CLASSES.csv": render(classes)}
    for name, body in tables.items():
        info["hashes"][name] = hashlib.sha256(body.encode()).hexdigest()
    tables["reporting/SENSITIVITY_CHECK.json"] = json.dumps(info, indent=2) + "\n"
    for name, body in tables.items():
        if "--check" in sys.argv:
            assert (ROOT / name).read_text() == body
        else:
            (ROOT / name).write_text(body)
        print(name, len(body))


if __name__ == "__main__":
    main()
