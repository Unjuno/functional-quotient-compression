"""Render both registered populations without ever averaging across their tasks."""

import csv
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def read(f):
    return json.loads(f.read_text())


def table(f):
    with f.open() as src:
        return list(csv.DictReader(src))


def bycell(rows, cells, tags, regions):
    book = {}
    for s, r in cells:
        key = f"{s}-{r}"
        book[key] = {}
        for tag in tags:
            sample = [
                v for v in rows if v["sensor"] == s and v["ratio"] == r and v["method"] == tag
            ]
            assert len(sample) == 3
            nums = ["miou", "macro_f1", "total_mac", "local_ops", *regions]
            if "water_iou" in rows[0]:
                nums.append("water_iou")
            else:
                nums.extend("iou_" + str(i) for i in range(5))
            book[key][tag] = {n: mean(float(v[n]) for v in sample) for n in nums}
            book[key][tag]["by_seed"] = [float(v["miou"]) for v in sample]
    return book


def study(root, flood):
    log = root / "runs"
    code = read(root / "PROTOCOL.json")
    verdict = read(log / "DECISION.json")
    measured = read(log / ("CLOCK.json" if flood else "TIMING.json"))
    metrics = read(log / "METRICS.json")
    training = read(log / "FIT.json")
    rows = table(root / "RESULTS_CORE.csv")
    assert len(rows) == (360 if flood else 468)
    p = "panel" if flood else "group"
    area = code["data"]["test"] if flood else read(log / "DATA_TEST.json")["facts"]["areas"]
    regions = [r + "_miou" for r in area] if flood else area
    methods = list(dict.fromkeys(r["method"] for r in rows))
    cells = sorted({(r["sensor"], r["ratio"]) for r in rows})
    outputs = bycell(rows, cells, methods, regions)
    groups = {}
    for name, x in metrics.items():
        subset = list(dict.fromkeys(r["sensor"] + "-" + r["ratio"] for r in rows if r[p] == name))
        records = (
            x["scores"]
            if flood
            else {
                k: {"miou": v, "macro_f1": x["macro_f1"][k], "by_seed": x["by_seed"][k]}
                for k, v in x["scores"].items()
            }
        )
        for k, row in records.items():
            for field in ["miou", "macro_f1"] + (["water_iou"] if flood else []):
                assert abs(row[field] - mean(outputs[c][k][field] for c in subset)) < 1e-12
            row["regions"] = {
                n: mean(outputs[c][k][r] for c in subset)
                for n, r in zip(area, regions, strict=True)
            }
            if not flood:
                row["classes"] = [
                    mean(outputs[c][k]["iou_" + str(t)] for c in subset) for t in range(5)
                ]
        groups[name] = {
            "cells": subset,
            "simple": x["simple"],
            "rich": x["strong"],
            "scores": records,
            "vs": x["vs" if flood else "view_minus"],
            "eligible": all(verdict["support"].values()) if flood else verdict["eligible"][name],
        }
    sizes = {}
    for k in methods:
        selected = [r for r in rows if r["method"] == k]
        sizes[k] = {}
        for q in ["head_bytes", "total_bytes", "encoder_bytes"]:
            v = {int(t[q]) for t in selected}
            assert len(v) == 1
            sizes[k][q] = v.pop()
        sizes[k]["seconds"] = median(
            float(t["training_s" if flood else "train_seconds"]) for t in selected
        )
        sizes[k]["examples"] = int(selected[0]["train_examples" if flood else "train_images"])
        sizes[k]["updates"] = int(selected[0]["optimizer_updates" if flood else "train_steps"])
        sizes[k]["valid"] = int(selected[0]["valid_tokens" if flood else "train_valid_tokens"])
    clock = {}
    for s, item in measured["sensors"].items():
        heads = item["head"] if flood else item["head"]["4"]
        clock[s] = {
            k: {
                "ms": x["ms"],
                "p95": x["p95"],
                "rate": x["images_s"],
                "head": heads[k]["ms"] if k in heads else None,
                "head_p95": heads[k]["p95"] if k in heads else None,
            }
            for k, x in item["full"].items()
        }
    result = {
        "dataset": "Sen1Floods11" if flood else "PASTIS-HD",
        "verdict": verdict,
        "methods": methods,
        "groups": groups,
        "cells": outputs,
        "area": area,
        "sizes": sizes,
        "clock": clock,
        "n": len(rows),
        "epochs": training["epochs"],
        "seeds": code["fresh"]["worlds_or_seeds"],
        "development": {
            k: v["dev"][str(training["epochs"])]["mean"] for k, v in training["development"].items()
        },
    }
    if not flood:
        result["detail"] = read(log / "DETAIL.json")
        result["support"] = read(log / "DATA_TEST.json")["facts"]["classes_in_area"]
    else:
        result["support"] = list(read(log / "TEST.json")["media"]["test"]["event_counts"].values())
        equations = table(root / "IDENTITIES.csv")
        result["algebra"] = {
            k: max(float(v[k]) for v in equations)
            for k in [
                "max_abs_logit",
                "max_inverse_logit_error",
                "zero_columns",
                "nonrepresentable_columns",
                "max_coefficient",
            ]
        }
        result["algebra"].update(
            {
                k: sum(int(v[k]) for v in equations)
                for k in ["changed_all", "changed_valid", "positions"]
            }
        )
    return result


def frame(rows):
    text = [
        "| " + " | ".join(map(str, rows[0])) + " |",
        "|" + "|".join("---" for _ in rows[0]) + "|",
    ]
    text += ["| " + " | ".join(map(str, r)) + " |" for r in rows[1:]]
    return "\n".join(text) + "\n"


def budget_frontier(a, key, axis):
    rows = []
    v = a["groups"][key]
    sensors = sorted({c.split("-")[0] for c in v["cells"]})
    for k in a["development"]:
        latency = mean(a["clock"][s][k]["ms"] for s in sensors)
        quality = v["scores"][k]["miou"]
        size = a["sizes"][k]["total_bytes"]
        rows.append((k, quality, size, latency))
    choices = []
    for row in rows:
        dom = []
        for cand in rows:
            delta = [(cand[1] - row[1]), (row[2] - cand[2])]
            if axis == 3:
                delta.append(row[3] - cand[3])
            if min(delta) >= 0 and max(delta) > 0:
                dom.append(cand[0])
        if not dom:
            choices.append(row[0])
    return choices


def make_tables(a, root):
    flood = "algebra" in a
    sections = [
        f"# MA-1081 · {a['dataset']} · {a['verdict']['decision']}",
        "[Primary numeric rows](RESULTS_CORE.csv) · [Paired estimates](runs/METRICS.json) · [Checks](VERIFICATION.json)",
        "## Development and serialization",
        "Three independent training seeds share locations and the selected budget. Optimization seconds are medians over training runs and include time sharing. Deployment is one encoder and one policy. Intervention rows reuse fitted weights. A blank development entry is an inference policy.",
        frame(
            [
                [
                    "Method",
                    "Dev mIoU",
                    "Head B",
                    "Total B",
                    "Median fit s",
                    "Examples",
                    "Updates",
                    "Valid pixel exposures",
                ]
            ]
            + [
                [
                    k,
                    format(a["development"][k], ".6f") if k in a["development"] else "",
                    q["head_bytes"],
                    q["total_bytes"],
                    format(q["seconds"], ".2f"),
                    q["examples"],
                    q["updates"],
                    q["valid"],
                ]
                for k, q in a["sizes"].items()
            ]
        ),
    ]
    frontier = []
    for name, g in a["groups"].items():
        sections.extend(
            [
                "## " + name,
                "Includes "
                + ", ".join(g["cells"])
                + ". "
                + ("Eligible." if g["eligible"] else "**Below support. Descriptive only.**")
                + " Strongest designated simple control is "
                + g["simple"]
                + ". Strongest high-state reference is "
                + g["rich"]
                + ".",
                "The difference and interval are for view less the row method. Resampling is conditional on the measured geographic groups.",
                frame(
                    [
                        ["Method", "mIoU", "Macro F1"]
                        + (["Water IoU"] if flood else [])
                        + ["Difference", "Paired 95% interval", "Seed means"]
                    ]
                    + [
                        [k, f"{q['miou']:.6f}", f"{q['macro_f1']:.6f}"]
                        + ([f"{q['water_iou']:.6f}"] if flood else [])
                        + [
                            f"{g['vs'][k]['delta']:+.6f}" if k != "view" else "",
                            " to ".join(f"{t:+.6f}" for t in g["vs"][k]["ci"])
                            if k != "view"
                            else "",
                            ", ".join(f"{t:.5f}" for t in q["by_seed"]),
                        ]
                        for k, q in g["scores"].items()
                    ]
                ),
                "### Region or event means",
                frame(
                    [["Method", *a["area"]]]
                    + [
                        [k, *[f"{q['regions'][t]:.6f}" for t in a["area"]]]
                        for k, q in g["scores"].items()
                    ]
                ),
            ]
        )
        frontier.append(
            [
                name,
                "yes" if g["eligible"] else "no",
                ", ".join(budget_frontier(a, name, 2)),
                ", ".join(budget_frontier(a, name, 3)),
            ]
        )
    sections.extend(
        [
            "## Measured tradeoffs",
            "Descriptive nondominated points among the fitted base methods only. Higher mIoU and lower actual bytes are favored. The right column also minimizes the mean of the relevant instruments’ r4 full batch medians. This is a common latency reference for every panel. Timing noise or negligible accuracy and header differences can change membership. This screen neither matches target byte budgets by retraining nor tests near-convergence.",
            frame(
                [
                    [
                        "Panel",
                        "Eligible",
                        "Quality and total bytes",
                        "Quality, total bytes and r4 time",
                    ],
                    *frontier,
                ]
            ),
            "## CPU measurements",
            "A batch contains four images. Each sensor uses the first four evaluation sites at ratio 4. Head paths consume resident features and recompute any local mean. Full times include the unmodified shared encoder and preprocessing after loading crops and selected dates. MAC and local operation counts are per image. Sampling, pointwise pooling, and matrix MACs are listed separately in the source CSV. Nonlinearities, normalization, relative-position corrections and memory traffic are excluded from the MACs.",
        ]
    )
    for s, clock in a["clock"].items():
        sections.extend(
            [
                "### " + s,
                frame(
                    [
                        [
                            "Policy",
                            "Median ms",
                            "p95 ms",
                            "Images/s",
                            "Head ms",
                            "Head p95 ms",
                            "MAC/image",
                            "Local ops/image",
                        ]
                    ]
                    + [
                        [
                            k,
                            f"{clock[k]['ms']:.3f}",
                            f"{clock[k]['p95']:.3f}",
                            f"{clock[k]['rate']:.4f}",
                            f"{clock[k]['head']:.5f}" if k != "encoder" else "",
                            f"{clock[k]['head_p95']:.5f}" if k != "encoder" else "",
                            int(a["cells"][s + "-4"][k]["total_mac"]) if k != "encoder" else "",
                            int(a["cells"][s + "-4"][k]["local_ops"]) if k != "encoder" else "",
                        ]
                        for k in ["encoder", *a["methods"]]
                    ]
                ),
            ]
        )
    if flood:
        sections.extend(
            [
                "## Held contrasts with the direct filter",
                "Location groups removed in order are " + ", ".join(a["area"]) + ".",
                frame(
                    [["Panel", "All events", *a["area"]]]
                    + [
                        [
                            name,
                            f"{g['vs']['direct']['delta']:+.6f}",
                            *[f"{t:+.6f}" for t in g["vs"]["direct"]["omit"]],
                        ]
                        for name, g in a["groups"].items()
                    ]
                ),
            ]
        )
    else:
        sections.extend(
            [
                "## No-refit decomposition",
                "[Design](DIAGNOSTICS.md) · [Detailed counts](DECOMPOSITION.csv) · [Numerical parity](ALGEBRA.csv)",
                "Both channels are retained in the pointwise path in every column. Values indicate which half receives the spatial correction. Rates compare the corrected prediction with neither half active for the same trained model, pooled over valid pixels in paired cells and seeds.",
                frame(
                    [
                        [
                            "Panel",
                            "Method",
                            "Neither",
                            "40 m",
                            "10 m",
                            "Both",
                            "Flipped (%)",
                            "Net correct (%)",
                            "Net edge (%)",
                            "Net interior (%)",
                        ]
                    ]
                    + [
                        [
                            name,
                            k,
                            *[
                                f"{t[q]['miou']:.6f}"
                                for q in ["neither", "patch", "subpatch", "both"]
                            ],
                            *[
                                f"{100 * t['both'][q]:+.5f}"
                                for q in [
                                    "changed_rate",
                                    "net_correct_rate",
                                    "boundary_net_correct_rate",
                                    "inside_net_correct_rate",
                                ]
                            ],
                        ]
                        for name, pair in a["detail"]["panels"].items()
                        for k, t in pair.items()
                    ]
                ),
            ]
        )
    (root / "TABLES.md").write_text("\n\n".join(x.rstrip() for x in sections) + "\n")


def gather():
    return {"crop": study(BASE, False), "water": study(BASE / "flood", True)}


def main():
    report = gather()
    for name, doc in report.items():
        make_tables(doc, BASE if name == "crop" else BASE / "flood")
    text = (
        (HERE / "template.html")
        .read_text()
        .replace("__OBSERVATIONS__", json.dumps(report, separators=(",", ":"), allow_nan=False))
    )
    (BASE / "EXPLORER.html").write_text(text)


if __name__ == "__main__":
    main()
