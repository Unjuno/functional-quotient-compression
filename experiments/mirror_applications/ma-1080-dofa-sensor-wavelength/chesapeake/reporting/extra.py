"""Validate reporting-only objects and cross-check the ordering average by subset weights."""

import csv
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def checked(file, digest):
    data = (ROOT / file).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(file)


def read_csv(file):
    with (ROOT / file).open() as src:
        return list(csv.DictReader(src))


def extras(rows):
    info = json.loads((ROOT / "reporting/FACTORS_CHECK.json").read_text())
    checked("reporting/FACTORS.json", info["design"])
    for name, digest in info["sources"].items():
        checked("runs/" + name, digest)
    for name, digest in info["outputs"].items():
        checked(name, digest)
    for name, digest in json.loads((ROOT / "reporting/SENSITIVITY_CHECK.json").read_text())[
        "hashes"
    ].items():
        checked(name, digest)
    categories = json.loads((ROOT / "PROTOCOL.json").read_text())["data"]["classes"]
    classes = {k: {} for k in rows}
    for r in read_csv("CLASSES.csv"):
        k, tag = r["panel"], r["method"]
        values = [float(r[name]) for name in categories]
        classes[k][tag] = values
        if tag != "train_majority":
            assert abs(mean(values) - rows[k][tag]["miou"]) < 1.0e-12
    switches = read_csv("FACTORS.csv")
    assert len(switches) == 80
    fx = {}
    axes = ["page", "normalization", "generator"]
    metrics = ["miou", "tree canopy", "predicted_tree", "tree_to_low"]
    paths = read_csv("PATHS.csv")
    assert len(paths) == 12
    for s in ["L", "S"]:
        cells = {}
        for triple in product("01", repeat=3):
            key = "".join(triple)
            sub = [x for x in switches if x["sensor"] == s and x["switches"] == key]
            assert sorted(int(x["seed"]) for x in sub) == info["seeds"]
            for row in sub:
                assert abs(mean(float(row[t]) for t in categories) - float(row["miou"])) < 1e-12
            cells[key] = {m: mean(float(r[m]) for r in sub) for m in metrics}
        for k, word in [("000", "fit"), ("111", "test")]:
            panel = word + "-" + s
            assert abs(cells[k]["miou"] - rows[panel]["shared"]["miou"]) < 1e-12
            assert abs(cells[k]["tree canopy"] - classes[panel]["shared"][2]) < 1e-12
        effects = {}
        for m in metrics[:2]:
            effects[m] = []
            for i, name in enumerate(axes):
                part = [r for r in paths if (r["sensor"], r["metric"], r["axis"]) == (s, m, name)]
                assert len(part) == 1
                val = 0
                for k, cell in cells.items():
                    if k[i] == "1":
                        continue
                    flip = k[:i] + "1" + k[i + 1 :]
                    weight = 1 / 6 if k.count("1") == 1 else 1 / 3
                    val += weight * (cells[flip][m] - cell[m])
                assert abs(val - float(part[0]["mean_effect"])) < 1e-12
                effects[m].append(val)
            assert abs(sum(effects[m]) - (cells["111"][m] - cells["000"][m])) < 1e-12
        fx[s] = {"cells": cells, "effects": effects}
    return {"classes": classes, "diagnostic": fx}
