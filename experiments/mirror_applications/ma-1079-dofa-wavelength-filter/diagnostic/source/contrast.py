"""Fixed within-site comparisons of wave lists and individual band substitutions."""
import csv
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import torch

from common import (ROOT, RUNS, WORK, P, allow_audit, check, compact, digest, dump, get, read,
                    setup, wavelengths, write)
from model import Generator, features, load_trunk
from probe import metrics, scores
from spatial import panels, pixels, standardize
from timing import macs, trunk_macs

HERE = ROOT / "diagnostic"
DEST = WORK / "contrast"
CONFIGS = ["train", "val", "A", "B", "A_image", "A_filter", "A_both"]


def config(name):
    source = name.split("_")[0]
    target = "val" if name in ("A_image", "A_both") else source
    substitute = name in ("A_filter", "A_both")
    return dict(name=name, image=P["data"][target], nm=wavelengths(source),
                replacement_nm=wavelengths("val") if substitute else [],
                replacement_index=3 if substitute else None)


def kernel(gen, spec):
    w, b = gen(spec["nm"])
    idx = spec["replacement_index"]
    if idx is not None:
        w = w.clone()
        w[idx] = gen(spec["replacement_nm"])[0][idx]
    return w, b


def groups_diff(correct, cells, a, b, seed=107944):
    ids, groups = np.unique(cells, return_inverse=True)
    d = (correct[a]-correct[b]).mean(0)
    values = np.bincount(groups, weights=d)
    counts = np.bincount(groups)
    samples = np.random.default_rng(seed).multinomial(len(ids), np.full(len(ids), 1/len(ids)), 2000)
    draws = (samples @ values)/(samples @ counts)
    return {"point": float(d.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist()}


def effects(correct, cells):
    delta = lambda a, b: groups_diff(correct, cells, a, b)
    d = {k + "_vs_train": delta(k, "train") for k in ["val", "A", "B"]}
    d.update(image=delta("A_image", "A"), filt=delta("A_filter", "A"),
             both=delta("A_both", "A"), other_context=delta("val", "A_both"))
    d["interaction"] = float((correct["A_both"] - correct["A_image"] -
                              correct["A_filter"] + correct["A"]).mean())
    return d


def instructions(dest):
    files = {}
    for m in CONFIGS:
        path = dest / (m + ".json")
        path.write_bytes(compact(config(m)).encode())
        assert get(path) == config(m)
        files[m] = dict(file=path.name, bytes=path.stat().st_size, sha256=digest(path))
    return files


def payload(row):
    path = check(WORK / row["file"], row["sha256"])
    assert path.stat().st_size == row["bytes"]
    return path


def summarize(features_by_method, heads, labels, cells):
    scores_by_method = {m: torch.stack([scores(z, h) for h in heads.values()])
                         for m,z in features_by_method.items()}
    data, correct = {}, {}
    for name, logits in scores_by_method.items():
        pred = logits.argmax(2)
        correct[name] = (pred == labels).double().numpy()
        data[name] = {}
        for i, (s, head) in enumerate(heads.items()):
            stats = metrics(logits[i], labels)
            row = {k: stats[k] for k in ["accuracy", "macro_f1", "mse"]}
            row["agreement_with_train"] = float((pred[i] == scores_by_method["train"][i].argmax(1)).double().mean())
            data[name][s] = row
    return data, effects(correct, cells)


@torch.inference_mode()
def main():
    allow_audit()
    tic = perf_counter()
    DEST.mkdir(exist_ok=True)
    manifest = get(RUNS / "AUDIT.json")
    trunk, stats, _ = load_trunk(payload(manifest["trunk"]))
    native = Generator(payload(manifest["generators"]["native"]))
    heads = {s: read(payload(r))[0] for s, r in manifest["heads"].items()}
    common = manifest["trunk"]["bytes"] + manifest["generators"]["native"]["bytes"]
    splits = panels(test=True)
    tasks = instructions(DEST)
    body = {"experiment_id": "MA-1079", "amendment": "AM-01", "instructions": tasks, "panels": {}}
    rows = []
    for key in ["val", "A", "B"]:
        p = splits[key]
        raw = pixels(p)
        labels = torch.from_numpy(p.labels)
        rec = {"sites": p.facts(), "configurations": {}}
        all_z = {}
        for m in CONFIGS:
            cfg = get(check(DEST / tasks[m]["file"], tasks[m]["sha256"]))
            x = standardize(raw, cfg["image"], stats)
            t = perf_counter()
            kb = kernel(native, cfg)
            time_gen = perf_counter()-t
            z, wall = features(trunk, x, kb)
            all_z[m] = z
            if m == key:
                ref = (get(RUNS / "DEVELOPMENT.json")["features"]["val"] if key == "val" else
                       manifest["panels"][key]["methods"]["native"]["feature_file"])
                saved = read(payload(ref))[0]
                assert torch.equal(saved["x" if key == "val" else "features"], z)
            path = DEST / (key + "-" + m + ".st")
            nt = len(cfg["nm"])
            calc = macs("native", 0, nt) * (1+int(bool(cfg["replacement_nm"]))) + len(x)*trunk_macs(nt)
            rec["configurations"][m] = dict(artifact=dump(path, {"features": z, "labels": labels}, panel=key),
                                            wall_s=wall, generator_s=time_gen, macs=calc)
            print(key, m, "complete", flush=True)
            del x
        rec["metrics"], rec["effect"] = summarize(all_z, heads, labels, p.cells)
        for m, vals in rec["metrics"].items():
            for seed, row in vals.items():
                detail = rec["configurations"][m]
                rows.append([key, seed, m, common + tasks[m]["bytes"] + manifest["heads"][seed]["bytes"],
                             0, 0, detail["macs"], detail["wall_s"], "accuracy", row["accuracy"],
                             "macro_f1", row["macro_f1"], "AM-01 descriptive. Frozen native classifier."])
        body["panels"][key] = rec
        write(DEST / ("progress-" + key + ".json"), rec)
    body["wall_s"] = perf_counter()-tic
    write(HERE / "runs" / "SUMMARY.json", body)
    with (HERE / "RESULTS_CORE.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow((ROOT / "RESULTS_CORE.csv").read_text().splitlines()[0].split(","))
        w.writerows(rows)


if __name__ == "__main__":
    setup()
    main()
