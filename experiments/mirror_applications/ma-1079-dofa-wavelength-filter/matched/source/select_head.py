"""Development-only matched readout calibration. No test data."""
from time import perf_counter
import numpy as np
import torch

from shared import (HERE, TRACE, DEST, LISTS, SPEC, DEV, get, load_pair,
                    require_parent, dump, setup, write, features)
from spatial import pixels, standardize, panels
from probe import fit, scores, metrics


def choose(train, y, validation, labels):
    grid = []
    for a in [0.001, 0.01, 0.1, 1.0]:
        rows = []
        for seed in SPEC["development"]["worlds_or_seeds"]:
            h, info = fit(train, y, a, seed)
            row = metrics(scores(validation, h), labels)
            rows.append(dict(**info, accuracy=row["accuracy"], mse=row["mse"], macro_f1=row["macro_f1"]))
        grid.append(dict(alpha=a, rows=rows, accuracy=np.mean([r["accuracy"] for r in rows]),
                         mse=np.mean([r["mse"] for r in rows])))
    return max(grid, key=lambda r: (r["accuracy"], -r["mse"], r["alpha"]))["alpha"], grid


@torch.inference_mode()
def develop(dest):
    require_parent()
    dest.mkdir(exist_ok=True, parents=True)
    t = perf_counter()
    (trunk, stats, _), native = load_pair()
    places = panels()
    out = dict(experiment_id="MA-1079", amendment="AM-02", audit_opened=False,
               features={}, grid={}, selected={})
    features_by_site = {}
    for part in ("train","val"):
        panel = places[part]
        assert panel.facts()["digest"] == DEV["splits"][part]["digest"]
        raw = pixels(panel)
        y = torch.from_numpy(panel.labels)
        for k, nm in LISTS.items():
            x = standardize(raw, SPEC["data"][k], stats)
            z, sec = features(trunk, x, native(nm))
            name = part+"-"+k
            row = dump(dest/(name+".st"), dict(x=z, y=y), bands=SPEC["data"][k])
            out["features"][name] = dict(**row, feature_wall_s=sec, locations=panel.facts())
            features_by_site[name] = z, y
            print(name, row["sha256"], flush=True)
            del x
        del raw
    for k in LISTS:
        a, grid = choose(*features_by_site["train-"+k], *features_by_site["val-"+k])
        out["grid"][k], out["selected"][k] = grid, a
        print(k, a, [(r["alpha"], r["accuracy"]) for r in grid], flush=True)
    out["wall_s"] = perf_counter()-t
    return out


if __name__ == "__main__":
    setup()
    if (HERE/"FREEZE.json").exists() or (TRACE/"AUDIT_OPENED.json").exists():
        raise RuntimeError("selection closed")
    write(TRACE/"DEVELOPMENT.json", develop(DEST))
