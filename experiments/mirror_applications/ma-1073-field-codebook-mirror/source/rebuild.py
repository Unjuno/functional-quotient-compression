"""Rebuild frozen binary files outside Git, preserving the original timings."""
import argparse
import hashlib
import json

from panels import AUDIT, CACHE, FREEZE, NAMES, PANELS, dataset, frozen, init, prepare, save, sha
from study import fit
from tables import encode


def check(path, data, item):
    assert len(data) == item["bytes"]
    assert hashlib.sha256(data).hexdigest() == item["sha256"]
    if path.exists():
        assert path.read_bytes() == data
    else:
        path.write_bytes(data)


def rebuild(folder, panel, seed):
    f = frozen()
    a = json.loads(AUDIT.read_text())
    assert a["freeze_sha256"] == sha(FREEZE)
    assert seed in f["seeds"]
    w = next(w for w in PANELS if w["name"] == panel)
    train, _, parts = dataset(w, "audit")
    assert a["parts"][panel] == parts
    target = folder / f"{panel}_{seed}"
    target.mkdir(parents=True, mode=0o700, exist_ok=True)
    rows = {r["name"]: r for r in a["records"] + a["folded"]
            if r["panel"] == panel and r["seed"] == seed}
    assert set(rows) == {*NAMES, "folded"}
    for name in NAMES:
        row = rows[name]
        model, history = fit(name, seed, train, f["epochs"][name])
        assert all(history[k] == row[k] for k in ("epochs", "updates", "examples"))
        check(target / (name + ".bin"), encode(model), row)
        if name == f["selection"]:
            check(target / "folded.bin", encode(model.fold()), rows["folded"])
        print(panel, seed, name, "exact", flush=True)
    save(target / "rebuild.json", dict(panel=panel, seed=seed, audit_sha256=sha(AUDIT),
                                        models={k: v["sha256"] for k, v in rows.items()}))


if __name__ == "__main__":
    init()
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=[w["name"] for w in PANELS])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    f = frozen()
    assert args.seed is None or args.seed in f["seeds"]
    prepare(audit=True)
    for w in PANELS:
        for seed in f["seeds"]:
            if args.panel in (None, w["name"]) and args.seed in (None, seed):
                rebuild(CACHE / "reconstructed", w["name"], seed)
