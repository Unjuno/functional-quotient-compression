"""Recompute MA-1076 predictors into a private folder without touching primary evidence."""
import argparse
import hashlib
import json

from cohorts import AUDIT, CACHE, PANELS, BUDGETS, OPS, frozen, init, sha, save, prepare, dataset
from trial import fitted
from serving import direct, cached, dump, restore, materialize, NAMES


def recreate(w, seed, decision, audit):
    panel = w["name"]
    folder = CACHE / "recreated" / f"{panel}_{seed}"
    folder.mkdir(exist_ok=True, mode=0o700, parents=True)
    train, sample, ids, parts = dataset(w, audit=True)
    assert parts == audit["parts"][panel]
    rows = {r["name"]: r for r in audit["records"] if (r["panel"], r["seed"]) == (panel, seed)}
    assert set(rows) == set(NAMES)
    models = {}
    def check(name, model):
        path = folder / (name + ".bin")
        raw = dump(model)
        assert len(raw) == rows[name]["bytes"]
        assert hashlib.sha256(raw).hexdigest() == rows[name]["sha256"]
        if path.exists():
            assert path.read_bytes() == raw
        else:
            path.write_bytes(raw)
        models[name] = restore(path.read_bytes())
    for name, model, fit in fitted(train, ids, seed, decision["epochs"]):
        for field in ("examples", "updates", "epochs"):
            assert fit[field] == rows[name]["fit"][field]
        check(name, model)
    for k in BUDGETS:
        for op in ("dhe", *OPS):
            m, _ = materialize(models[direct(op, k)], ids[k])
            check(cached(op, k), m)
    assert set(models) == set(NAMES)
    save(folder / "check.json", dict(panel=panel, seed=seed, audit_sha256=sha(AUDIT),
                                     models={k: r["sha256"] for k, r in rows.items()}))
    print(panel, seed, len(models), "files rebuilt exactly", flush=True)


if __name__ == "__main__":
    init()
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    f = frozen()
    assert args.seed is None or args.seed in f["seeds"]
    a = json.loads(AUDIT.read_text())
    prepare(audit=True)
    for w in PANELS:
        for seed in f["seeds"]:
            if args.seed is None or args.seed == seed:
                recreate(w, seed, f, a)
