"""Recreate exactly the frozen deployments and features outside Git, with no fresh split."""

import torch

from study import MODELS, WORK, DEST, LOG, setup, require_audit, get, check
from physical import extract, make_trunk
from decoders import heads
from scenes import panel as urban, normalize, radiometry
from spectral import build


def match_files(records, recreated, dest):
    assert set(records) == set(recreated)
    for name, row in records.items():
        assert row == recreated[name]
        assert check(dest / row["file"], row["sha256"]).stat().st_size == row["bytes"]


def restore_parent():
    from settings import frozen

    frozen()
    needed = [MODELS["trunk"], *MODELS["gens"].values()]
    if not all((DEST / i["file"]).exists() for i in needed):
        train = urban("train")[0]
        stats = radiometry(train)
        data = build(normalize(train, stats, "fit"), stats)
        match_files(MODELS["gens"], data["gens"], DEST)
        assert data["trunk"] == MODELS["trunk"]
    for i in needed:
        assert check(DEST / i["file"], i["sha256"]).stat().st_size == i["bytes"]


def reproduce():
    require_audit()
    restore_parent()
    refs = get(LOG / "FIT.json")
    common = make_trunk(WORK)
    assert common == refs["trunk"]
    for orig in [refs["training"], get(LOG / "AUDIT_FIT.json"), get(LOG / "AUDIT_TEST.json")]:
        facts = orig["facts"]
        event = extract(common, facts["split"], facts["context"])
        assert event["facts"] == facts and event["truth"] == orig["truth"]
        for k in ("L", "S"):
            for m, rec in event["features"][k].items():
                assert all(
                    rec[field] == orig["features"][k][m][field] for field in ["file", "bytes", "sha256"]
                )
    result = heads(dict(trunk=common, training=refs["training"], opened=False))
    for tag, records in refs["heads"].items():
        match_files(records, result["heads"][tag], WORK)
    print("parent generators, trunk, 80 classifier packages and all features match")


if __name__ == "__main__":
    setup()
    with torch.inference_mode():
        reproduce()
