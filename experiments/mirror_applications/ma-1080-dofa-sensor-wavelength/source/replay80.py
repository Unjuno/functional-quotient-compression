"""Reconstruct the published artifacts without a new split, sweep, timing or status."""

from settings import RUN, DEST, require_audit, setup, get, check, SENSORS, NAMES, dump
from features80 import extract, normalize, panel, radiometry, build, loaded, inputs, head_key
from readout import fit
from verify80 import payloads


def match(source, rebuilt):
    assert rebuilt["sha256"] == source["sha256"] and source["bytes"] == rebuilt["bytes"]
    assert check(DEST / source["file"], source["sha256"]).stat().st_size == source["bytes"]


def rebuild():
    require_audit()
    ref = get(RUN / "DEVELOPMENT.json")
    raw = panel("train")
    stats = radiometry(raw[0])
    assert stats.tolist() == ref["stats"]
    base = build(normalize(raw[0], stats, "fit"), stats, DEST)
    match(ref["models"]["trunk"], base["trunk"])
    for k in NAMES:
        match(ref["models"]["gens"][k], base["gens"][k])
    for ev in [*ref["panels"].values(), get(RUN / "AUDIT_FIT.json"), get(RUN / "AUDIT_TEST.json")]:
        name = ev["facts"]["split"]
        gen = extract(base, name, ev["facts"]["context"], DEST, raw if name == "train" else None)
        assert ev["facts"] == gen["facts"]
        match(ev["counts"], gen["counts"])
        for sensor in SENSORS:
            for tag, r in gen["features"][sensor].items():
                match(ev["features"][sensor][tag], r)
    training = ref["panels"]["train"]
    truth = loaded(DEST, training["counts"])["y"]
    for tag in NAMES:
        if tag != head_key(tag):
            continue
        feats = inputs(DEST, training, tag)
        for s, row in ref["heads"][tag].items():
            head, info = fit(feats, truth, ref["alpha"], int(s), tag == "independent")
            out = dump(
                DEST / row["file"],
                head,
                outputs=7,
                head="per_sensor" if tag == "independent" else "shared",
                affine=True,
            )
            assert info["indices_sha256"] == row["indices_sha256"]
            match(row, out)
    print(len(payloads(ref)), "payload files rebuilt", flush=True)


if __name__ == "__main__":
    import torch

    setup()
    with torch.inference_mode():
        rebuild()
