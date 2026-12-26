"""Freeze gate and exactly specified fresh run. Resume the same run after an interruption."""

import argparse

import torch
from settings import DEST, RUN, SENSORS, get, write, setup, open_audit, require_audit, freeze, check
from features80 import extract, loaded
from clock80 import benchmark
from assess import report, SEEDS
from readout import score


@torch.inference_mode()
def intervene(dev, panels):
    out = {}
    for ctx, ev in panels.items():
        labels = loaded(DEST, ev["counts"])
        for sensor in SENSORS:
            ss = out[ctx + "-" + sensor] = {}
            for k in ["mirror", "rank8", "reverse", "stationary"]:
                x = loaded(DEST, ev["features"][sensor][k])["x"]
                ss[k] = {}
                for s in SEEDS:
                    head = loaded(DEST, dev["heads"]["mirror"][s])
                    m = score(x, labels["y"], labels["scene"], head, sensor)
                    ss[k][s] = {a: m[a] for a in ["miou", "pixel_acc", "pred_sha256"]}
    return out


def run(resume):
    dev = get(RUN / "DEVELOPMENT.json")
    for row in [
        dev["models"]["trunk"],
        *dev["models"]["gens"].values(),
        *(r for g in dev["heads"].values() for r in g.values()),
    ]:
        assert check(DEST / row["file"], row["sha256"]).stat().st_size == row["bytes"]
    if not resume:
        open_audit()
    require_audit()
    panels = {}
    for ctx in ["fit", "test"]:
        location = RUN / ("AUDIT_" + ctx.upper() + ".json")
        if resume and location.exists():
            panels[ctx] = get(location)
        else:
            panels[ctx] = extract(dev["models"], "audit", ctx)
            write(location, panels[ctx])
    a, b = [v["facts"] for v in panels.values()]
    assert all(a[k] == b[k] for k in ["memberships", "counts_sha256", "class_support"])
    clock_path = RUN / "CLOCK.json"
    if resume and clock_path.exists():
        clock = get(clock_path)
    else:
        clock = benchmark(dev, DEST)
        write(clock_path, clock)
    write(RUN / "FIXED_MIRROR_HEAD.json", intervene(dev, panels))
    report(dev, panels, clock)
    for name, v in panels.items():
        write(RUN / ("AUDIT_" + name.upper() + ".json"), v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["freeze", "audit", "resume"])
    args = ap.parse_args()
    setup()
    if args.mode == "freeze":
        freeze()
    else:
        run(args.mode == "resume")
