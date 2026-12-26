"""AM-01 study state. Resume never refits the calibration or replaces finished timings."""

import argparse

from study import LOG, WORK, DEST, get, write, check, setup, freeze, require_audit, open_audit
from physical import extract
from clocks_ch import clocks
from eval_ch import finalize


def run(resume):
    dev = get(LOG / "FIT.json")
    for root, rows in [
        (WORK, [dev["trunk"], *(s for v in dev["heads"].values() for s in v.values())]),
        (DEST, list(dev["generators"].values())),
    ]:
        for r in rows:
            assert check(root / r["file"], r["sha256"]).stat().st_size == r["bytes"]
    if not resume:
        open_audit()
    require_audit()
    events = {}
    for ctx in ["fit", "test"]:
        p = LOG / ("AUDIT_" + ctx.upper() + ".json")
        if p.exists() and resume:
            events[ctx] = get(p)
        else:
            events[ctx] = extract(dev["trunk"], "audit", ctx)
            write(p, events[ctx])
    for k in ["mask_sha256", "membership", "valid_per_scene"]:
        assert events["fit"]["facts"][k] == events["test"]["facts"][k]
    path = LOG / "TIMING.json"
    if path.exists() and resume:
        runtime = get(path)
    else:
        runtime = clocks(dev, events["test"])
        write(path, runtime)
    finalize(dev, events, runtime)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "run", "resume"])
    args = p.parse_args()
    setup()
    if args.mode == "freeze":
        freeze()
    else:
        run(args.mode == "resume")
