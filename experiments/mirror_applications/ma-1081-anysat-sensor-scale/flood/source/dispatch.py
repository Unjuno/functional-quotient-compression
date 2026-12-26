"""Only open the four reserved events on a committed independent AM-01 lock."""

import argparse

from clocks import benchmark
from contract import check, read, write
from effects import finish
from frozen import LOG, SEEDS, WORK, allowed, freeze, init, open_once, validate
from representation import test_inputs


def verify_paid():
    validate()
    paid = [read(LOG / "PREPARE.json")["encoder"]]
    fitted = read(LOG / "FIT.json")["final"]
    for seed in SEEDS:
        paid.extend(fitted[str(seed)]["policies"].values())
    assert len(paid) == 46
    for rec in paid:
        check(WORK / rec["file"], rec["sha256"], rec["bytes"])


def audit(resume):
    verify_paid()
    if resume:
        allowed("test")
    else:
        open_once()
    data = LOG / "TEST.json"
    if not resume or not data.is_file():
        write(data, test_inputs())
    times = LOG / "CLOCK.json"
    if not resume or not times.is_file():
        write(times, benchmark(resume))
    finish(read(times))


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("action", choices=["freeze", "verify", "audit", "resume"])
    args = opts.parse_args()
    init()
    if args.action == "freeze":
        freeze()
    elif args.action == "verify":
        verify_paid()
    else:
        audit(args.action == "resume")
