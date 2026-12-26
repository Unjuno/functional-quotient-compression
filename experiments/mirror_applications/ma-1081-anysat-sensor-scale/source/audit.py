"""Only the committed pre-opening state may open the fresh partition."""

import argparse

from clockwork import benchmark
from contract import (
    LOG,
    WORK,
    check,
    freeze,
    locked,
    open_once,
    read,
    require_open,
    setup,
    write,
)
from encode import extract
from evaluation import finish
from geography import obtain
from sampling import make


def verify_inputs():
    locked()
    enc = read(LOG / "BACKBONE.json")["reduced"]
    final = read(LOG / "FIT.json")["final"]
    for v in [enc, *(r for t in final.values() for r in t["artifacts"].values())]:
        check(WORK / v["file"], v["sha256"], v["bytes"])


def audit(resume):
    verify_inputs()
    if resume:
        require_open()
    else:
        open_once()
    obtain("test")
    p = LOG / "DATA_TEST.json"
    if not resume or not p.is_file():
        write(p, make("test"))
    q = LOG / "FEATURE_TEST.json"
    if not resume or not q.is_file():
        write(q, extract("test", resume=resume))
    time = LOG / "TIMING.json"
    if not resume or not time.is_file():
        write(time, benchmark(resume))
    finish(read(time))


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "audit", "resume", "verify"])
    action = parser.parse_args().stage
    if action == "freeze":
        freeze()
    elif action == "verify":
        verify_inputs()
    else:
        audit(action == "resume")
