"""Use AM-01's work directory at the two verifier-only bundle.load call sites.

Run from flood/ with PYTHONPATH=source:../source. Frozen verification, training,
scores, artifact digests and all assertions are unchanged.
"""
import argparse
import sys
from functools import partial
from pathlib import Path

import bundle
from frozen import ROOT, WORK, init

if __name__ == "__main__":
    script = sys.argv.pop(1)
    assert script in {"rebuild", "check_flood"} and Path.cwd() == ROOT
    # Only change the imported verifier binding. Leave bundle and model code intact.
    import importlib

    verifier = importlib.import_module(script)
    assert verifier.load is bundle.load
    verifier.load = partial(bundle.load, dest=WORK)
    if script == "rebuild":
        verifier.main()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--record", action="store_true")
        init()
        verifier.main(parser.parse_args().record)
