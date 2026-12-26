"""AM-02 uses the exact paid parent encoders and training data."""
from pathlib import Path
from time import perf_counter
from common import (ROOT, WORK, RUNS, P, digest, check, compact, get, write, frozen, git, allow_audit,
                    read, dump, versions, setup)
from model import Generator, features, load_trunk

HERE = ROOT / "matched"
TRACE = HERE / "runs"
DEST = WORK / "matched"
SPEC = get(HERE / "PROTOCOL.json")
PAID = get(RUNS / "AUDIT.json")
DEV = get(RUNS / "DEVELOPMENT.json")
LISTS = {k: [P["data"]["bands_nm"][b] for b in SPEC["data"][k]] for k in "CD"}


def paid(row):
    path = check(WORK / row["file"], row["sha256"])
    if path.stat().st_size != row["bytes"]:
        raise ValueError("parent size mismatch")
    return path


def require_parent():
    allow_audit()
    # Verify exact committed manifests, not just the freeze snapshot.
    import hashlib
    import subprocess
    for path in [RUNS/"AUDIT.json", RUNS/"DEVELOPMENT.json", RUNS/"AUDIT_OPENED.json"]:
        ref = SPEC["base_commit"] + ":./runs/" + path.name
        assert subprocess.check_output(["git","show",ref],cwd=ROOT) == path.read_bytes()


def hashes():
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted([
        HERE/"PROTOCOL.json", TRACE/"DEVELOPMENT.json", RUNS/"AUDIT.json",
        *HERE.glob("source/*.py"), *HERE.glob("tests/*.py")])}


def freeze_matched():
    require_parent()
    path = HERE/"FREEZE.json"
    if path.exists() or (TRACE/"AUDIT_OPENED.json").exists():
        raise RuntimeError("freeze exists")
    if git("status", "--porcelain", "--", "matched/PROTOCOL.json", "matched/source",
           "matched/tests", "matched/runs/DEVELOPMENT.json"):
        raise RuntimeError("commit selection and source")
    write(path, dict(experiment_id="MA-1079", amendment="AM-02", audit_opened=False,
                     selected=get(TRACE/"DEVELOPMENT.json")["selected"],
                     revision=git("rev-parse","HEAD"), hashes=hashes(), environment=versions()))


def verify_freeze():
    require_parent()
    path = HERE/"FREEZE.json"
    f = get(path)
    if f["hashes"] != hashes() or versions() != f["environment"] or f["audit_opened"] is not False:
        raise RuntimeError("matched freeze mismatch")
    if git("show", "HEAD:./matched/FREEZE.json") != path.read_text().strip():
        raise RuntimeError("uncommitted AM-02 freeze")
    return f


def open_matched():
    verify_freeze()
    with (TRACE/"AUDIT_OPENED.json").open("x") as f:
        f.write(compact({"amendment":"AM-02", "revision":git("rev-parse","HEAD"),
                         "audit_opened":True, "freeze_sha256":digest(HERE/"FREEZE.json")}) + "\n")


def load_pair():
    return load_trunk(paid(PAID["trunk"])), Generator(paid(PAID["generators"]["native"]))
