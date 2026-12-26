"""Independent event and experiment locks, with exact hashes of reused parent modules."""

import subprocess
from pathlib import Path

from contract import CACHE, compact, digest, git, read, setup, sha, write

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "runs"
FILE = ROOT / "PROTOCOL.json"
LOCK = ROOT / "FREEZE.json"
OPEN = LOG / "OPEN.json"
WORK = CACHE / "work-1081-flood"
CAT = CACHE / "flood-catalog"
MEDIA = CACHE / "sen1floods"
P = read(FILE)
D = P["data"]
SEEDS = P["fresh"]["worlds_or_seeds"]
DEV = P["development"]["worlds_or_seeds"][0]
TAGS = P["controls"]
ALT = {"interpolate": "private", "zero": "view", "swap": "view", "fixed": "view", "folded": "view"}
ALL = TAGS + list(ALT)
SENSORS = D["sensors"]
REUSE = ["bundle", "clockwork", "contract", "encode", "geography", "heads", "sampling"]
RATIOS = D["known"] + D["held"]


def init():
    setup()
    for q in (WORK, CAT, LOG, MEDIA):
        q.mkdir(parents=True, exist_ok=True)


def developing():
    if OPEN.exists() or LOCK.exists():
        raise RuntimeError("frozen")


def pinned():
    paths = [
        FILE,
        LOG / "INPUTS.json",
        LOG / "PREPARE.json",
        LOG / "FIT.json",
        *ROOT.glob("source/*.py"),
        *ROOT.glob("tests/*.py"),
        ROOT.parent / "PROTOCOL.json",
        ROOT.parent / "requirements.txt",
        *(ROOT.parent / "source" / (k + ".py") for k in REUSE),
    ]
    return {str(p.relative_to(ROOT.parent)): digest(p) for p in sorted(paths)}


def freeze():
    developing()
    if git("status", "--porcelain", "--", ".", root=ROOT):
        raise RuntimeError("check in the implementation, controls and paid files before opening")
    write(
        LOCK,
        {
            "id": "MA-1081 AM-01",
            "code": git("rev-parse", "HEAD"),
            "sha256": pinned(),
            "opened": False,
        },
    )


def validate():
    rec = read(LOCK)
    assert rec["sha256"] == pinned() and not rec["opened"]
    prefix = git("rev-parse", "--show-prefix", root=ROOT.parent)
    assert (
        git("show", "HEAD:" + prefix + "flood/" + LOCK.name, root=ROOT) == LOCK.read_text().strip()
    )
    for k, h in rec["sha256"].items():
        raw = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", rec["code"] + ":" + prefix + k]
        )
        assert sha(raw) == h
    if OPEN.exists():
        opened = read(OPEN)
        assert opened["opened"] and opened["lock"] == digest(LOCK)
        assert git("rev-parse", opened["revision"] + "^") == rec["code"]
        assert (
            git("show", opened["revision"] + ":" + prefix + "flood/" + LOCK.name)
            == LOCK.read_text().strip()
        )
        assert not git(
            "ls-tree",
            opened["revision"],
            "--",
            "runs/OPEN.json",
            "runs/TEST.json",
            "runs/CLOCK.json",
            root=ROOT,
        )
        git("merge-base", "--is-ancestor", opened["revision"], "HEAD", root=ROOT)


def open_once():
    validate()
    with OPEN.open("x") as f:
        f.write(
            compact({"revision": git("rev-parse", "HEAD"), "lock": digest(LOCK), "opened": True})
            + "\n"
        )


def allowed(split, r=None, s=None):
    if split not in ["train", "dev", "test"]:
        raise ValueError("invalid split")
    if split == "test":
        if not OPEN.is_file() or not LOCK.is_file():
            raise RuntimeError("sealed")
        assert read(OPEN)["lock"] == digest(LOCK) and read(OPEN)["opened"]
    if r is not None and r not in (RATIOS if split == "test" else D["known"]):
        raise ValueError("held ratio")
    if s is not None and s not in SENSORS:
        raise ValueError("sensor")


def cells(split):
    allowed(split)
    return [(s, r) for s in SENSORS for r in (RATIOS if split == "test" else D["known"])]
