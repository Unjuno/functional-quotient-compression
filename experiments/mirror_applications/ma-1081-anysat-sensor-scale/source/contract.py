"""Pins, deterministic metadata and the write-once opening record for MA-1081."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path(__file__).resolve().parents[1]
CACHE = Path(os.getenv("MA1081_CACHE", Path.home() / ".cache/ma1081"))
DATA = CACHE / "pastis"
WORK = CACHE / "work-1081"
UPSTREAM = CACHE / "anysat"
LOG = HOME / "runs"
OPEN = LOG / "OPENED.json"
LOCK = HOME / "FREEZE.json"
FILE = HOME / "PROTOCOL.json"


def read(p):
    return json.loads(p.read_text())


P = read(FILE)
D = P["data"]
TRAIN = D["seen"]
ALL = TRAIN + D["held"]
RATIOS = D["known"] + D["unseen"]
SEEDS = P["fresh"]["worlds_or_seeds"]
DEV = P["development"]["worlds_or_seeds"][0]
TAGS = P["controls"]
VIEWS = TAGS + ["interpolate", "zero", "swap", "fixed"]


def setup():
    import torch

    torch.set_num_threads(P["compute"]["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(1081)
    for p in [WORK, DATA, LOG]:
        p.mkdir(parents=True, exist_ok=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(p, hashval, size=None):
    if (size is not None and p.stat().st_size != size) or digest(p) != hashval:
        raise ValueError(f"artifact mismatch: {p}")
    return p


def compact(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(p)


def write(p, v):
    atomic(p, (json.dumps(v, indent=2, allow_nan=False) + "\n").encode())


def git(*args, root=HOME):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def frozen_files():
    paths = [
        FILE,
        HOME / "DIAGNOSTICS.md",
        LOG / "INPUTS.json",
        LOG / "DATA_TRAIN.json",
        LOG / "DATA_DEV.json",
        LOG / "FEATURE_TRAIN.json",
        LOG / "FEATURE_DEV.json",
        LOG / "BACKBONE.json",
        LOG / "FIT.json",
        HOME / "requirements.txt",
        *HOME.glob("source/*.py"),
        *HOME.glob("tests/*.py"),
    ]
    return {str(f.relative_to(HOME)): digest(f) for f in sorted(paths)}


def freeze():
    if OPEN.exists() or LOCK.exists():
        raise RuntimeError("already locked")
    if git("status", "--porcelain", "--", "."):
        raise RuntimeError("commit preparation before lock")
    write(
        LOCK,
        {
            "experiment_id": "MA-1081",
            "revision": git("rev-parse", "HEAD"),
            "files": frozen_files(),
            "opened": False,
        },
    )


def locked():
    rec = read(LOCK)
    assert rec["files"] == frozen_files()
    prefix = git("rev-parse", "--show-prefix")
    assert git("show", "HEAD:" + prefix + LOCK.name) == LOCK.read_text().strip()
    for k, h in rec["files"].items():
        assert (
            sha(
                subprocess.check_output(
                    ["git", "-C", str(HOME), "show", rec["revision"] + ":" + prefix + k]
                )
            )
            == h
        )


def open_once():
    locked()
    with OPEN.open("x") as f:
        f.write(
            compact(
                {
                    "experiment_id": "MA-1081",
                    "revision": git("rev-parse", "HEAD"),
                    "freeze": digest(LOCK),
                    "opened": True,
                }
            )
            + "\n"
        )


def require_open():
    if not OPEN.is_file() or not LOCK.is_file():
        raise RuntimeError("sealed")
    assert read(OPEN)["freeze"] == digest(LOCK) and read(OPEN)["opened"] is True


def allowed(split, sensor=None, ratio=None):
    if split not in ["train", "dev", "test"]:
        raise ValueError(split)
    if split == "test":
        require_open()
    if sensor is not None and sensor not in (ALL if split == "test" else TRAIN):
        raise ValueError("instrument held from downstream development")
    if ratio is not None and ratio not in (RATIOS if split == "test" else D["known"]):
        raise ValueError("ratio held from downstream development")


def upstream():
    root = P["upstream"]
    if not UPSTREAM.exists():
        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", root["code"], str(UPSTREAM)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(UPSTREAM), "checkout", "--detach", root["commit"]], check=True
        )
    assert git("rev-parse", "HEAD", root=UPSTREAM) == root["commit"]
    assert not git("status", "--porcelain", "--", "hubconf.py", "src", root=UPSTREAM)
    sys.path.insert(0, str(UPSTREAM))
    return root["weights"]


def environment():
    import platform
    from importlib.metadata import version

    import torch

    cpu = next(
        (
            t.split(":", 1)[1].strip()
            for t in Path("/proc/cpuinfo").read_text().splitlines()
            if t.startswith("model name")
        ),
        "",
    )
    return {
        "python": platform.python_version(),
        "cpu": cpu,
        "threads": torch.get_num_threads(),
        "versions": {
            name: version(name)
            for name in [
                "torch",
                "torchvision",
                "numpy",
                "requests",
                "rasterio",
                "safetensors",
                "timm",
            ]
        },
    }
