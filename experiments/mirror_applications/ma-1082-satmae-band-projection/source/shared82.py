import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "runs"
CACHE = Path(os.environ.get("EO", Path.home() / ".cache" / "ma1082"))
WORK = CACHE / "work-1082"
WORK.mkdir(parents=True, exist_ok=True)
OLD = ROOT.parent / "ma-1079-dofa-wavelength-filter"
P = json.loads((ROOT / "PROTOCOL.json").read_text())
D = P["data"]
UP = P["upstream"]
TAGS = P["controls"]
GROUPS = D["groups"]
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(f):
    return json.loads(f.read_text())


def compact(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(f, v):
    tmp = f.with_suffix(".writing")
    tmp.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")
    tmp.replace(f)


def git(*args, root=ROOT):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def save(path, tensors, meta):
    save_file(
        {k: tensors[k].detach().contiguous().clone() for k in sorted(tensors)},
        path,
        metadata={"spec": compact(meta)},
    )
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def load(record, folder=WORK):
    path = folder / record["file"]
    assert path.stat().st_size == record["bytes"] and digest(path) == record["sha256"]
    with safe_open(path, framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, json.loads(f.metadata()["spec"])  # noqa: SIM118


LOCK = ROOT / "FREEZE.json"
OPEN = LOG / "OPENED.json"


def manifest():
    paths = [
        ROOT / "PROTOCOL.json",
        LOG / "DEVELOPMENT.json",
        ROOT / "requirements.txt",
        *ROOT.glob("source/*.py"),
        *ROOT.glob("tests/*.py"),
        OLD / "source/spatial.py",
        OLD / "source/common.py",
        OLD / "PROTOCOL.json",
        *[OLD / d / "runs/AUDIT.json" for d in ["", "matched", "mean_filter"]],
    ]
    return {str(f.relative_to(ROOT.parent)): digest(f) for f in sorted(paths)}


def check_lock():
    assert read(LOCK)["manifest"] == manifest()
    rev = read(LOCK)["revision"]
    assert git("show", "HEAD:./FREEZE.json") == LOCK.read_text().strip()
    for name, h in manifest().items():
        b = subprocess.check_output(
            ["git", "show", rev + ":experiments/mirror_applications/" + name], cwd=ROOT
        )
        assert hashlib.sha256(b).hexdigest() == h


def opened():
    if not OPEN.exists() or not LOCK.exists():
        raise RuntimeError("test sealed")
    assert read(OPEN)["lock"] == digest(LOCK)
    assert git("rev-parse", read(OPEN)["commit"] + "^") == read(LOCK)["revision"]


def upstream():
    u = CACHE / "satmae"
    assert git("rev-parse", "HEAD", root=u) == UP["commit"]
    assert not git(
        "status", "--porcelain", "--", "models_mae_group_channels.py", "util", root=u
    )
    sys.path.insert(0, str(u))
    f = CACHE / "satbase.st"
    assert f.stat().st_size == UP["bytes"] and digest(f) == UP["sha256"]
    from safetensors.torch import load_file

    return load_file(f)
