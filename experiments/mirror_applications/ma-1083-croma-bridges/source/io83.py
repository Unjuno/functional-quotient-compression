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
OLD = ROOT.parent / "ma-1081-anysat-sensor-scale/flood/runs/INPUTS.json"
EO = Path(os.environ.get("EO", Path.home() / ".cache/ma1083"))
WORK = EO / "work-1083-am02"
WORK.mkdir(parents=True, exist_ok=True)
CAT = EO / "flood-catalog"
MEDIA = EO / "sen1floods"
LOCK = ROOT / "FREEZE.json"
OPEN = LOG / "OPENED.json"


def read(f):
    return json.loads(f.read_text())


def compact(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))


def write(f, x):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, allow_nan=False, indent=2) + "\n")
    tmp.replace(f)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(f):
    with f.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


P = read(ROOT / "PROTOCOL.json")
D = P["data"]
REL = P["release"]
TAGS = P["controls"]
SIMPLE = ["tie", "gain", "lowrank", "free"]
CONDS = ["clean", "shift", "mismatch", "noise1", "noise2", "noise3"]
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)


def save(f, state, meta):
    save_file(
        {k: state[k].detach().contiguous().clone() for k in sorted(state)},
        f,
        metadata={"spec": compact(meta)},
    )
    return {"file": f.name, "bytes": f.stat().st_size, "sha256": digest(f)}


def load(row, folder=WORK):
    f = folder / row["file"]
    assert digest(f) == row["sha256"] and f.stat().st_size == row["bytes"]
    with safe_open(f, "pt") as obj:
        keys = obj.keys()
        return {k: obj.get_tensor(k) for k in keys}, json.loads(obj.metadata()["spec"])


def git(*a, root=ROOT):
    return subprocess.check_output(["git", "-C", str(root), *a], text=True).strip()


def manifest():
    paths = [
        ROOT / "AMENDMENT.md",
        ROOT / "INCIDENT.md",
        ROOT / "incident/runs/FIT.json",
        ROOT / "incident/runs/INPUTS.json",
        ROOT / "PROTOCOL.json",
        LOG / "INPUTS.json",
        LOG / "FIT.json",
        ROOT / "requirements.txt",
        OLD,
        *ROOT.glob("source/*.py"),
        *ROOT.glob("tests/*.py"),
    ]
    return {str(f.relative_to(ROOT.parent)): digest(f) for f in sorted(paths)}


def verify_lock():
    record = read(LOCK)
    assert manifest() == record["manifest"]
    assert git("show", "HEAD:./FREEZE.json") == LOCK.read_text().strip()
    for k, h in manifest().items():
        assert (
            sha(
                subprocess.check_output(
                    [
                        "git",
                        "show",
                        record["code"] + ":experiments/mirror_applications/" + k,
                    ],
                    cwd=ROOT,
                )
            )
            == h
        )


def allowed(split):
    if split not in ["train", "dev", "test"]:
        raise ValueError(split)
    if split == "test":
        if not OPEN.exists() or not LOCK.exists():
            raise RuntimeError("sealed")
        assert read(OPEN)["lock"] == digest(LOCK)
        assert git("rev-parse", read(OPEN)["commit"] + "^") == read(LOCK)["code"]


def upstream():
    u = EO / "croma"
    f = EO / REL["file"]
    assert git("rev-parse", "HEAD", root=u) == REL["commit"]
    assert digest(u / "use_croma.py") == REL["source_digest"]
    assert f.stat().st_size == REL["length"] and digest(f) == REL["sha256"]
    sys.path.insert(0, str(u))
    import use_croma

    assert Path(use_croma.__file__).resolve() == u / "use_croma.py"
    return use_croma
