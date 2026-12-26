"""Shared small IO helpers. The immutable archive and teacher stay outside Git."""
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "PROTOCOL.json").read_text())
REF = P["references"]
CACHE = Path(os.environ.get("MA1079_CACHE", Path.home() / ".cache" / "ma1079"))
WORK = CACHE / "work-1079"
RUNS = ROOT / "runs"
METHODS = [line.split(":")[0] for line in P["controls"]]
BANDS = P["data"]["tiff_order"]


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise RuntimeError("SHA256 mismatch " + str(path))
    return path


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def get(path):
    return json.loads(path.read_text())


def wavelengths(key):
    return [P["data"]["bands_nm"][b] for b in P["data"][key]]


def dump(path, state, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {k: v.detach().cpu().contiguous().clone() for k, v in sorted(state.items())}
    save_file(data, str(path), metadata={"spec": compact(meta)})
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}


def read(path):
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return ({k: handle.get_tensor(k) for k in handle.keys()},
                json.loads(handle.metadata()["spec"]))


def setup():
    torch.set_num_threads(P["compute"]["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(107900)
    torch.use_deterministic_algorithms(True)
    WORK.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(exist_ok=True)


def versions():
    return dict(python=sys.version.split()[0], system=platform.system(),
                cpu=next(x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                         if x.startswith("model name")), threads=torch.get_num_threads(),
                packages={k: version(k) for k in ["torch", "numpy", "scipy", "timm", "torchvision",
                                                   "safetensors", "pyproj", "tifffile", "scikit-learn"]})


def manifest():
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted([
        ROOT / "PROTOCOL.json", RUNS / "DEVELOPMENT.json", *ROOT.glob("source/*.py"),
        *ROOT.glob("tests/*.py")])}


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def frozen():
    f = get(ROOT / "FREEZE.json")
    if (f["hashes"] != manifest() or f["audit_opened"] is not False or
            f["environment"] != versions() or f["experiment_id"] != "MA-1079"):
        raise RuntimeError("audit freeze or environment mismatch")
    # A clean source tree and a committed freeze are required for first access.
    if git("show", "HEAD:./FREEZE.json") != (ROOT / "FREEZE.json").read_text().strip():
        raise RuntimeError("uncommitted freeze")
    return f


def freeze():
    path = ROOT / "FREEZE.json"
    if path.exists() or (RUNS / "AUDIT_OPENED.json").exists():
        raise RuntimeError("refuse freeze overwrite")
    if git("status", "--porcelain", "--", "PROTOCOL.json", "source", "tests", "runs/DEVELOPMENT.json"):
        raise RuntimeError("commit implementation and development first")
    write(path, dict(experiment_id="MA-1079", revision=git("rev-parse", "HEAD"), audit_opened=False,
                     environment=versions(), hashes=manifest(), selected=get(RUNS / "DEVELOPMENT.json")["selected"]))


def allow_audit():
    frozen()
    if not (RUNS / "AUDIT_OPENED.json").is_file():
        raise RuntimeError("no audit marker")


def open_audit():
    frozen()
    with (RUNS / "AUDIT_OPENED.json").open("x") as f:
        f.write(compact(dict(experiment_id="MA-1079", revision=git("rev-parse", "HEAD"),
                             freeze_sha256=digest(ROOT / "FREEZE.json"), audit_opened=True)) + "\n")


def fetch():
    import urllib.request
    CACHE.mkdir(parents=True, exist_ok=True)
    base = REF["dataset"] + "/resolve/" + REF["data_rev"] + "/"
    pairs = [(base + REF["archive"], CACHE / REF["archive"], REF["archive_sha256"]),
             (REF["model"] + "/resolve/" + REF["model_rev"] + "/" + REF["model_file"],
              CACHE / REF["model_file"], REF["model_sha256"])]
    for key, sha in REF["spatial_list_sha256"].items():
        filename = "eurosat-spatial-" + key + ".txt"
        pairs.append((base + filename, CACHE / filename, sha))
    for name, sha in REF["sources"].items():
        url = ("https://raw.githubusercontent.com/zhu-xlab/DOFA/" + REF["source_rev"] + "/" + name)
        pairs.append((url, CACHE / "upstream" / name, sha))
    for url, path, sha in pairs:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            tmp = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(url + "?download=true", tmp)
            check(tmp, sha).replace(path)
        print(path.name, check(path, sha).stat().st_size, flush=True)


if __name__ == "__main__":
    fetch()
