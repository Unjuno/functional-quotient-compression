"""Paths, public sources and lock validation for the paired DOFA study."""

from pathlib import Path
import hashlib
import os
import subprocess
import sys
import urllib.request

HERE = Path(__file__).resolve().parents[1]
BASE = HERE.parent / "ma-1079-dofa-wavelength-filter"
os.environ["MA1079_CACHE"] = os.environ.get("MA1080_CACHE", str(Path.home() / ".cache" / "ma1080"))
sys.path.insert(0, str(BASE / "source"))
from common import CACHE, REF, check, compact, digest, dump as dump, get, read as read, versions, write  # noqa: E402

P = get(HERE / "PROTOCOL.json")
R = P["references"]
SENSORS = P["data"]["sensors"]
NAMES = P["controls"]
DEST = CACHE / "work-1080"
RUN = HERE / "runs"
LOCK = HERE / "FREEZE.json"
MARK = RUN / "AUDIT_OPENED.json"
DATA = CACHE / "acg"
TAR = DATA / Path(R["archive"]).name
INDEX = DATA / "urban_lc.csv"


def setup():
    import torch

    torch.set_num_threads(P["compute"]["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(108001)
    RUN.mkdir(exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)


def git(*args):
    return subprocess.check_output(["git", "-C", str(HERE), *args], text=True).strip()


def hashes():
    files = [
        HERE / "PROTOCOL.json",
        RUN / "DEVELOPMENT.json",
        *HERE.glob("source/*.py"),
        *HERE.glob("tests/*.py"),
        BASE / "PROTOCOL.json",
        *(BASE / "source" / n for n in ["common.py", "model.py", "factors.py"]),
    ]
    return {str(p.relative_to(HERE.parent)): digest(p) for p in sorted(files)}


def freeze():
    if LOCK.exists() or MARK.exists():
        raise RuntimeError("study already closed")
    if git(
        "status",
        "--porcelain",
        "--",
        "PROTOCOL.json",
        "runs/DEVELOPMENT.json",
        "source",
        "tests",
        "../ma-1079-dofa-wavelength-filter/source",
    ):
        raise RuntimeError("commit the implementation and preparation first")
    dev = get(RUN / "DEVELOPMENT.json")
    assert dev["audit_opened"] is False
    write(
        LOCK,
        dict(
            experiment_id=P["experiment_id"],
            revision=git("rev-parse", "HEAD"),
            environment=versions(),
            alpha=dev["alpha"],
            hashes=hashes(),
            audit_opened=False,
        ),
    )


def frozen():
    rec = get(LOCK)
    assert rec["hashes"] == hashes()
    assert (
        git("show", "HEAD:experiments/mirror_applications/" + HERE.name + "/FREEZE.json")
        == LOCK.read_text().strip()
    )
    for k, sha in rec["hashes"].items():
        data = subprocess.check_output(
            ["git", "-C", str(HERE), "show", rec["revision"] + ":experiments/mirror_applications/" + k]
        )
        assert hashlib.sha256(data).hexdigest() == sha
    return rec


def open_audit():
    frozen()
    with MARK.open("x") as f:
        f.write(
            compact(
                dict(
                    experiment_id=P["experiment_id"],
                    audit_opened=True,
                    revision=git("rev-parse", "HEAD"),
                    freeze_sha256=digest(LOCK),
                )
            )
            + "\n"
        )


def require_audit():
    if not MARK.exists():
        raise RuntimeError("audit inputs closed")
    frozen()
    assert get(MARK)["freeze_sha256"] == digest(LOCK)


def fetch():
    pairs = [
        (R["base_url"] + R["index"], INDEX, R["index_sha256"]),
        (R["base_url"] + R["archive"], TAR, R["archive_sha256"]),
        (
            REF["model"] + "/resolve/" + REF["model_rev"] + "/" + REF["model_file"],
            CACHE / REF["model_file"],
            REF["model_sha256"],
        ),
    ]
    for name, sha in REF["sources"].items():
        pairs.append(
            (
                "https://raw.githubusercontent.com/zhu-xlab/DOFA/" + REF["source_rev"] + "/" + name,
                CACHE / "upstream" / name,
                sha,
            )
        )
    for url, path, sha in pairs:
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url + "?download=true", tmp)
            check(tmp, sha).replace(path)
        print(path.name, check(path, sha).stat().st_size, flush=True)


if __name__ == "__main__":
    fetch()
