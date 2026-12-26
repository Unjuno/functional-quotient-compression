"""AM-01 has a separate freeze and separate precomputed artifact tree."""

import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import urllib.request

from settings import (
    HERE,
    RUN as PARENT,
    DEST,
    CACHE,
    INDEX,
    SENSORS as SENSORS,
    check,
    digest,
    get,
    dump as dump,
    read as read,
    write,
    compact,
    versions,
    setup as init,
)

HOME = Path(__file__).resolve().parents[1]
SPEC = get(HOME / "PROTOCOL.json")
D = SPEC["data"]
RAW = CACHE / "acg" / "chesapeake"
WORK = DEST / "chesapeake"
LOG = HOME / "runs"
NAMES = SPEC["controls"]
SEEDS = SPEC["fresh"]["worlds_or_seeds"]
OPEN = LOG / "OPEN.json"
FREEZE = HOME / "FREEZE.json"
UP = get(PARENT / "DEVELOPMENT.json")
MODELS = UP["models"]


def setup():
    init()
    WORK.mkdir(exist_ok=True)
    LOG.mkdir(exist_ok=True)


def fetch():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, sha in D["hashes"].items():
        path = RAW / name
        if not path.exists():
            part = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(D["base_url"] + name + "?download=true", part)
            check(part, sha).replace(path)
        print(name, check(path, sha).stat().st_size, flush=True)


def split():
    with check(RAW / "index.csv", D["hashes"]["index.csv"]).open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 630 and len({r["tile"] for r in rows}) == 630
    assert all(r["task"] == "chesapeake_lc" for r in rows)
    with check(INDEX, get(HERE / "PROTOCOL.json")["references"]["index_sha256"]).open() as src:
        old = list(csv.DictReader(src))
    for key in ["scene", "tile"]:
        assert not set(r[key] for r in old).intersection(r[key] for r in rows)
    order = sorted(
        {r["scene"] for r in rows}, key=lambda s: sha256(("MA1080AM01:" + s).encode()).digest()
    )
    assert len(order) == 20
    parts = {}
    for name, scenes in [("train", order[:10]), ("unused", order[10:12]), ("audit", order[12:])]:
        parts[name] = sorted((r["tile"], r["scene"], r["shard"]) for r in rows if r["scene"] in scenes)
    assert list(map(len, parts.values())) == [311, 126, 193]
    return parts


def git(*args):
    return subprocess.check_output(["git", "-C", str(HOME), *args], text=True).strip()


def manifest():
    from settings import frozen

    frozen()
    files = [
        HOME / "PROTOCOL.json",
        LOG / "FIT.json",
        PARENT / "DEVELOPMENT.json",
        HERE / "FREEZE.json",
        *HOME.glob("source/*.py"),
        *HOME.glob("tests/*.py"),
    ]
    return {str(p.relative_to(HERE)): digest(p) for p in sorted(files)}


def freeze():
    if FREEZE.exists() or OPEN.exists():
        raise RuntimeError("study locked")
    if git("status", "--porcelain", "--", "PROTOCOL.json", "runs/FIT.json", "source", "tests"):
        raise RuntimeError("uncommitted preparation")
    assert get(LOG / "FIT.json")["opened"] is False
    write(
        FREEZE,
        dict(
            experiment_id=SPEC["experiment_id"],
            amendment=SPEC["amendment"],
            hashes=manifest(),
            revision=git("rev-parse", "HEAD"),
            opened=False,
            environment=versions(),
        ),
    )


def validate():
    rec = get(FREEZE)
    assert rec["hashes"] == manifest()
    prefix = "experiments/mirror_applications/" + HERE.name + "/"
    assert git("show", "HEAD:" + prefix + HOME.name + "/FREEZE.json") == FREEZE.read_text().strip()
    for name, sha in rec["hashes"].items():
        raw = subprocess.check_output(
            ["git", "-C", str(HOME), "show", rec["revision"] + ":" + prefix + name]
        )
        assert sha256(raw).hexdigest() == sha


def open_audit():
    validate()
    with OPEN.open("x") as f:
        f.write(
            compact(
                dict(
                    experiment_id=SPEC["experiment_id"],
                    amendment=SPEC["amendment"],
                    opened=True,
                    freeze=digest(FREEZE),
                    revision=git("rev-parse", "HEAD"),
                )
            )
            + "\n"
        )


def require_audit():
    if not OPEN.exists():
        raise RuntimeError("Chesapeake audit closed")
    validate()
    assert get(OPEN)["freeze"] == digest(FREEZE)


if __name__ == "__main__":
    fetch()
