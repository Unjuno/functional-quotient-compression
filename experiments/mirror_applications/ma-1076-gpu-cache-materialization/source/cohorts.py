"""Disjoint G and H, whole UTC periods. Do not parse labels until authorized."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]
P = json.loads((ROOT / "PROTOCOL.json").read_text())
SHARED = ROOT.parent / "ma-1072-zipf-private-frontier"
sys.path.insert(0, str(SHARED / "source"))
from data import ARCHIVE, Sample, stamp, parse, acquire, sha, check_disjoint
from run import init, save, environment
import data

CACHE = Path(os.environ.get("MA1076_CACHE", REPO.parent / "mirror-cache" / "ma1076"))
PANELS = P["data"]["panels"]
BUDGETS = P["training"]["hot"]
BASES = P["controls"][:7]
OPS = P["controls"][7:]
TRAIN = P["training"]
DEV = ROOT / "runs/development.json"
CHOICE = ROOT / "FREEZE.json"
AUDIT = ROOT / "runs/audit.json"
TIMES = ROOT / "runs/latencies.json"
assert P["data"]["sha256"] == data.P["source"]["sha256"]
assert not CACHE.resolve().is_relative_to(REPO)


def git(*cmd):
    return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()


def hashes():
    paths = [ROOT / "PROTOCOL.json", *(ROOT / "source" / k for k in
             ("cohorts.py", "serving.py", "trial.py", "gates.py", "speed.py"))]
    paths += [SHARED / "PROTOCOL.json", *(SHARED / "source" / k for k in
              ("data.py", "run.py", "model.py", "metrics.py", "fit.py"))]
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}


def frozen():
    f = json.loads(CHOICE.read_text())
    assert f["hashes"] == hashes() and f["development_sha256"] == sha(DEV)
    assert f["seeds"] == P["fresh"]["worlds_or_seeds"] and not f["audit_opened"]
    assert git("hash-object", "FREEZE.json") == git("rev-parse", "HEAD:./FREEZE.json")
    return f


def rules():
    prior = data.WORLDS + json.loads((SHARED / "confirmation/PROTOCOL.json").read_text())["panels"]
    prior += json.loads((ROOT.parent / "ma-1073-field-codebook-mirror/PROTOCOL.json").read_text())["source"]["panels"]
    result = {}
    for w in PANELS:
        a, b, c, d = (stamp(w[k]) for k in ("start", "dev", "audit", "end"))
        assert stamp("2004-01-01") <= a < b < c < d
        for u in prior:
            assert w["remainder"] != u["remainder"]
            assert d <= stamp(u["start"]) or a >= stamp(u["end"])
        prior.append(w)
        result[w["remainder"]] = (w["name"], (a, b, c, d))
    return result


def prepare(audit=False):
    if audit:
        frozen()
    CACHE.mkdir(parents=True, mode=0o700, exist_ok=True)
    acquire()
    cohort = rules()
    stages = ["train", "dev"] + (["audit"] if audit else [])
    paths = {(w["name"], s): CACHE / (w["name"] + "_" + s + ".npy") for w in PANELS for s in stages}
    if all(p.exists() and p.with_suffix(".sha256").is_file() and
           sha(p) == p.with_suffix(".sha256").read_text().strip() for p in paths.values()):
        return
    records = {k: [] for k in paths}
    with zipfile.ZipFile(ARCHIVE) as z, z.open("ml-32m/ratings.csv") as rows:
        assert rows.readline().strip() == b"userId,movieId,rating,timestamp"
        for line in rows:
            data_row = parse(line, cohort, audit)
            if data_row is not None:
                panel, s, value = data_row
                records[panel, s].append(value)
    for key, path in paths.items():
        x = np.array(sorted(records[key]), dtype=np.int64)
        assert x.ndim == 2 and x.shape[1] == 4 and len(x) >= 512
        if path.is_file():
            assert np.array_equal(x, np.load(path, allow_pickle=False))
        else:
            np.save(path, x, allow_pickle=False)
        path.with_suffix(".sha256").write_text(sha(path) + "\n")


def dataset(w, audit=False):
    if audit:
        frozen()
    samples, meta = [], {}
    for s, left, right in [("train", "start", "dev"), ("dev", "dev", "audit"), ("audit", "audit", "end")]:
        if s == "audit" and not audit:
            break
        path = CACHE / (w["name"] + "_" + s + ".npy")
        assert sha(path) == path.with_suffix(".sha256").read_text().strip()
        rows = np.load(path, allow_pickle=False)
        assert stamp(w[left]) <= rows[0, 0] <= rows[-1, 0] < stamp(w[right])
        assert np.all(rows[:, 1] % 12 == w["remainder"]) and np.all(np.diff(rows[:, 0]) >= 0)
        assert set(np.unique(rows[:, 3])) == {0, 1}
        sample = Sample(torch.tensor(rows[:, 1:3], dtype=torch.int32),
                        torch.tensor(rows[:, 3], dtype=torch.float32), rows[:, 0])
        samples.append(sample)
        meta[s] = dict(**sample.summary(), sha256=sha(path))
    check_disjoint(*samples)
    train, test = samples[0], samples[-1]
    keys = hot(train)
    for items in keys.values():
        selected = np.isin(test.x.numpy()[:, 1], items.numpy())
        for mask in (selected, ~selected):
            assert set(test.y.numpy()[mask]) == {0., 1.}
    return train, test, keys, meta


def hot(train):
    items, counts = np.unique(train.x.numpy()[:, 1], return_counts=True)
    assert len(items) >= max(BUDGETS)
    order = items[np.lexsort((items, -counts))]
    return {k: torch.from_numpy(np.sort(order[:k])) for k in BUDGETS}


if __name__ == "__main__":
    init()
    assert not CHOICE.exists() and not AUDIT.exists()
    prepare()
    for panel in PANELS:
        print(panel["name"], dataset(panel)[-1])
