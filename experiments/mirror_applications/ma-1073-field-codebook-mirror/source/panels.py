"""MovieLens 32M guards and experiment constants. ML-1M data are never read."""
from pathlib import Path
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT/"PROTOCOL.json").read_text())
SHARED = ROOT.parent/"ma-1072-zipf-private-frontier"
sys.path.insert(0,str(SHARED/"source"))
from data import ARCHIVE,Sample,sha,stamp,acquire,check_disjoint
import data
from run import save,environment,init

CACHE = Path(os.environ.get("MA1073_CACHE",ROOT.parents[3]/"mirror-cache"/"ma1073"))
DEV = ROOT/"runs/development.json"
AUDIT = ROOT/"runs/audit.json"
FREEZE = ROOT/"FREEZE.json"
PANELS = P["source"]["panels"]
ARCH = P["architecture"]
BASES = tuple(ARCH["controls"])
NAMES = BASES+tuple(".".join((layout,budget,op)) for layout in ARCH["layouts"]
                    for budget in ARCH["budgets"] for op in ARCH["heads"])
assert len(NAMES)==len(set(NAMES))==37
assert P["source"]["sha256"]==data.P["source"]["sha256"]


def git(*args):
    return subprocess.check_output(["git",*args],text=True,cwd=ROOT).strip()


def hashes():
    local = ["PROTOCOL.json","source/panels.py","source/tables.py","source/scoring.py","source/study.py"]
    prior = ["PROTOCOL.json","source/data.py","source/model.py","source/fit.py","source/metrics.py","source/run.py"]
    return {**{k:sha(ROOT/k) for k in local},**{"../"+SHARED.name+"/"+k:sha(SHARED/k) for k in prior}}


def frozen():
    f = json.loads(FREEZE.read_text())
    assert f["files"]==hashes() and f["development_sha256"]==sha(DEV)
    assert f["seeds"]==P["fresh"]["worlds_or_seeds"] and not f["audit_opened"]
    assert set(f["epochs"])==set(NAMES) and f["selection"] in NAMES
    assert git("rev-parse","HEAD:./FREEZE.json")==git("hash-object","FREEZE.json")
    return f


def windows():
    old = data.WORLDS+json.loads((SHARED/"confirmation/PROTOCOL.json").read_text())["panels"]
    rules = {}
    for w in PANELS:
        a,b,c,d = [stamp(w[k]) for k in ("start","dev","audit","end")]
        assert stamp("2004-01-01")<=a<b<c<d
        assert w["remainder"] not in rules
        for prev in old:
            assert w["remainder"]!=prev["remainder"]
            assert d<=stamp(prev["start"]) or stamp(prev["end"])<=a
        rules[w["remainder"]] = (w["name"],(a,b,c,d))
        old.append(w)
    return rules


def prepare(audit=False):
    if audit:
        frozen()
    assert not CACHE.resolve().is_relative_to(ROOT.parents[2])
    CACHE.mkdir(exist_ok=True,mode=0o700,parents=True)
    acquire()
    rules = windows()
    parts = ("train","dev","audit") if audit else ("train","dev")
    paths = {(w["name"],s):CACHE/(w["name"]+"_"+s+".npy") for w in PANELS for s in parts}
    if all(p.exists() and p.with_suffix(".sha256").exists() and
           sha(p)==p.with_suffix(".sha256").read_text().strip() for p in paths.values()):
        return
    buckets = {k:[] for k in paths}
    with zipfile.ZipFile(ARCHIVE) as z,z.open("ml-32m/ratings.csv") as handle:
        assert handle.readline().strip()==b"userId,movieId,rating,timestamp"
        for line in handle:
            record = data.parse(line,rules,audit)
            if record is None:
                continue
            name,s,row = record
            buckets[name,s].append(row)
    for k,rows in buckets.items():
        a = np.asarray(sorted(rows),dtype=np.int64)
        assert a.ndim==2 and a.shape[1]==4 and len(a)>500
        path = paths[k]
        if path.exists():
            assert np.array_equal(np.load(path,allow_pickle=False),a)
        else:
            np.save(path,a,allow_pickle=False)
        path.with_suffix(".sha256").write_text(sha(path)+"\n")


def load(w,s):
    if s=="audit":
        frozen()
    first,last = {"train":("start","dev"),"dev":("dev","audit"),"audit":("audit","end")}[s]
    path = CACHE/(w["name"]+"_"+s+".npy")
    assert sha(path)==path.with_suffix(".sha256").read_text().strip()
    a = np.load(path,allow_pickle=False)
    assert stamp(w[first])<=a[:,0].min()<=a[:,0].max()<stamp(w[last])
    assert np.all(np.diff(a[:,0])>=0) and np.all(a[:,1]%12==w["remainder"])
    assert np.all((a[:,1:3]>0)&(a[:,1:3]<400000)) and set(np.unique(a[:,3]))=={0,1}
    return Sample(torch.tensor(a[:,1:3],dtype=torch.int32),torch.tensor(a[:,3],dtype=torch.float32),a[:,0])


def dataset(w,stage):
    parts = ("train","dev","audit") if stage=="audit" else ("train","dev")
    sets = [load(w,s) for s in parts]
    check_disjoint(*sets)
    meta = {s:dict(**sample.summary(),sha256=sha(CACHE/(w["name"]+"_"+s+".npy"))) for s,sample in zip(parts,sets)}
    return sets[0],sets[-1],meta


if __name__=="__main__":
    init()
    assert not FREEZE.exists() and not AUDIT.exists()
    prepare()
    for w in PANELS:
        print(w["name"],dataset(w,"dev")[2])
