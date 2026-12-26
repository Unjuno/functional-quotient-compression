"""Read only the authorized phases of the hash-pinned MovieLens release."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT/"PROTOCOL.json").read_text())
CACHE = Path(os.environ.get("MA1072_CACHE", ROOT.parents[3]/"mirror-cache"/"ma1072"))
ARCHIVE = Path(os.environ.get("ML32_ARCHIVE", ROOT.parents[3]/"mirror-cache"/"ml32"/"ml-32m.zip"))
WORLDS = P["source"]["worlds"]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def stamp(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def check_paths():
    for path in [CACHE,ARCHIVE]:
        if path.resolve().is_relative_to(ROOT.parents[2]):
            raise ValueError("keep data outside Git")
    CACHE.mkdir(mode=0o700,parents=True,exist_ok=True)


def acquire():
    check_paths()
    source = P["source"]
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        part = ARCHIVE.with_suffix(".part")
        with urllib.request.urlopen(source["url"],timeout=180) as response, part.open("wb") as out:
            shutil.copyfileobj(response,out)
        assert sha(part)==source["sha256"]
        part.rename(ARCHIVE)
    assert ARCHIVE.stat().st_size == source["bytes"] and sha(ARCHIVE) == source["sha256"]


def allowed(stamp, bounds, fresh):
    start,dev,audit,end = bounds
    if start<=stamp<dev:
        return "train"
    if dev<=stamp<audit:
        return "dev"
    if fresh and audit<=stamp<end:
        return "audit"
    return None


def parse(line, rules, fresh):
    u, i, raw, ts = line.split(b",")
    user = int(u)
    rule = rules.get(user%12)
    if rule is None:
        return None
    name,bounds = rule
    t = int(ts)
    phase = allowed(t,bounds,fresh)
    if phase is None:
        return None
    # Only here may an outcome be converted.
    item = int(i)
    assert 0<item<400000 and 0<user<400000
    return name,phase,(t,user,item,int(float(raw)>=4))


def prepare(*, fresh=False):
    if fresh:
        from run import check_freeze
        check_freeze()
    acquire()
    expected = [(w["name"],s) for w in WORLDS for s in (("train","dev","audit") if fresh else ("train","dev"))]
    paths = {(n,s):CACHE/f"{n}_{s}.npy" for n,s in expected}
    if all(p.exists() and p.with_suffix(".sha256").is_file() and
           sha(p)==p.with_suffix(".sha256").read_text().strip() for p in paths.values()):
        return
    rules = {w["remainder"]:(w["name"],tuple(stamp(w[k]) for k in ("start","dev","audit","end")))
             for w in WORLDS}
    parts = {k:[] for k in paths}
    with zipfile.ZipFile(ARCHIVE) as z, z.open("ml-32m/ratings.csv") as stream:
        assert stream.readline().strip()==b"userId,movieId,rating,timestamp"
        for line in stream:
            result = parse(line, rules, fresh)
            if result is not None:
                name,phase,row = result
                parts[name,phase].append(row)
    for key,path in paths.items():
        a = np.asarray(sorted(parts[key]),dtype=np.int64)
        assert a.ndim==2 and a.shape[1]==4
        if path.exists():
            assert np.array_equal(a,np.load(path,allow_pickle=False))
        else:
            np.save(path,a,allow_pickle=False)
        path.with_suffix(".sha256").write_text(sha(path)+"\n")


@dataclass
class Sample:
    x: torch.Tensor
    y: torch.Tensor
    time: np.ndarray

    def __len__(self):
        return len(self.x)

    def summary(self):
        return dict(rows=len(self),positives=int(self.y.sum()),users=len(torch.unique(self.x[:,0])),
                    movies=len(torch.unique(self.x[:,1])),first=int(self.time[0]),last=int(self.time[-1]))


def load(w,part):
    if part=="audit":
        from run import check_freeze
        check_freeze()
    path=CACHE/f"{w['name']}_{part}.npy"
    assert sha(path)==path.with_suffix(".sha256").read_text().strip()
    a=np.load(path,allow_pickle=False)
    start,end={"train":("start","dev"),"dev":("dev","audit"),"audit":("audit","end")}[part]
    assert stamp(w[start])<=a[:,0].min()<=a[:,0].max()<stamp(w[end])
    assert (np.diff(a[:,0])>=0).all() and (a[:,1]%12==w["remainder"]).all()
    return Sample(torch.tensor(a[:,1:3],dtype=torch.int32),torch.tensor(a[:,3],dtype=torch.float32),a[:,0])


def keys(rows):
    x=rows.x.numpy().astype(np.int64)
    return x[:,0]*400000+x[:,1]


def check_disjoint(*samples):
    pair_ids=np.concatenate([keys(s) for s in samples])
    assert len(np.unique(pair_ids))==len(pair_ids)
    for left,right in zip(samples,samples[1:]):
        assert left.time.max()<right.time.min()


def counts(train):
    return np.bincount(train.x[:,1].numpy(),minlength=400000)


def prior(rows):
    y = rows.y.numpy().astype(float)
    n = counts(rows)
    pos = np.bincount(rows.x[:,1].numpy(),weights=y,minlength=len(n))
    rate = y.mean()
    p = (pos + 12*rate)/(n + 12)
    p[n==0]=rate
    return np.log(p/(1-p)), float(np.log(rate/(1-rate)))


def prospective(train,cutoff):
    k = int(np.searchsorted(train.time,cutoff))
    assert 0<k<len(train)
    model,global_score = prior(Sample(train.x[:k],train.y[:k],train.time[:k]))
    ids = train.x[k:,1].numpy()
    signs = 1-2*train.y[k:].numpy().astype(float)
    gain = np.logaddexp(0,signs*global_score)-np.logaddexp(0,signs*model[ids])
    return np.bincount(ids,weights=gain,minlength=400000)


def allocations(train,w):
    start=time.perf_counter()
    n=counts(train)
    ids=np.flatnonzero(n)
    score=prospective(train,stamp(w["utility"]))
    order=np.lexsort((ids,-n[ids],-score[ids]))
    utility=ids[order]
    ranked={"frequency":ids[np.lexsort((ids,-n[ids]))],"utility":utility,
            "random":np.random.Generator(np.random.PCG64(107288)).permutation(ids)}
    for cutoff in (1,5,20):
        ranked["tail"+str(cutoff)] = utility[n[utility]<=cutoff]
    assert set(ranked)==set(P["allocators"])
    result={}
    for name, ranking in ranked.items():
        for budget in P["budgets"]:
            assert len(ranking)>=budget
            selected=np.sort(ranking[:budget]).astype(np.int32)
            assert len(np.unique(selected))==budget
            result[name,budget]=torch.from_numpy(selected)
    return result,time.perf_counter()-start


if __name__=="__main__":
    prepare()
    for w in WORLDS:
        train,dev = load(w,"train"),load(w,"dev")
        check_disjoint(train,dev)
        allocations(train,w)
        print(w["name"],train.summary(),dev.summary())
