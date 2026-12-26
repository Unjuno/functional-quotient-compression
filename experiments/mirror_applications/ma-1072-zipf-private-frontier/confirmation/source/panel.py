"""AM-03 data guard. No prior panel is reused as a training or test event."""
import hashlib
import json
import subprocess
import zipfile

import numpy as np
import torch

from fallback import ROOT,SHARED,CACHE,P
import data
from data import stamp,sha,Sample,check_disjoint
import run

FREEZE=ROOT/"FREEZE.json"
AUDIT=ROOT/"runs"/"audit.json"
DIR=CACHE/"confirmation"


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def fingerprints():
    files=["PROTOCOL.json","source/fallback.py","source/panel.py","source/trial.py"]
    return {f:sha(ROOT/f) for f in files}


def check():
    main=run.check_freeze()
    frozen=json.loads(FREEZE.read_text())
    assert main["source_commit"]==P["source_commit"]
    assert frozen["parent_sha256"]==sha(run.FREEZE)
    assert frozen["files"]==fingerprints()
    assert frozen["seeds"]==P["fresh"]["seeds"]
    return frozen


def freeze():
    assert not FREEZE.exists() and not AUDIT.exists()
    assert not DIR.exists()
    main=run.check_freeze()
    assert main["selection"]["name"]=="rotate.tail5.2048"
    for name in fingerprints():
        assert git("hash-object",name)==git("rev-parse","HEAD:./"+name)
    run.save(FREEZE,dict(experiment_id="MA-1072",amendment="AM-03",files=fingerprints(),
             parent_sha256=sha(run.FREEZE),seeds=P["fresh"]["seeds"],
             source_commit=git("rev-parse","HEAD"),env=run.environment(),panels_opened=False))


def classify(line,windows):
    u,i,r,t=line.split(b",")
    user=int(u)
    w=windows.get(user%12)
    if w is None:
        return None
    panel,start,middle,late,end=w
    ts=int(t)
    if start<=ts<middle:
        part="train"
    elif late<=ts<end:
        part="audit"
    else:
        return None
    return (panel,part),(ts,user,int(i),int(float(r)>=4))


def prepare():
    check()
    assert git("rev-parse","HEAD:./FREEZE.json")==git("hash-object","FREEZE.json")
    data.acquire()
    DIR.mkdir(mode=0o700,exist_ok=True)
    windows={w["remainder"]:(w["name"],*(stamp(w[k]) for k in ("start","dev","audit","end")))
             for w in P["panels"]}
    assert len(windows)==2
    for w in data.WORLDS:
        assert w["remainder"] not in windows
        for _,start,_,_,end in windows.values():
            assert end<=stamp(w["start"]) or start>=stamp(w["end"])
    pieces={(w["name"],s):[] for w in P["panels"] for s in ("train","audit")}
    with zipfile.ZipFile(data.ARCHIVE) as z,z.open("ml-32m/ratings.csv") as stream:
        assert stream.readline().strip()==b"userId,movieId,rating,timestamp"
        for line in stream:
            result=classify(line,windows)
            if result is not None:
                key,row=result
                pieces[key].append(row)
    for (name,part),rows in pieces.items():
        path=DIR/f"{name}_{part}.npy"
        array=np.asarray(sorted(rows),dtype=np.int64)
        assert array.ndim==2 and array.shape[1]==4
        if path.exists():
            assert np.array_equal(array,np.load(path,allow_pickle=False))
        else:
            np.save(path,array,allow_pickle=False)


def load(w,part):
    check()
    assert part in ("train","audit")
    arr=np.load(DIR/f"{w['name']}_{part}.npy",allow_pickle=False)
    first,last=("start","dev") if part=="train" else ("audit","end")
    assert stamp(w[first])<=arr[:,0].min()<=arr[:,0].max()<stamp(w[last])
    assert (arr[:,1]%12==w["remainder"]).all() and (np.diff(arr[:,0])>=0).all()
    assert (arr[:,1:3]>0).all() and (arr[:,1:3]<400000).all()
    return Sample(torch.tensor(arr[:,1:3],dtype=torch.int32),torch.tensor(arr[:,3],dtype=torch.float32),arr[:,0])


def selected(train,w):
    n=data.counts(train)
    ids=np.flatnonzero((n>=1)&(n<=5))
    scores=data.prospective(train,stamp(w["utility"]))
    rank=ids[np.lexsort((ids,-n[ids],-scores[ids]))]
    assert len(rank)>=2048
    return torch.tensor(np.sort(rank[:2048]),dtype=torch.int32)


def validate(train,test):
    check_disjoint(train,test)
    assert len(torch.unique(test.y))==2
    assert 0<int(np.isin(test.x[:,0].numpy(),train.x[:,0].numpy()).sum())<len(test)
