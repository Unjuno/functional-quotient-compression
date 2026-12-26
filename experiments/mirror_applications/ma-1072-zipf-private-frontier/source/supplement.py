"""Descriptive support and exact replacement re-encoding, excluded from model selection."""
import hashlib
import json
import time

import numpy as np
import torch

from data import CACHE,WORLDS,load,prospective,stamp,sha
from model import Private,decode,encode,transformed
from fit import predict
from metrics import group,label,slices
import run


@torch.no_grad()
def reencode(m):
    assert m.method in ("rotate","rotate_res")
    direct=Private(m.base,"replace",m.keys)
    vector=m.base.decoder(m.keys+400000)
    direct.code.copy_(transformed(vector,m.code,m.method))
    return encode(direct.eval())


@torch.inference_mode()
def interleave(original,direct,test,seed):
    x=test.x[(torch.arange(512)+seed*127)%len(test)]
    methods={"original":original,"replacement":direct}
    wall={m:[] for m in methods}
    for j in range(40):
        order=list(methods) if j%2==0 else list(reversed(methods))
        for name in order:
            t=time.perf_counter_ns()
            methods[name](x)
            ms=(time.perf_counter_ns()-t)*1.e-6
            if j>=8:
                wall[name].append(ms)
    return {m:dict(qps=float(512000/np.mean(v)),p95_ms=float(np.quantile(v,.95))) for m,v in wall.items()}


def selection_support(train,test,world):
    boundary=stamp(world["utility"])
    utility=prospective(train,boundary)
    before=train.x.numpy()[train.time<boundary,1]
    after=train.x.numpy()[train.time>=boundary,1]
    masks=slices(train,test)
    selected,_=run.conditions(train,world)
    rows=[]
    for (name,k),keys in sorted(selected.items()):
        ids=keys.numpy()
        both=np.isin(ids,before)&np.isin(ids,after)
        scores=utility[ids]
        assert np.all(scores[~both]==0)
        hit=np.isin(test.x.numpy()[:,1],ids)
        row=dict(allocation=name,budget=k,supported=int(both.sum()),
                 positive=int((scores>0).sum()),zero=int((scores==0).sum()),negative=int((scores<0).sum()),
                 served={key:int((hit & mask).sum()) for key,mask in masks.items()},
                 seen_later=int(len(np.unique(test.x.numpy()[hit,1]))))
        assert row["positive"]+row["negative"]+row["zero"]==k
        rows.append(row)
    return rows


def evaluate():
    f=run.check_freeze()
    data=json.loads(run.AUDIT.read_text())
    index=group(data["records"])
    _,a,b=f["selection"]["name"].split(".")
    panels={}
    for w in WORLDS:
        panel=w["name"]
        train,test=load(w,"train"),load(w,"audit")
        support=selection_support(train,test,w)
        records=[]
        for seed in f["seeds"]:
            for op in ("rotate","rotate_res"):
                name=label(op,a,b)
                path=CACHE/"paid"/f"{panel}_{seed}"/(name+".bin")
                row=index[panel,seed][name]
                assert sha(path)==row["sha256"]
                m=decode(path.read_bytes())
                new=reencode(m)
                n=decode(new)
                assert len(new)==index[panel,seed][label("replace",a,b)]["bytes"]
                target=predict(m,test)
                assert hashlib.sha256(target.numpy().astype("<f4",copy=False).tobytes()).hexdigest()==row["logit_sha256"]
                diff=float((target-predict(n,test)).abs().max())
                records.append(dict(name=name,seed=seed,source_bytes=row["bytes"],
                    replacement_bytes=len(new),replacement_sha256=hashlib.sha256(new).hexdigest(),
                    max_abs_delta=diff,passed=diff<1.e-5,timing=interleave(m,n,test,seed)))
        panels[panel]=dict(support=support,folds=records)
        print(panel,"worst error",max(r["max_abs_delta"] for r in records),flush=True)
    run.save(run.RUNS/"supplement.json",dict(primary_unchanged=True,audit_sha256=sha(run.AUDIT),
             plan_sha256=sha(run.ROOT/"SUPPLEMENT.md"),selected=f["selection"]["name"],panels=panels))


if __name__=="__main__":
    run.init()
    evaluate()
