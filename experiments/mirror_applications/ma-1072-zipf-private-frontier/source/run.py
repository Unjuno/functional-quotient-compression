"""Development first, then a committed freeze, then a separate chronological audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import scipy
import torch

from data import ROOT,CACHE,P,WORLDS,sha,load,prepare,allocations,check_disjoint
from model import BASES,SIZES,encode,decode,cost
from metrics import choose_epochs,choose,label,assess,slices,quality
from fit import base_fit,private_fit,select_rows,embed_train,predict,timed

RUNS=ROOT/"runs"
BASE_DEV=RUNS/"base_development.json"
DEV=RUNS/"development.json"
FREEZE=ROOT/"FRESH_FREEZE.json"
AUDIT=RUNS/"audit.json"
BASE_FILES=["PROTOCOL.json","source/data.py","source/model.py","source/fit.py","source/metrics.py"]
FILES=BASE_FILES+["source/run.py"]


def init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def environment():
    return dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,
                scipy=scipy.__version__,threads=torch.get_num_threads(),
                cpu=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                         if "model name" in s))


def save(path,obj):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n")


def hashes(files):
    return {k:sha(ROOT/k) for k in files}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def develop_bases():
    assert not any(p.exists() for p in (BASE_DEV,DEV,FREEZE,AUDIT))
    prepare()
    directory=CACHE/"checkpoints"
    directory.mkdir(mode=0o700,exist_ok=True)
    rows=[]
    for w in WORLDS:
        train,dev=load(w,"train"),load(w,"dev")
        check_disjoint(train,dev)
        for seed in P["development"]["seeds"]:
            for method in BASES:
                checks={}
                def checkpoint(epoch,m):
                    blob=encode(m)
                    path=directory/f"{w['name']}_{seed}_{method}_{epoch}.bin"
                    path.write_bytes(blob)
                    assert encode(decode(blob))==blob
                    checks[str(epoch)]=dict(sha256=sha(path),bytes=len(blob))
                epochs=0 if method=="prior" else max(P["training"]["base_epochs"])
                m,info=base_fit(method,seed,train,epochs,dev,checkpoint)
                print(w["name"],seed,method,round(info["train_s"],2),flush=True)
                rows.append(dict(panel=w["name"],seed=seed,method=method,payloads=checks,**info))
    doc=dict(experiment_id=P["experiment_id"],environment=environment(),hashes=hashes(BASE_FILES),
             audit_opened=False,records=rows,selection=choose_epochs(rows))
    save(BASE_DEV,doc)
    print("locked by baseline dev loss",doc["selection"],flush=True)

def check_freeze():
    lock=json.loads(FREEZE.read_text())
    assert lock["hashes"]==hashes(FILES)
    assert lock["base_dev"]==sha(BASE_DEV) and lock["dev"]==sha(DEV)
    assert lock["epochs"]==choose_epochs(json.loads(BASE_DEV.read_text())["records"])
    assert lock["selection"]==choose(json.loads(DEV.read_text())["records"])
    assert lock["seeds"]==P["fresh"]["seeds"]
    return lock


def freeze():
    assert not FREEZE.exists() and not AUDIT.exists()
    bases,dev=[json.loads(p.read_text()) for p in (BASE_DEV,DEV)]
    assert not bases["audit_opened"] and not dev["audit_opened"]
    assert bases["hashes"]==hashes(BASE_FILES) and bases["selection"]==choose_epochs(bases["records"])
    assert dev["hashes"]==hashes(FILES) and dev["selection"]==choose(dev["records"])
    assert dev["epochs"]==bases["selection"]
    for k in FILES+["runs/base_development.json","runs/development.json"]:
        assert git("rev-parse","HEAD:./"+k)==git("hash-object",k)
    save(FREEZE,dict(experiment_id=P["experiment_id"],source_commit=git("rev-parse","HEAD"),
         hashes=hashes(FILES),base_dev=sha(BASE_DEV),dev=sha(DEV),selection=dev["selection"],
         epochs=bases["selection"],seeds=P["fresh"]["seeds"],environment=environment(),audit_opened=False))


def dev_model(w,seed,method,info):
    e=info["selection"][method]
    r=next(a for a in info["records"] if a["panel"]==w["name"] and a["seed"]==seed and a["method"]==method)
    path=CACHE/"checkpoints"/f"{w['name']}_{seed}_{method}_{e}.bin"
    assert sha(path)==r["payloads"][str(e)]["sha256"]
    h=r["hist"][str(e)]
    return decode(path.read_bytes()),dict(epochs=e,train_s=h["seconds"],updates=h["updates"],examples=h["examples"])


def measure(model,name,seed,sample,masks,directory,train_info,stage,extra):
    start=time.perf_counter()
    raw=encode(model)
    m=decode(raw)
    pred=predict(m,sample)
    assert torch.isfinite(pred).all()
    assert torch.equal(model(sample.x[:512]),m(sample.x[:512]))
    elapsed=time.perf_counter()-start
    metrics=quality(sample,pred,masks,getattr(m,"keys",None) if m.method in SIZES else None)
    latency=timed(m,sample,seed)
    record=dict(name=name,method=m.method,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                logit_sha256=hashlib.sha256(pred.numpy().astype("<f4",copy=False).tobytes()).hexdigest(),
                eval_with_codec_s=elapsed,metrics=metrics,latency=latency,cost=cost(m.method),
                base=train_info,private=extra,stage=stage)
    if directory is not None:
        path=directory/(name+".bin")
        path.write_bytes(raw)
        assert sha(path)==record["sha256"]
    return record


def conditions(train,w):
    order,duration=allocations(train,w)
    keys=list(order)
    assert len(keys)==len(P["budgets"])*len(P["allocators"])
    return order,duration


def rotate(values,index):
    j=index%len(values)
    return values[j:]+values[:j]


def trial(w,seed,train,sample,development,config):
    phase="dev" if development else "audit"
    out=None if development else CACHE/"paid"/f"{w['name']}_{seed}"
    if out is not None:
        out.mkdir(parents=True,mode=0o700,exist_ok=False)
    masks=slices(train,sample)
    assert masks["tail"].any() and masks["head"].any()
    rows=[]
    for method in rotate(list(BASES),seed):
        if development:
            model,c=dev_model(w,seed,method,config)
        else:
            model,c=base_fit(method,seed,train,config["epochs"][method])
            c.pop("hist")
        r=measure(model,method,seed,sample,masks,out,c,phase,None)
        if method=="dhe":
            shared,fit_info=model,c
        rows.append(dict(panel=w["name"],seed=seed,allocation=None,budget=0,**r))
    print(phase,w["name"],seed,"bases",flush=True)
    start=time.perf_counter()
    embeddings=embed_train(shared,train)
    time_embed=time.perf_counter()-start
    selections,time_rank=conditions(train,w)
    for j,((alloc,budget),keys) in enumerate(rotate(list(selections.items()),seed)):
        start=time.perf_counter()
        ids=select_rows(train,keys)
        index_time=time.perf_counter()-start
        for op in rotate(list(SIZES),seed+j):
            name=label(op,alloc,budget)
            m,extra=private_fit(shared,op,keys,train,embeddings,ids,seed)
            extra.update(embedding_s=time_embed,rank_s=time_rank,index_s=index_time)
            r=measure(m,name,seed,sample,masks,out,fit_info,phase,extra)
            rows.append(dict(panel=w["name"],seed=seed,allocation=alloc,budget=budget,**r))
        if (j+1)%3==0:
            print(phase,w["name"],seed,len(rows),"fits recorded",flush=True)
    assert len(rows)==len(BASES)+len(selections)*len(SIZES)
    return rows


def evaluate(development):
    assert not AUDIT.exists()
    if development:
        assert not DEV.exists() and not FREEZE.exists()
        cfg=json.loads(BASE_DEV.read_text())
        assert cfg["hashes"]==hashes(BASE_FILES) and cfg["selection"]==choose_epochs(cfg["records"])
        seeds=P["development"]["seeds"]
        phase="dev"
    else:
        cfg=check_freeze()
        assert git("rev-parse","HEAD:./FRESH_FREEZE.json")==git("hash-object","FRESH_FREEZE.json")
        seeds=cfg["seeds"]
        phase="audit"
    prepare(fresh=not development)
    records,parts=[],{}
    for w in WORLDS:
        train=load(w,"train")
        dev=load(w,"dev")
        test=dev if development else load(w,"audit")
        check_disjoint(*([train,dev] if development else [train,dev,test]))
        parts[w["name"]]=dict(train=train.summary(),dev=dev.summary())
        if not development:
            parts[w["name"]]["audit"]=test.summary()
        for seed in seeds:
            rows=trial(w,seed,train,test,development,cfg)
            records+=rows
            save(CACHE/f"{phase}_{w['name']}_{seed}.json",dict(records=rows,hashes=hashes(FILES)))
    result=dict(experiment_id=P["experiment_id"],audit_opened=not development,
                hashes=hashes(FILES),environment=environment(),parts=parts,records=records)
    if development:
        result.update(epochs=cfg["selection"],selection=choose(records))
        print(result["selection"],flush=True)
        save(DEV,result)
    else:
        result.update(freeze_sha256=sha(FREEZE),epochs=cfg["epochs"],selection=cfg["selection"],
                      assessment=assess(records,cfg["selection"]))
        print(result["assessment"]["decision"],flush=True)
        save(AUDIT,result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("bases","dev","freeze","audit"))
    init()
    {"bases":develop_bases,"dev":lambda:evaluate(True),"freeze":freeze,"audit":lambda:evaluate(False)}[
        p.parse_args().phase]()
