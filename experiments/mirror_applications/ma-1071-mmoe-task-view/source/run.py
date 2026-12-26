"""Reproducible phases for MA-1071. Do not open hidden targets without a committed freeze."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import sklearn
import torch
from torch.nn import functional as F

from data import P, ROOT, CACHE, sha, read
from model import Restaurant, PRIMARY, UPPER, METHODS, encode, decode, cost
from metrics import quality, choose, assess, bootstrap, held_losses

RUNS = ROOT / "runs"
DEV, AUDIT = RUNS/"development.json", RUNS/"audit.json"
FREEZE = ROOT/"FRESH_FREEZE.json"
FILES = ["PROTOCOL.json", "source/data.py", "source/model.py", "source/metrics.py", "source/run.py"]
BATCH = P["training"]["batch"]


def init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def env():
    return dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,
                torch=torch.__version__,cpu=next(x.split(":",1)[1].strip()
                      for x in Path("/proc/cpuinfo").read_text().splitlines() if "model name" in x),
                threads=torch.get_num_threads())


def save(path,doc):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+"\n")


def hashes():
    return {k:sha(ROOT/k) for k in FILES}


def git(*args):
    return subprocess.check_output(["git", *args],cwd=ROOT,text=True).strip()


def check_freeze():
    frozen = json.loads(FREEZE.read_text())
    assert frozen["hashes"] == hashes() and frozen["development"] == sha(DEV)
    assert frozen["seeds"] == P["fresh"]["seeds"]
    assert frozen["epoch"] == choose(json.loads(DEV.read_text())["records"])
    return frozen


def check_separation(train,dev,test=None):
    groups = [train,dev] if test is None else [train,dev,test]
    pairs = [set(map(tuple,part.x[:,:2].tolist())) for part in groups]
    assert sum(map(len,pairs)) == len(set.union(*pairs)) == sum(map(len,groups))
    assert all(torch.equal(p.items,train.items) for p in groups)
    for split in [train,dev]:
        assert torch.equal(split.y<0, split.r[:,None] == torch.arange(3))
        assert len(split.summary()["cells"])==6
    assert all(0<d["positives"]<d["n"] for d in train.summary()["cells"].values())
    if test is not None:
        assert (test.y>=0).all() and len(test.summary()["cells"])==9


def fit(method, seed, train, epochs, dev=None):
    assert (train.y>=0).all().item() == (method in UPPER)
    torch.manual_seed(seed)
    m = Restaurant(method,train.items)
    optimizer = torch.optim.Adam(m.parameters(), lr=P["training"]["lr"])
    history = {}
    updates, wall = 0,0.
    for epoch in range(1,epochs+1):
        m.train()
        start = time.perf_counter()
        order = torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+1009*epoch))
        for idx in order.split(BATCH):
            y = train.y[idx]
            mask = y >= 0
            optimizer.zero_grad(set_to_none=True)
            z = m(train.x[idx])
            loss = F.binary_cross_entropy_with_logits(z[mask],y[mask])
            loss.backward()
            optimizer.step()
            updates += 1
        wall += time.perf_counter()-start
        if dev is not None and epoch in P["development"]["epochs"]:
            with torch.no_grad():
                history[str(epoch)] = quality(dev,m.eval()(dev.x))
    return m.eval(), dict(history=history, epochs=epochs,fit_s=wall,updates=updates,
                          examples=len(train)*epochs,labels=int((train.y>=0).sum())*epochs)


@torch.inference_mode()
def timed(m,x):
    fixed = x[torch.arange(256)%len(x)]
    durations = []
    for j in range(120):
        start = time.perf_counter_ns()
        m(fixed)
        elapsed = time.perf_counter_ns() - start
        if j>=20:
            durations.append(elapsed/1.e6)
    return dict(batch=256,qps=float(256000/np.mean(durations)),p50_ms=float(np.median(durations)),
                p95_ms=float(np.quantile(durations,.95)),repeats=100)


def dev_run():
    assert not DEV.exists() and not FREEZE.exists() and not AUDIT.exists()
    train,dev = read("train"),read("dev")
    check_separation(train,dev)
    records = []
    for seed in P["development"]["seeds"]:
        for method in PRIMARY:
            m,a = fit(method,seed,train,max(P["development"]["epochs"]),dev=dev)
            raw = encode(m)
            assert torch.equal(m(dev.x),decode(raw)(dev.x))
            records.append(dict(seed=seed,method=method,bytes=len(raw),
                                final_sha256=hashlib.sha256(raw).hexdigest(),**a))
        print("development seed",seed,flush=True)
    e = choose(records)
    result = dict(experiment_id=P["experiment_id"],audit_opened=False,held_labels_opened=False,
                  env=env(),train=train.summary(),dev=dev.summary(),records=records,hashes=hashes(),epoch=e)
    save(DEV,result)
    for method in PRIMARY:
        print(method, [round(r["history"][str(e)]["seen"]["loss"],6) for r in records if r["method"]==method])
    print("common epoch",e)


def freeze():
    assert not FREEZE.exists() and not AUDIT.exists()
    dev = json.loads(DEV.read_text())
    assert not dev["audit_opened"] and not dev["held_labels_opened"] and dev["hashes"]==hashes()
    assert dev["epoch"]==choose(dev["records"])
    assert not git("status","--short","--",*FILES,"runs/development.json")
    for k in FILES+["runs/development.json"]:
        assert git("rev-parse","HEAD:./"+k)==git("hash-object",k)
    save(FREEZE,dict(experiment_id=P["experiment_id"],hashes=hashes(),source_commit=git("rev-parse","HEAD"),
                     development=sha(DEV),epoch=dev["epoch"],seeds=P["fresh"]["seeds"],
                     audit_opened=False,held_labels_opened=False,env=env()))


@torch.inference_mode()
def evaluate(m, test, artifacts, name):
    raw = encode(m)
    restored = decode(raw)
    assert torch.equal(restored.keys,test.items)
    start = time.perf_counter()
    pred,g = restored(test.x,inspect=True)
    eval_s = time.perf_counter()-start
    assert torch.equal(pred,m(test.x)) and torch.all(torch.isfinite(pred))
    model_path = artifacts / (name+".bin")
    logit_path = artifacts / (name+".npy")
    model_path.write_bytes(raw)
    np.save(logit_path,pred.numpy(),allow_pickle=False)
    ablations = {}
    if m.method=="mirror":
        for disable in ("task","region","both"):
            z,other = restored(test.x,disable,inspect=True)
            ablations[disable] = dict(metrics=quality(test,z),
                 mean_gate_tv=float((g-other).abs().sum(-1).mean()*.5),
                 mean_p_change=float((pred.sigmoid()-z.sigmoid()).abs().mean()))
    return dict(sha256=sha(model_path),logit_sha256=sha(logit_path),bytes=len(raw),eval_s=eval_s,
                metrics=quality(test,pred),ablations=ablations,cost=cost(m.method),
                time=timed(restored,test.x)),held_losses(test,pred)


def audit():
    assert not AUDIT.exists()
    frozen = check_freeze()
    assert git("rev-parse","HEAD:./FRESH_FREEZE.json")==git("hash-object","FRESH_FREEZE.json")
    artifacts = CACHE/"paid"
    artifacts.mkdir(mode=0o700,exist_ok=False)
    train,dev = read("train"),read("dev")
    test = read("audit",frozen=True)
    full = read("train",frozen=True,full=True)
    check_separation(train,dev,test)
    assert torch.equal(full.x,train.x) and torch.equal(full.y[train.y>=0],train.y[train.y>=0])
    records, losses = [], defaultdict(list)
    for index,seed in enumerate(frozen["seeds"]):
        start = 2*index % len(METHODS)
        for name in METHODS[start:]+METHODS[:start]:
            m,train_info = fit(name,seed,full if name in UPPER else train,frozen["epoch"])
            metrics,vec = evaluate(m,test,artifacts,f"{seed}_{name}")
            records.append(dict(seed=seed,method=name,full_supervision=name in UPPER,**train_info,**metrics))
            losses[name].append(vec)
        print("fresh seed",seed,flush=True)
    result = dict(experiment_id=P["experiment_id"],freeze_sha256=sha(FREEZE),env=env(),
                  train=train.summary(),full_reference_train=full.summary(),dev=dev.summary(),
                  audit=test.summary(),records=records,assessment=assess(records),
                  bootstrap=bootstrap(test,losses))
    save(AUDIT,result)
    print("decision",result["assessment"]["decision"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("dev","freeze","audit"))
    init()
    {"dev":dev_run,"freeze":freeze,"audit":audit}[parser.parse_args().phase]()
