"""AM-03 fixed-budget training and audit. One timing block per panel and seed."""
from collections import defaultdict
import hashlib
import json
import sys
import time

import numpy as np
import torch

from fallback import P,ROOT,POLICIES,Fallback,write,read,build
from panel import check,freeze,prepare,load,validate,selected,DIR,FREEZE,AUDIT
from data import sha
from fit import base_fit,embed_train,private_fit,predict,select_rows
from metrics import quality,slices
from model import cost
import run


def models(w,seed,train):
    group,account={},{}
    for name,epochs in [("full",3),("tt8",10),("prior",0),("dhe",6)]:
        m,info=base_fit(name,seed,train,epochs)
        group[name]=m
        info.pop("hist")
        account[name]=dict(base=info,export_ms=0.,private=None)
    start=time.perf_counter()
    base=group["dhe"]
    ids=selected(train,w)
    subset=select_rows(train,ids)
    cache=embed_train(base,train)
    setup=time.perf_counter()-start
    for op in ("rotate","bias","gain"):
        m,extra=private_fit(base,op,ids,train,cache,subset,seed)
        extra["setup_s"]=setup
        group[op]=m
        account[op]=dict(base=account["dhe"]["base"],private=extra,export_ms=0.)
    for op in ("dhe","rotate","bias","gain"):
        for rule in POLICIES if op=="dhe" else ("packed",):
            name=op+"_"+rule
            start=time.perf_counter_ns()
            group[name]=build(group[op],train,rule,w["remainder"])
            account[name]=dict(account[op],export_ms=(time.perf_counter_ns()-start)*1.e-6)
    return group,account


@torch.inference_mode()
def timings(group,x,seed):
    batch=x[(torch.arange(512)+seed*127)%len(x)]
    elapsed=defaultdict(list)
    names=list(group)
    for j in range(40):
        k=(seed+j)%len(names)
        for key in names[k:]+names[:k]:
            start=time.perf_counter_ns()
            group[key](batch)
            ms=(time.perf_counter_ns()-start)*1.e-6
            if j>=8:
                elapsed[key].append(ms)
    return {key:dict(p50_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),
                     qps=float(512000/np.mean(v))) for key,v in elapsed.items()}


def compute(name):
    method=name.split("_",1)[0]
    result=cost(method)
    if name=="dhe_global":
        return dict(macs=8464,extra="64 item hashes, 144 BN and Mish, shared user, GMF")
    if "_" in name:
        result["extra"]+=", mask and "+("sorted-key lookup" if name.endswith("lookup") else "bit membership")
    return result


def fingerprint(z):
    return hashlib.sha256(z.numpy().astype("<f4",copy=False).tobytes()).hexdigest()


def trial(w,seed,train,test):
    group,account=models(w,seed,train)
    folder=DIR/f"{w['name']}_{seed}"
    folder.mkdir(exist_ok=False,mode=0o700)
    masks=slices(train,test)
    masks["unknown_user"]=~masks["known_user"]
    records={}
    scores={}
    for name,m in list(group.items()):
        raw=write(m)
        path=folder/(name+".bin")
        path.write_bytes(raw)
        deployed=read(raw)
        group[name]=deployed
        pred=predict(deployed,test)
        assert torch.equal(pred,predict(m,test))
        assert torch.isfinite(pred).all()
        scores[name]=pred
        native=deployed.original if isinstance(deployed,Fallback) else deployed
        keys=native.keys if native.method in ("rotate","gain","bias") else None
        records[name]=dict(name=name,panel=w["name"],seed=seed,bytes=len(raw),sha256=sha(path),
                           logit_sha256=fingerprint(pred),metrics=quality(test,pred,masks,keys),
                           compute=compute(name),**account[name])
    assert torch.equal(scores["dhe_lookup"],scores["dhe_packed"])
    for name in scores:
        if "_" in name and name!="dhe_global":
            mask=masks["known_user"]
            assert torch.equal(scores[name][mask],scores[name.split("_")[0]][mask])
    times=timings(group,test.x,seed)
    for name,r in records.items():
        r["time"]=times[name]
    return list(records.values()),scores


def bootstrap(test,items):
    user,indices=np.unique(test.x.numpy()[:,0],return_inverse=True)
    y=test.y.numpy().astype(float)
    base="dhe_packed"
    rng=np.random.Generator(np.random.PCG64(107299))
    mult=rng.multinomial(len(user),np.ones(len(user))/len(user),size=2000)
    sizes=np.bincount(indices)
    def cluster_sum(name):
        avg=np.mean([np.logaddexp(0,(1.-2*y)*g[name].numpy().astype(float)) for g in items],axis=0)
        return np.bincount(indices,weights=avg)
    total=cluster_sum(base)
    result={}
    for ref in ("dhe","dhe_global","prior"):
        diff=total-cluster_sum(ref)
        delta=mult@diff/(mult@sizes)
        result[ref]=dict(mean=float(diff.sum()/len(y)),percentile95=np.quantile(delta,[.025,.975]).tolist())
    return result


def decide(records):
    idx=defaultdict(dict)
    for r in records:
        idx[r["panel"],r["seed"]][r["name"]]=r
    checks=[]
    for (panel,seed),g in sorted(idx.items()):
        def score(name,metric="loss",subset="overall"):
            return g[name]["metrics"][subset][metric]
        raw,m=g["dhe"],g["dhe_packed"]
        loss=score("dhe")-score("dhe_packed")
        auc=score("dhe_packed","auc")-score("dhe","auc")
        storage=m["bytes"]/raw["bytes"]
        speed=m["time"]["qps"]/raw["time"]["qps"]
        mirror=score("rotate_packed","auc","tail")-max(score(k,"auc","tail") for k in ("bias_packed","gain_packed"))
        excess=score("rotate_packed")-min(score(k) for k in ("bias_packed","gain_packed"))
        checks.append(dict(panel=panel,seed=seed,loss_gain=loss,auc_gain=auc,
            storage_ratio=storage,speed_ratio=speed,predictive=loss>=.015 and auc>=.01,
            storage=storage<=1.10,speed=speed>=.70,mirror_auc_gain=mirror,mirror_loss_excess=excess,
            mirror=mirror>=.005 and excess<=0,delta_loss={name:score("dhe_packed")-score(name)
                    for name in ("full","prior","tt8","dhe_global","dhe_zero","dhe_weighted")}))
    panel_means={w["name"]:{k:float(np.mean([r["delta_loss"][k] for r in checks if r["panel"]==w["name"]]))
                             for k in checks[0]["delta_loss"]} for w in P["panels"]}
    assert len(checks)==6
    predictive=all(r["predictive"] for r in checks)
    main=all(r["speed"] and r["storage"] and r["predictive"] for r in checks)
    personal=all(v["dhe_global"]<0 for v in panel_means.values())
    joint=main and personal
    return dict(decision="PROMISING" if joint else "FAIL",predictive=predictive,
                beats_all_mean=personal,stronger_personalization=joint and
                all(max(v['full'],v['prior'])<=0 for v in panel_means.values()),
                mirror_specific=all(r["mirror"] for r in checks),checks=checks,panel_mean_deltas=panel_means)


def audit():
    assert not AUDIT.exists()
    frozen=check()
    prepare()
    records,parts,intervals=[],{},{}
    for w in P["panels"]:
        train,test=load(w,"train"),load(w,"audit")
        validate(train,test)
        panel=w["name"]
        parts[panel]=dict(train=train.summary(),audit=test.summary(),
                          hashes={p:sha(DIR/f"{panel}_{p}.npy") for p in ("train","audit")})
        preds=[]
        for seed in frozen["seeds"]:
            rows,z=trial(w,seed,train,test)
            preds.append(z)
            records.extend(rows)
            run.save(DIR/f"{panel}_{seed}.json",{"records":rows})
            print(panel,seed,len(rows),"checked",flush=True)
        intervals[panel]=bootstrap(test,preds)
    result=dict(experiment_id=P["experiment_id"],amendment="AM-03",freeze_sha256=sha(FREEZE),
                env=run.environment(),parts=parts,records=records,assessment=decide(records),
                bootstrap=intervals)
    run.save(AUDIT,result)
    print(result["assessment"]["decision"])


if __name__=="__main__":
    run.init()
    {"freeze":freeze,"audit":audit}[sys.argv[1]]()
