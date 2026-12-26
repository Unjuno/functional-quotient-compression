"""Paired user bootstrap for the selected tail comparisons, no retraining."""
from collections import defaultdict
import hashlib
import json

import numpy as np

from data import CACHE, WORLDS, load, sha
from fit import predict
from metrics import group, label, slices
from model import decode
import run


def weighted_auc(y,z,multiplicity):
    """Rows of multiplicity are sampling weights per event, constant inside user."""
    order=np.argsort(z,kind="stable")
    v=z[order]
    starts=np.r_[0, np.flatnonzero(v[1:]!=v[:-1])+1]
    w=multiplicity[:,order]
    pos=np.add.reduceat(w*y[order],starts,axis=1)
    neg=np.add.reduceat(w*(1-y[order]),starts,axis=1)
    den=pos.sum(1)*neg.sum(1)
    num=((neg.cumsum(1)-.5*neg)*pos).sum(1)
    return np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)


def compare(users,labels,scores):
    cluster,index=np.unique(users,return_inverse=True)
    rng=np.random.Generator(np.random.PCG64(107279))
    # Draw unique users with replacement and reuse their multiplicities for every method and seed.
    w=rng.multinomial(len(cluster),np.ones(len(cluster))/len(cluster),size=2000)
    bootstrap={}
    for name,zs in scores.items():
        per_seed=[]
        for z in zs:
            values=[weighted_auc(labels,z,part[:,index]) for part in np.array_split(w,40)]
            per_seed.append(np.concatenate(values))
        bootstrap[name]=np.mean(per_seed,axis=0)
    out={}
    for name,values in bootstrap.items():
        if name=="candidate":
            continue
        diff=bootstrap["candidate"]-values
        valid=diff[np.isfinite(diff)]
        out[name]=dict(retained=len(valid),percentile95=np.quantile(valid,[.025,.975]).tolist())
    return dict(users=len(cluster),rows=len(labels),requested=len(w),comparison=out)


def evaluate():
    f=run.check_freeze()
    audit=json.loads(run.AUDIT.read_text())
    index=group(audit["records"])
    selection=f["selection"]["name"]
    op,a,k=selection.split(".")
    names=dict(candidate=selection,dhe="dhe",residual=label("residual",a,k),
               pair_gain=label(op.replace("rotate","gain"),a,k),frequency=label(op,"frequency",k))
    worlds={}
    for world in WORLDS:
        panel=world["name"]
        test=load(world,"audit")
        mask=slices(load(world,"train"),test)["tail"]
        scores=defaultdict(list)
        for seed in f["seeds"]:
            for key,name in names.items():
                r=index[panel,seed][name]
                path=CACHE/"paid"/f"{panel}_{seed}"/(name+".bin")
                assert sha(path)==r["sha256"]
                pred=predict(decode(path.read_bytes()),test).numpy()
                assert hashlib.sha256(pred.astype("<f4",copy=False).tobytes()).hexdigest()==r["logit_sha256"]
                scores[key].append(pred[mask])
        doc=compare(test.x.numpy()[mask,0],test.y.numpy()[mask].astype(int),scores)
        for key,info in doc["comparison"].items():
            def auc(seed,method):
                return index[panel,seed][method]["metrics"]["tail"]["auc"]
            info["delta"]=float(np.mean([auc(s,selection)-auc(s,names[key]) for s in f["seeds"]]))
        worlds[panel]=doc
        print(panel,doc,flush=True)
    run.save(run.RUNS/"bootstrap.json",dict(audit_sha256=sha(run.AUDIT),methods=names,panels=worlds,
             definition="Candidate minus control. Equal mean over refits. Resample tail users within panel."))


if __name__=="__main__":
    run.init()
    evaluate()
