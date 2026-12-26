"""Paired slices, development selection and gate computation."""
import numpy as np
import torch
from scipy.stats import rankdata

from data import P, counts
from model import SIZES


def auc(y,z):
    positives=int(y.sum())
    negatives=len(y)-positives
    if min(positives,negatives)==0:
        return None
    rank_sum=rankdata(z)[y==1].sum()
    return float((rank_sum - positives*(positives+1)/2) / (positives*negatives))


def summary(y,z):
    y,z=np.asarray(y),np.asarray(z,dtype=np.float64)
    assert np.isfinite(z).all() and len(y)==len(z)
    return dict(n=len(y),positive=int(y.sum()),auc=auc(y,z),
                loss=float(np.logaddexp(0,z*(1-2*y)).mean()) if len(y) else None)


def slices(train,sample):
    x=sample.x.numpy()
    n=counts(train)[x[:,1]]
    return dict(overall=n>=0,tail=n<=5,cold=n==0,warm_tail=(n>0)&(n<=5),
                middle=(n>5)&(n<=20),upper=(n>20)&(n<=50),head=n>50,
                known_user=np.isin(x[:,0],train.x[:,0].numpy()))


def quality(sample,pred,masks,keys=None):
    y=sample.y.numpy()
    z=pred.detach().numpy()
    chosen=np.zeros(len(y),dtype=bool) if keys is None else np.isin(sample.x[:,1].numpy(),keys.numpy())
    result={}
    for name,mask in dict(masks,allocated=chosen).items():
        score=summary(y[mask],z[mask])
        score["served"]=int(np.sum(chosen & mask))
        result[name]=score
    return result


def choose_epochs(base_rows):
    methods=set(r["method"] for r in base_rows)
    out={}
    for method in sorted(methods):
        rows=[a for a in base_rows if a["method"]==method]
        assert len(rows)==len(P["source"]["worlds"])*len(P["development"]["seeds"])
        if method=="prior":
            out[method]=0
        else:
            def key(e):
                return (np.mean([r["hist"][str(e)]["loss"] for r in rows]),e)
            out[method]=min(P["training"]["base_epochs"],key=key)
    return out


def label(method,allocator=None,budget=0):
    return method if allocator is None else f"{method}.{allocator}.{budget}"


def group(records):
    index={}
    for r in records:
        bucket=index.setdefault((r["panel"],r["seed"]),{})
        assert r["name"] not in bucket
        bucket[r["name"]]=r
    return index


def choose(records):
    index=group(records)
    names=set.intersection(*(set(g) for g in index.values()))
    scores=[]
    for name in sorted(names):
        rows=[g[name] for g in index.values()]
        method,allocation=rows[0]["method"],rows[0]["allocation"]
        if not method.startswith("rotate") or allocation not in ("tail1","tail5","tail20","utility"):
            continue
        loss=np.mean([r["metrics"]["overall"]["loss"] for r in rows])
        ref=np.mean([g["dhe"]["metrics"]["overall"]["loss"] for g in index.values()])
        ok=all(g[name]["bytes"]<=.25*g["full"]["bytes"] for g in index.values()) and loss<=ref+.002
        metric=np.mean([r["metrics"]["tail"]["auc"] for r in rows])
        scores.append((not ok,-float(metric),float(loss),float(np.mean([r["bytes"] for r in rows])),name))
    assert len(scores)==24
    fallback,neg_auc,loss,byte_size,name=min(scores)
    return dict(name=name,eligible=not bool(fallback),mean_tail_auc=-neg_auc,
                mean_overall_loss=loss,mean_payload_bytes=byte_size)


def assess(records,selection):
    index=group(records)
    checks=[]
    for (panel,seed),g in sorted(index.items()):
        x=g[selection["name"]]
        if x["metrics"]["tail"]["auc"] is None or x["metrics"]["head"]["auc"] is None:
            return dict(decision="NOT ESTABLISHED",reason="tail/head single class")
        def get(a,part="tail",metric="auc"):
            return a["metrics"][part][metric]
        simple=[a for a in g.values() if not a["method"].startswith("rotate") and a["bytes"]<=1.01*x["bytes"]]
        same=[a for a in simple if a["allocation"]==x["allocation"] and a["budget"]==x["budget"]]
        ref=[g[label(x["method"],a,x["budget"])] for a in ("frequency","random")]
        assert same and len(ref)==2
        best=max(simple+ref,key=get)
        matched=max(same,key=get)
        diff=get(x)-get(best)
        exact=get(x)-get(matched)
        head=get(x,"head")-get(g["dhe"],"head")
        loss=get(x,"overall","loss")-get(g["dhe"],"overall","loss")
        full_loss=get(x,"overall","loss")-get(g["full"],"overall","loss")
        bytes_ratio=x["bytes"]/g["full"]["bytes"]
        qps_ratio=x["latency"]["qps"]/g["dhe"]["latency"]["qps"]
        alloc={r["allocation"]:dict(tail_loss_gain=get(r,"tail","loss")-get(x,"tail","loss"),
                  overall_loss_gain=get(r,"overall","loss")-get(x,"overall","loss")) for r in ref}
        gates=dict(tail=diff>=.005,same_ids=exact>=.005,head=head>=-.005,overall=loss<=.002,
                   full_loss=full_loss<=.01,storage=bytes_ratio<=.25,speed=qps_ratio>=.80)
        checks.append(dict(panel=panel,seed=seed,best=best["name"],tail_gain=diff,matched=matched["name"],
                           same_ids_gain=exact,head_gain=head,loss_delta=loss,full_loss_delta=full_loss,
                           bytes_ratio=bytes_ratio,qps_ratio=qps_ratio,allocators=alloc,gates=gates))
    signals={k:bool(all(r["allocators"][k]["tail_loss_gain"]>0 for r in checks)
             and np.mean([r["allocators"][k]["overall_loss_gain"] for r in checks])>=-.002)
             for k in ("frequency","random")}
    return dict(decision="PROMISING" if all(all(r["gates"].values()) for r in checks) else "FAIL",
                allocation_signal=all(signals.values()),allocation_by_control=signals,checks=checks)
