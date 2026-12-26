"""Comparable subsets, preregistered development selection and fixed gates."""
from collections import defaultdict

import numpy as np
import torch

from panels import NAMES,BASES,ARCH,P,PANELS
from data import counts
from metrics import summary


def groups(records):
    result = defaultdict(dict)
    for r in records:
        bucket = result[r["panel"],r["seed"]]
        assert r["name"] not in bucket
        bucket[r["name"]] = r
    assert all(set(b)==set(NAMES) for b in result.values())
    return result


def slices(train,test):
    u,i = train.x.numpy().T
    a,b = test.x.numpy().T
    seen_u = np.isin(a,u)
    pop = counts(train)[b]
    seen_i = pop>0
    both = seen_u & seen_i
    assert both.sum()>=500 and len(torch.unique(test.y[both]))==2
    collision = both & (np.searchsorted(np.unique(u),a)==np.searchsorted(np.unique(i),b))
    parts = dict(overall=pop>=0,warm=both,known_user_only=seen_u & ~seen_i,
                 known_movie_only=~seen_u & seen_i,cold_both=~(seen_u|seen_i),
                 seen_movie_tail=seen_i & (pop<=5),head=pop>50)
    return parts,collision


@torch.inference_mode()
def predict(m,test,ablate=None):
    return torch.cat([m(batch,ablate) for batch in test.x.split(4096)])


def quality(m,test,pred,subsets):
    parts,collision = subsets
    y,z = test.y.numpy(),pred.numpy()
    hit = collision if m.name.startswith("alias.") else np.zeros(len(y),bool)
    metrics = {key:summary(y[mask],z[mask]) for key,mask in dict(parts,aliased=hit).items()}
    for f,part in enumerate(("user","movie")):
        x = predict(m,test,f).numpy()
        for name in ("overall","warm"):
            mask = parts[name]
            loss = float(np.mean(np.logaddexp(0,(1.-2*y[mask])*x[mask].astype(float))))
            metrics[name]["remove_"+part] = loss-metrics[name]["loss"]
    return metrics


def development_selection(rows):
    index = groups(rows)
    assert set(index)=={(w["name"],s) for w in PANELS for s in P["development"]["worlds_or_seeds"]}
    def mean(name,epoch,metric):
        return float(np.mean([g[name]["history"][str(epoch)][metric] for g in index.values()]))
    def choose(name):
        if name=="prior":
            return 0
        return min(P["training"]["epochs"],key=lambda ep:(mean(name,ep,"loss"),ep))
    epochs = {name:choose(name) for name in NAMES}
    selected = min((name for name in NAMES if name.endswith(".rotate")),
                   key=lambda name:(-mean(name,epochs[name],"auc"),mean(name,epochs[name],"loss"),name))
    return dict(epochs=epochs,selection=selected,dev_auc=mean(selected,epochs[selected],"auc"),
                dev_loss=mean(selected,epochs[selected],"loss"))


def decide(records,choice):
    index = groups(records)
    assert set(index)=={(w["name"],s) for w in PANELS for s in P["fresh"]["worlds_or_seeds"]}
    checks = []
    absolute = defaultdict(list)
    sharing = defaultdict(list)
    for (panel,seed),g in sorted(index.items()):
        def value(key,metric="auc",part="overall"):
            return g[key]["metrics"][part][metric]
        def speed(key):
            return g[key]["time"]["qps"]
        def size(key):
            return g[key]["bytes"]
        def quality_bytes(key):
            return size(key)<=.85*size("full") and value(key,"loss")-value("full","loss")<=.002
        for name in NAMES:
            absolute[name].append(quality_bytes(name))
            if name.endswith(".plain"):
                ref = "qr_add"
                sharing[name].append(dict(
                    bytes=size(name)/size(ref)<=.90, speed=speed(name)/speed(ref)>=.80,
                    auc=value(name)-value(ref)>=-.005,
                    warm=value(name,part="warm")-value(ref,part="warm")>=-.005,
                    loss=value(name,"loss")-value(ref,"loss")<=.002))
        matched = [choice.replace(".rotate","."+op) for op in ARCH["heads"] if op!="rotate"]
        # Include all learned compact non-rotation candidates at the cap. Prior is descriptive.
        small = [name for name in NAMES if not name.endswith(".rotate") and name not in ("prior","full")
                 and size(name)<=size(choice)*1.01]
        def best(options):
            return min(options,key=lambda k:(-value(k),value(k,"loss"),size(k),k))
        reference = best(set(matched+small))
        close = best(matched)
        auc = value(choice)-value(reference)
        warm = value(choice,part="warm")-value("full",part="warm")
        fields = {k:value(choice,k)-value("full",k) for k in ("remove_user","remove_movie")}
        ratio = speed(choice)/speed(reference)
        gates = dict(auc=auc>=.005, warm=warm>=-.005, fields=max(map(abs,fields.values()))<=.002,
                     speed=ratio>=.80,storage=size(choice)<=.85*size("full"),
                     loss=value(choice,"loss")-value("full","loss")<=.002)
        checks.append(dict(panel=panel,seed=seed,reference=reference,matched=close,
                           matched_gain=value(choice)-value(close),auc_gain=auc,warm_gain=warm,
                           field_delta=fields,speed_ratio=ratio,gates=gates))
    absolute_pass = [name for name,a in absolute.items() if all(a)]
    sharing_pass = [name for name,a in sharing.items() if all(all(v.values()) for v in a)]
    return dict(decision="PROMISING" if all(all(r["gates"].values()) for r in checks) else "FAIL",
                checks=checks,absolute_pass=absolute_pass,absolute_counts={k:sum(v) for k,v in absolute.items()},
                sharing=sharing,sharing_pass=sharing_pass)


def bootstrap(sample,items,choice):
    y = sample.y.numpy().astype(float)
    users,ix = np.unique(sample.x.numpy()[:,0],return_inverse=True)
    size = np.bincount(ix)
    rng = np.random.Generator(np.random.PCG64(107399))
    weights = rng.multinomial(len(users),np.full(len(users),1/len(users)),size=2000)
    denominator = weights@size
    def per_user(name):
        mean = np.mean([np.logaddexp(0,(1-2*y)*p[name].double().numpy()) for p in items],axis=0)
        return np.bincount(ix,weights=mean)
    chosen = per_user(choice)
    output = {}
    for ref in (choice.replace(".rotate",".plain"),choice.replace(".rotate",".block"),"qr_add","full"):
        diff = chosen-per_user(ref)
        sampled = (weights@diff)/denominator
        output[ref] = dict(delta=float(diff.sum()/len(y)),interval95=np.quantile(sampled,[.025,.975]).tolist())
    return output
