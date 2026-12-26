"""Verify all paid models against independent reductions and pre-audit gates."""
import hashlib
import json
import math
import subprocess
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from data import P,CACHE,ROOT,ARCHIVE,WORLDS,load,sha,prepare,check_disjoint
from fit import predict,batches
from metrics import group,assess,slices,label
from model import BASES,SIZES,decode,encode,cost
import run


def compare(saved,y,z,hit):
    assert len(y)==saved["n"] and y.sum()==saved["positive"] and hit.sum()==saved["served"]
    assert np.isfinite(z).all()
    if not len(y):
        assert saved["loss"] is None and saved["auc"] is None
        return 0.
    # Separate stable logistic reduction. sklearn uses grouped ROC thresholds.
    z=z.astype(np.float64)
    loss=float((np.log1p(np.exp(-np.abs(z)))+np.maximum(z,0)-y*z).mean())
    err=abs(loss-saved["loss"])
    if 0<y.sum()<len(y):
        err=max(err,abs(float(roc_auc_score(y,z))-saved["auc"]))
    else:
        assert saved["auc"] is None
    return err


def replay(record,path,train,test,masks,selected,seed):
    raw=path.read_bytes()
    assert len(raw)==record["bytes"] and hashlib.sha256(raw).hexdigest()==record["sha256"]
    model=decode(raw)
    assert model.method==record["method"] and encode(model)==raw and cost(model.method)==record["cost"]
    assert 0<record["latency"]["p50_ms"]<=record["latency"]["p95_ms"] and record["latency"]["qps"]>0
    assert record["stage"]=="audit" and record["seed"]==seed
    base=record["base"]
    assert base["examples"]==len(train)*max(1,base["epochs"])
    assert base["updates"]==len(batches(len(train),seed,1))*base["epochs"]
    pred=predict(model,test)
    assert hashlib.sha256(pred.numpy().astype("<f4",copy=False).tobytes()).hexdigest()==record["logit_sha256"]
    hit=np.zeros(len(test),dtype=bool)
    if model.method in SIZES:
        keys=selected[record["allocation"],record["budget"]]
        assert torch.equal(keys,model.keys)
        assert record["budget"]==len(model.code)
        hit=np.isin(test.x[:,1].numpy(),keys.numpy())
        n=int(np.isin(train.x[:,1].numpy(),keys.numpy()).sum())
        private=record["private"]
        assert n==private["unique_rows"] and n*private["epochs"]==private["examples"]
        assert private["updates"]==len(batches(n,seed,1))*private["epochs"]
    elif model.method not in ("dhe","prior"):
        for j,field in enumerate((model.users,model.items)):
            assert torch.equal(torch.unique(train.x[:,j],sorted=True),field.keys)
            with torch.no_grad():
                expected=field.emb(torch.arange(len(field.keys))).mean(0)
                assert torch.equal(expected,field.fallback)
    elif model.method=="prior":
        assert torch.equal(torch.unique(train.x[:,1],sorted=True),model.keys)
    y=test.y.numpy()
    z=pred.numpy()
    result=record["metrics"]
    all_masks=dict(masks,allocated=hit)
    assert result.keys()==all_masks.keys()
    err=max(compare(result[k],y[a],z[a],hit[a]) for k,a in all_masks.items())
    return err,z,hit


def verify():
    frozen=run.check_freeze()
    audit=json.loads(run.AUDIT.read_text())
    assert audit["hashes"]==run.hashes(run.FILES)
    assert audit["freeze_sha256"]==sha(run.FREEZE) and audit["selection"]==frozen["selection"]
    prepare(fresh=True)
    records=audit["records"]
    index=group(records)
    expected={(w["name"],s) for w in WORLDS for s in frozen["seeds"]}
    assert set(index)==expected and len(records)==len(index)*(len(BASES)+len(SIZES)*18)
    assert assess(records,frozen["selection"])==audit["assessment"]
    worst=0.
    counts_checked=0
    seen_users=set()
    for w in WORLDS:
        panel=w["name"]
        train,dev,test=[load(w,s) for s in ("train","dev","audit")]
        check_disjoint(train,dev,test)
        users=set(torch.cat([a.x[:,0] for a in (train,dev,test)]).unique().tolist())
        assert seen_users.isdisjoint(users)
        seen_users.update(users)
        for s,name in zip((train,dev,test),("train","dev","audit")):
            assert s.summary()==audit["parts"][panel][name]
        selected,_=run.conditions(train,w)
        masks=slices(train,test)
        assert np.array_equal(masks["tail"],masks["cold"]|masks["warm_tail"])
        assert np.all(sum(masks[k].astype(int) for k in ("cold","warm_tail","middle","upper","head"))==1)
        for seed in frozen["seeds"]:
            g=index[panel,seed]
            names=set(BASES)|{label(m,a,b) for m in SIZES for a,b in selected}
            assert set(g)==names
            directory=CACHE/"paid"/f"{panel}_{seed}"
            for name in ["dhe"]+sorted(names-{"dhe"}):
                r=g[name]
                err,z,hit=replay(r,directory/(name+".bin"),train,test,masks,selected,seed)
                if name=="dhe":
                    ref=z
                if r["private"] is not None:
                    assert np.array_equal(z[~hit],ref[~hit])
                    assert not hit[masks["cold"]].any() and r["base"]==g["dhe"]["base"]
                worst=max(worst,err)
                counts_checked+=len(r["metrics"])
            print(panel,seed,len(names),"replayed",flush=True)
    assert worst<1e-10
    result=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                          cwd=ROOT,capture_output=True,text=True,check=True)
    passed=sum(line.endswith(" ... ok") for line in result.stderr.splitlines())
    assert passed>=14
    return dict(experiment_id=P["experiment_id"],commit=frozen["source_commit"],
                freeze_sha256=sha(run.FREEZE),evidence_sha256=sha(run.AUDIT),archive_sha256=sha(ARCHIVE),
                tests=dict(command="python -B -m unittest discover -s tests -v",passed=passed,failed=0),
                serialization=dict(roundtrip_checked=True,byte_exact=True,sets=len(records),logit_hashes_matched=len(records)),
                metric_replay=dict(checked=True,sets=counts_checked,max_difference=worst,
                                   reducer="sklearn grouped ROC and independent softplus"),
                decision=audit["assessment"]["decision"],fresh_split_integrity_checked=True,
                unallocated_predictions_unchanged=True,
                notes=["All primary and nonselected models verified. Separate UTC panels and disjoint user groups.",
                       "CPU mathematical TT embeddings only. Timing varies. No optimized GPU test or capacity claim."])


if __name__=="__main__":
    run.init()
    result=verify()
    run.save(ROOT/"VERIFICATION.json",result)
    print(json.dumps(result,indent=2))
