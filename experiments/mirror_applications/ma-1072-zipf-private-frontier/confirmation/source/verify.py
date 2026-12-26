"""Independent grouped ROC and loss reduction, bootstrap and payload verification."""
import hashlib
import importlib.util
import json
import subprocess
import sys

import numpy as np
import torch

import panel
import trial
from fallback import P,ROOT,SHARED,Fallback,read,write,build
from data import ARCHIVE,sha
from metrics import group
from fit import predict,batches
import run

spec=importlib.util.spec_from_file_location("am02_reducer",SHARED/"source/verify.py")
am02=importlib.util.module_from_spec(spec)
spec.loader.exec_module(am02)
EXPECTED={"full","prior","tt8","dhe","rotate","gain","bias","dhe_global","dhe_packed",
          "dhe_lookup","dhe_weighted","dhe_zero","rotate_packed","bias_packed","gain_packed"}


def split_masks(train,test):
    x=test.x.numpy()
    ids=train.x.numpy()
    known=np.isin(x[:,0],ids[:,0])
    n=np.bincount(ids[:,1],minlength=1+int(x[:,1].max()))[x[:,1]]
    return dict(overall=np.ones(len(x),bool),tail=n<=5,cold=n==0,warm_tail=(n>0)&(n<=5),
                middle=(n>5)&(n<=20),upper=(n>20)&(n<=50),head=n>50,
                known_user=known,unknown_user=~known)


def boot_error(test,sets,saved):
    users,idx=np.unique(test.x[:,0].numpy(),return_inverse=True)
    y=test.y.numpy().astype(float)
    rng=np.random.default_rng(107299)
    weights=rng.multinomial(len(users),np.ones(len(users))/len(users),size=2000)
    n=weights@np.bincount(idx)
    def losses(z):
        f=z.double().numpy()
        return np.maximum(f,0)-y*f+np.log1p(np.exp(-np.abs(f)))
    err=0.
    assert set(saved)=={"prior","dhe_global","dhe"}
    for ref,row in saved.items():
        d=np.mean([losses(g["dhe_packed"])-losses(g[ref]) for g in sets],axis=0)
        values=weights@np.bincount(idx,weights=d)/n
        bounds=np.percentile(values,[2.5,97.5])
        err=max(err,abs(row["mean"]-d.mean()),max(abs(bounds-row["percentile95"])))
    return float(err)


def replay(w,seed,rows,train,test):
    assert set(rows)==EXPECTED
    folder=panel.DIR/f"{w['name']}_{seed}"
    keys=panel.selected(train,w)
    masks=split_masks(train,test)
    seen=masks["known_user"]
    hit=np.isin(test.x[:,1].numpy(),keys.numpy())
    assert not np.any(hit & masks["cold"])
    examples=int(np.isin(train.x[:,1].numpy(),keys.numpy()).sum())
    nr=0
    worst=0.
    scores={}
    for name in sorted(rows,key=lambda k:("_" in k,k)):
        r=rows[name]
        path=folder/(name+".bin")
        raw=path.read_bytes()
        assert len(raw)==r["bytes"] and sha(path)==r["sha256"]
        model=read(raw)
        assert write(model)==raw and trial.compute(name)==r["compute"]
        assert 0<r["time"]["p50_ms"]<=r["time"]["p95_ms"] and r["time"]["qps"]>0
        native=model.original if isinstance(model,Fallback) else model
        base,_,policy=name.partition("_")
        assert native.method==base
        if policy:
            assert model.policy==policy and write(native)==(folder/(base+".bin")).read_bytes()
            assert write(build(native,train,policy,w["remainder"]))==raw
            if policy!="global":
                assert np.array_equal(model.known(test.x[:,0]).numpy(),seen)
                assert model.known(train.x[:,0]).all()
                if policy!="lookup":
                    assert np.unpackbits(model.index.numpy()).sum()==len(train.x[:,0].unique())
        else:
            assert not isinstance(model,Fallback)
        epochs={"full":3,"prior":0,"tt8":10}.get(base,6)
        assert r["base"]["epochs"]==epochs
        assert r["base"]["examples"]==len(train)*max(epochs,1)
        assert r["base"]["updates"]==epochs*len(batches(len(train),seed,1))
        if base in ("rotate","gain","bias"):
            assert torch.equal(native.keys,keys)
            assert write(native.base)==(folder/"dhe.bin").read_bytes()
            assert r["private"]["unique_rows"]==examples
            assert r["private"]["examples"]==3*examples
            assert r["private"]["updates"]==3*len(batches(examples,seed,1))
            chosen=hit
        else:
            assert r["private"] is None
            chosen=np.zeros(len(test),bool)
        z=predict(model,test)
        assert hashlib.sha256(z.numpy().astype("<f4",copy=False).tobytes()).hexdigest()==r["logit_sha256"]
        if policy and policy!="global":
            assert torch.equal(z[seen],scores[base][seen])
        scores[name]=z
        sets=dict(masks,allocated=chosen)
        assert set(sets)==set(r["metrics"])
        for part,m in sets.items():
            err=am02.compare(r["metrics"][part],test.y.numpy()[m],z.numpy()[m],chosen[m])
            worst=max(worst,err)
            nr+=1
    assert torch.equal(scores["dhe_packed"],scores["dhe_lookup"])
    assert torch.equal(scores["dhe_packed"][~seen],scores["dhe_global"][~seen])
    for op in ("rotate","bias","gain"):
        for suffix in ("","_packed"):
            assert torch.equal(scores[op+suffix][~hit],scores["dhe"+suffix][~hit])
    return scores,worst,nr


def verify():
    frozen=panel.check()
    assert frozen["panels_opened"] is False
    doc=json.loads(panel.AUDIT.read_text())
    assert doc["freeze_sha256"]==sha(panel.FREEZE)
    index=group(doc["records"])
    expected={(w["name"],s) for w in P["panels"] for s in frozen["seeds"]}
    assert set(index)==expected and len(doc["records"])==90
    assert doc["assessment"]==trial.decide(doc["records"])
    assert run.check_freeze()["selection"]["name"]=="rotate.tail5.2048"
    panel.prepare()
    worst=boot=0.
    n=0
    users=set()
    for w in P["panels"]:
        name=w["name"]
        train,test=panel.load(w,"train"),panel.load(w,"audit")
        panel.validate(train,test)
        ids=set()
        for part,s in (("train",train),("audit",test)):
            ids.update(s.x[:,0].unique().tolist())
            assert doc["parts"][name][part]==s.summary()
            assert doc["parts"][name]["hashes"][part]==sha(panel.DIR/f"{name}_{part}.npy")
        assert users.isdisjoint(ids)
        users.update(ids)
        sets=[]
        for seed in frozen["seeds"]:
            scores,err,count=replay(w,seed,index[name,seed],train,test)
            worst=max(worst,err)
            n+=count
            sets.append(scores)
            print(name,seed,len(scores),"verified",flush=True)
        boot=max(boot,boot_error(test,sets,doc["bootstrap"][name]))
    assert worst<1e-10 and boot<1e-10 and n==900
    result=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],
                          cwd=ROOT,capture_output=True,text=True,check=True)
    passed=sum(line.endswith(" ... ok") for line in result.stderr.splitlines())
    assert passed>=4
    return dict(experiment_id="MA-1072",amendment="AM-03",source_commit=frozen["source_commit"],
                freeze_sha256=sha(panel.FREEZE),archive_sha256=sha(ARCHIVE),
                audit_sha256=sha(panel.AUDIT),tests=dict(passed=passed,failed=0),
                serialization=dict(roundtrip_checked=True,byte_exact=True,payloads=90,logit_hashes_matched=90),
                metric_replay=dict(checked=True,sets=n,max_difference=worst,bootstrap_max_difference=boot,
                                   reducer="grouped sklearn ROC, independent stable loss, paired user bootstrap"),
                fresh_split_integrity_checked=True,known_user_preserved=True,
                list_and_bitmap_equal=True,nonallocated_predictions_unchanged=True,
                fallback_decision=doc["assessment"]["decision"],mirror_specific=doc["assessment"]["mirror_specific"],
                stronger_personalization=doc["assessment"]["stronger_personalization"])


if __name__=="__main__":
    run.init()
    result=verify()
    run.save(ROOT/"VERIFICATION.json",result)
    print(json.dumps(result,indent=2))
