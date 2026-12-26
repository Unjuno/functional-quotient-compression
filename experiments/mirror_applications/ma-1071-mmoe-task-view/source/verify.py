"""Rebuild every model, replay paid logits and independently score all restaurant cells."""
from collections import defaultdict
import hashlib
import json
import math
import subprocess
import sys

import numpy as np
import torch

from data import P, CACHE, ROOT, read, sha
from model import METHODS, UPPER, encode, decode, cost
from metrics import assess, bootstrap, held_losses
import run


def independent_scores(panel, score):
    saved = {}
    error = 0.
    for i in range(3):
        for j in range(3):
            keep = panel.r.numpy()==i
            z = score.numpy()[keep,j].astype(float)
            y = panel.y.numpy()[keep,j].astype(int)
            yes, no = z[y==1], z[y==0]
            differences = yes[:,None]-no[None,:]
            auc = float(((differences>0) + .5*(differences==0)).mean()) if differences.size else None
            value = float((np.maximum(z,0)-y*z+np.log1p(np.exp(-np.abs(z)))).mean())
            saved[f"{i}{j}"] = dict(n=len(y),positive=int(y.sum()),loss=value,auc=auc)
    results = {"cells":saved}
    for name, match in [("held",True),("seen",False)]:
        group = [row for k,row in saved.items() if (k[0]==k[1])==match]
        results[name] = {k:sum(r[k] for r in group)/len(group)
                         if all(r[k] is not None for r in group) else None for k in ["loss","auc"]}
    return results


def delta(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max(delta(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        assert len(a)==len(b)
        return max(delta(v,w) for v,w in zip(a,b))
    if a is None or isinstance(a,str):
        assert a==b
        return 0.
    assert math.isfinite(a) and math.isfinite(b)
    return abs(a-b)


def verify():
    frozen = run.check_freeze()
    audit = json.loads(run.AUDIT.read_text())
    assert audit["freeze_sha256"] == sha(run.FREEZE)
    train, dev = read("train"),read("dev")
    test = read("audit",frozen=True)
    full = read("train",frozen=True,full=True)
    run.check_separation(train,dev,test)
    assert sum(map(len,[train,dev,test]))==1161
    assert torch.equal(full.x,train.x)
    assert torch.equal(train.y[train.y>=0],full.y[train.y>=0])
    for key,part in [("train",train),("dev",dev),("audit",test),("full_reference_train",full)]:
        assert audit[key]==part.summary()
    rows = audit["records"]
    expected = {(s,m) for s in frozen["seeds"] for m in METHODS}
    assert len(rows)==len(expected) and {(r["seed"],r["method"]) for r in rows}==expected
    assert assess(rows)==audit["assessment"]
    losses = defaultdict(list)
    artifacts = CACHE / "paid"
    artifacts.mkdir(exist_ok=True,mode=0o700)
    error, nsets = 0.,0
    for record in rows:
        name,seed = record["method"],record["seed"]
        data = full if name in UPPER else train
        assert record["full_supervision"]==(name in UPPER)
        assert record["cost"]==cost(name)
        assert record["updates"]==math.ceil(len(data)/run.BATCH)*frozen["epoch"]
        assert 0<record["time"]["p50_ms"]<=record["time"]["p95_ms"] and record["fit_s"]>0
        net,info = run.fit(name,seed,data,frozen["epoch"])
        for k in ("labels","examples","updates","epochs"):
            assert info[k]==record[k]
        raw = encode(net)
        assert hashlib.sha256(raw).hexdigest()==record["sha256"] and len(raw)==record["bytes"]
        path = artifacts/f"{seed}_{name}.bin"
        if not path.exists():
            path.write_bytes(raw)
        assert raw==path.read_bytes()
        model = decode(path.read_bytes())
        assert torch.equal(model.keys,test.items)
        with torch.inference_mode():
            pred, gate = model(test.x,inspect=True)
            assert torch.equal(pred,net(test.x))
            arr = artifacts/f"{seed}_{name}.npy"
            if not arr.exists():
                np.save(arr,pred.numpy(),allow_pickle=False)
            assert sha(arr)==record["logit_sha256"]
            assert np.array_equal(np.load(arr,allow_pickle=False),pred.numpy())
            error = max(error,delta(independent_scores(test,pred),record["metrics"]))
            losses[name].append(held_losses(test,pred))
            nsets += 1
            assert set(record["ablations"])==({"task","region","both"} if name=="mirror" else set())
            for key,summary in record["ablations"].items():
                z, other = model(test.x,key,inspect=True)
                repeat = dict(metrics=independent_scores(test,z),
                         mean_gate_tv=float((gate-other).abs().sum(-1).mean()*.5),
                         mean_p_change=float((pred.sigmoid()-z.sigmoid()).abs().mean()))
                error = max(error,delta(repeat,summary))
                nsets += 1
    repeated = bootstrap(test,losses)
    assert delta(repeated,audit["bootstrap"]) < 1e-12
    for m,row in repeated["loss"].items():
        direct = lambda method: np.mean([r["metrics"]["held"]["loss"] for r in rows if r["method"]==method])
        assert abs(row["delta"] - (direct("mirror")-direct(m))) < 1.e-12
    assert error < 1e-12
    command = [sys.executable,"-B","-m","unittest","discover","-s","tests","-v"]
    result = subprocess.run(command,cwd=ROOT,text=True,capture_output=True,check=True)
    print(result.stderr)
    tests = sum(x.endswith(" ... ok") for x in result.stderr.splitlines())
    assert tests>=9
    return dict(experiment_id=P["experiment_id"],commit=frozen["source_commit"],
                decision=audit["assessment"]["decision"],tests=dict(
                    command="python -B -m unittest discover -s tests -v",passed=tests,failed=0),
                freeze_sha256=sha(run.FREEZE),evidence_sha256=sha(run.AUDIT),
                serialization=dict(roundtrip_checked=True,byte_exact=True,sets=len(rows),
                                   matched_after_retraining=len(rows),max_logit_error=0),
                metric_replay=dict(checked=True,max_difference=error,sets=nsets,cells=nsets*9,
                   reducer="Explicit positive-negative pairs with half ties and stable logistic identity"),
                fresh_split_integrity_checked=True,bootstrap_replayed=True,
                notes=["No interaction appears across splits. Primary methods see only six cells.",
                       "Two fully supervised controls use all training labels. No audit interactions trained.",
                       "Five seeds, one panel. CPU timings are recorded observations."])


if __name__=="__main__":
    run.init()
    result = verify()
    run.save(ROOT/"VERIFICATION.json",result)
    print(json.dumps(result,indent=2))
