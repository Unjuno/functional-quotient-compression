"""Sequential CPU comparisons. Development blocks may run separately before freeze."""
import hashlib
import json
import sys
import time

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from panels import P,ROOT,CACHE,DEV,FREEZE,AUDIT,PANELS,NAMES,sha,hashes,git,init
from panels import dataset,prepare,environment,save,frozen
from tables import Predictor,encode,decode,address_stats,compute
from scoring import summary,predict,quality,development_selection,decide,slices,bootstrap
from fit import batches,BATCH

assert BATCH==P["training"]["batch"]


def fingerprint(z):
    return hashlib.sha256(z.numpy().astype("<f4",copy=False).tobytes()).hexdigest()


def fit(name,seed,train,epochs,dev=None):
    torch.manual_seed(seed)
    start = time.perf_counter()
    m = Predictor.build(name,train)
    if name!="prior":
        opt = torch.optim.Adam(m.parameters(),lr=.003 if name=="dhe" else .01)
    wall = time.perf_counter()-start
    history = {}
    updates = 0
    epochs_to_check = [0] if name=="prior" else P["training"]["epochs"]
    assert epochs in epochs_to_check
    for ep in ([0] if epochs==0 else range(1,epochs+1)):
        start = time.perf_counter()
        if ep:
            m.train()
            for idx in batches(len(train),seed,ep):
                opt.zero_grad(set_to_none=True)
                loss = binary_cross_entropy_with_logits(m(train.x[idx]),train.y[idx])
                loss.backward()
                opt.step()
                updates += 1
        m.eval()
        if ep==epochs or dev is not None and ep in epochs_to_check:
            m.refresh()
        wall += time.perf_counter()-start
        if dev is not None and ep in epochs_to_check:
            scores = predict(m,dev)
            raw = encode(m)
            assert torch.equal(scores,predict(decode(raw),dev))
            history[str(ep)] = dict(**summary(dev.y.numpy(),scores.numpy()),seconds=wall,updates=updates,
                                    examples=len(train)*max(1,ep),bytes=len(raw),
                                    sha256=hashlib.sha256(raw).hexdigest(),logit_sha256=fingerprint(scores))
    return m,dict(epochs=epochs,train_s=wall,updates=updates,examples=len(train)*max(epochs,1),history=history)


def development(panel,seed):
    assert not (DEV.exists() or FREEZE.exists() or AUDIT.exists())
    w = next(w for w in PANELS if w["name"]==panel)
    assert seed in P["development"]["worlds_or_seeds"]
    stamp = hashes()
    folder = CACHE/f"development_{panel}_{seed}"
    folder.mkdir(mode=0o700,exist_ok=True)
    train,dev,meta = dataset(w,"dev")
    slices(train,dev)
    for name in NAMES:
        dest = folder/(name+".json")
        if dest.exists():
            old = json.loads(dest.read_text())
            assert old["files"]==stamp and old["parts"]==meta
            continue
        m,info = fit(name,seed,train,0 if name=="prior" else max(P["training"]["epochs"]),dev)
        row = dict(panel=panel,seed=seed,name=name,address=address_stats(m),**info)
        save(dest,dict(files=stamp,parts=meta,record=row))
        print(panel,seed,name,round(info["train_s"],2),flush=True)


def combine():
    assert not (DEV.exists() or FREEZE.exists() or AUDIT.exists())
    records,parts = [],{}
    stamp = hashes()
    for w in PANELS:
        panel = w["name"]
        train,dev,meta = dataset(w,"dev")
        parts[panel] = meta
        for seed in P["development"]["worlds_or_seeds"]:
            for name in NAMES:
                path = CACHE/f"development_{panel}_{seed}"/(name+".json")
                obj = json.loads(path.read_text())
                assert obj["files"]==stamp and obj["parts"]==meta
                r = obj["record"]
                assert (r["panel"],r["seed"],r["name"])==(panel,seed,name)
                records.append(r)
    selected = development_selection(records)
    save(DEV,dict(experiment_id="MA-1073",audit_opened=False,records=records,parts=parts,files=stamp,
                  selection=selected,environment=environment()))
    print(json.dumps(selected,indent=2))


def freeze():
    assert not (FREEZE.exists() or AUDIT.exists() or (CACHE/"paid").exists())
    dev = json.loads(DEV.read_text())
    assert dev["files"]==hashes() and not dev["audit_opened"]
    assert dev["selection"]==development_selection(dev["records"])
    for k in hashes():
        file = (ROOT/k).resolve().relative_to(ROOT.parents[2]).as_posix()
        assert git("hash-object",k)==git("rev-parse","HEAD:"+file)
    assert git("hash-object","runs/development.json")==git("rev-parse","HEAD:./runs/development.json")
    for w in PANELS:
        assert not (CACHE/(w["name"]+"_audit.npy")).exists()
    save(FREEZE,dict(experiment_id="MA-1073",amendment="AM-01",audit_opened=False,
                     files=hashes(),source_commit=git("rev-parse","HEAD"),development_sha256=sha(DEV),
                     environment=environment(),seeds=P["fresh"]["worlds_or_seeds"],**dev["selection"]))


@torch.inference_mode()
def timing(models,test,seed):
    x = test.x[(torch.arange(512)+seed*127)%len(test)]
    names = list(models)
    times = {name:[] for name in names}
    for turn in range(56):
        k = (turn+seed)%len(names)
        for name in names[k:]+names[:k]:
            start = time.perf_counter_ns()
            models[name](x)
            elapsed = (time.perf_counter_ns()-start)*1e-6
            if turn>=8:
                times[name].append(elapsed)
    return {name:dict(p50_ms=float(np.median(t)),p95_ms=float(np.quantile(t,.95)),
                      qps=float(512000/np.mean(t)),batch=512,repeats=len(t)) for name,t in times.items()}


def deploy(m,test,subsets,path):
    raw = encode(m)
    assert not path.exists()
    path.write_bytes(raw)
    server = decode(path.read_bytes())
    scores = predict(server,test)
    assert torch.equal(scores,predict(m,test)) and torch.isfinite(scores).all()
    meta = dict(bytes=path.stat().st_size,sha256=sha(path),logit_sha256=fingerprint(scores),
                metrics=quality(server,test,scores,subsets),address=address_stats(server),
                compute=compute(server.name))
    return server,scores,meta


def audit_block(w,seed,train,test,f):
    panel = w["name"]
    folder = CACHE/"paid"/f"{panel}_{seed}"
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    choice = f["selection"]
    subsets = slices(train,test)
    rows,models,scores = [],{},{}
    for name in NAMES:
        m,info = fit(name,seed,train,f["epochs"][name])
        info.pop("history")
        models[name],scores[name],meta = deploy(m,test,subsets,folder/(name+".bin"))
        item = dict(panel=panel,seed=seed,name=name,**info,**meta)
        rows.append(item)
        save(folder/(name+".json"),item)
        print(panel,seed,name,round(info["train_s"],2),flush=True)
    start = time.perf_counter_ns()
    folded = models[choice].fold()
    fold_ms = (time.perf_counter_ns()-start)*1e-6
    models["folded"],z,meta = deploy(folded,test,subsets,folder/"folded.bin")
    error = float((scores[choice]-z).abs().max())
    times = timing(models,test,seed)
    for item in rows:
        item["time"] = times[item["name"]]
    folded_row = dict(panel=panel,seed=seed,source=choice,name="folded",fold_ms=fold_ms,
                      max_logit_delta=error,within_tolerance=error<=1e-5,time=times["folded"],**meta)
    save(folder/"block.json",dict(records=rows,folded=folded_row))
    return rows,scores,folded_row


def audit():
    assert not AUDIT.exists()
    f = frozen()
    prepare(audit=True)
    records,folds,parts,cis = [],[],{},{}
    for w in PANELS:
        train,test,meta = dataset(w,"audit")
        parts[w["name"]] = meta
        zs = []
        for seed in f["seeds"]:
            block,scores,folded = audit_block(w,seed,train,test,f)
            records.extend(block)
            folds.append(folded)
            zs.append(scores)
        cis[w["name"]] = bootstrap(test,zs,f["selection"])
    outcome = decide(records,f["selection"])
    save(AUDIT,dict(experiment_id="MA-1073",records=records,folded=folds,bootstrap=cis,parts=parts,
                    assessment=outcome,freeze_sha256=sha(FREEZE),environment=environment()))
    print(outcome["decision"])


if __name__=="__main__":
    init()
    if sys.argv[1]=="development":
        development(sys.argv[2],int(sys.argv[3]))
    else:
        {"combine":combine,"freeze":freeze,"audit":audit}[sys.argv[1]]()
