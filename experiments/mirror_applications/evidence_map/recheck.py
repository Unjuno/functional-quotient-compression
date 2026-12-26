"""Focused checks on extracted, pinned historical trees. No original files are edited."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def module(folder, filename):
    spec = importlib.util.spec_from_file_location("experiment", folder/"source"/filename)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def posterior(root):
    """Decode the modes from the actual byte arrays. Never consult a cached mode matrix for scoring."""
    run = module(root,"run.py")
    rows = read_table(root/"FRESH_RESULTS.csv")
    worst = 0.
    metrics = ("nll","brier","ece_10","accuracy","pairwise_disagreement")
    for r in rows:
        a = run.world(int(r["world"]))
        method = r["method"]
        payload = run.pack(method,a)
        assert len(payload)==int(r["serialized_bytes"]) and digest(payload)==r["payload_sha256"]
        meta, arrays = run.load(payload)
        assert meta["method"]==method
        if method=="independent_vectors":
            w = arrays[1]
        elif method=="single_shared":
            w = arrays[0][None,:]
        else:
            code = arrays[1]
            c,s = ((np.cos(code[:,0]),np.sin(code[:,0])) if method=="mirror_phase" else code.T)
            w = np.repeat(arrays[0][None,:],len(c),0)
            x,y = arrays[0][:2]
            w[:,0],w[:,1] = c*x-s*y, s*x+c*y
        decoded = dict(a,base=arrays[0],weights=arrays[-1],wm=w)
        scores = run.predictions(method,decoded,r["split"])
        worst = max(worst,max(abs(x-float(r[k])) for k,x in zip(metrics,scores)))
    assert len(rows)==24
    return dict(rows=len(rows),all_hashes_match=True,metric_max_difference=worst,
                original_tolerance=1e-12,within_tolerance=worst<1e-12)


def mimo(root):
    run = module(root,"run.py")
    rows = read_table(root/"FRESH_RESULTS.csv")
    replay = []
    for r in rows:
        a = run.world(int(r["world"]))
        method = r["method"]
        state,_,_ = run.train(a,method)
        w = run.build(method,state)
        payload = run.pack(method,a,state)
        assert len(payload)==int(r["serialized_bytes"])
        vals = run.metrics(method,a,w)
        names = ("nll","brier","ece_10","accuracy","member_logit_correlation","pairwise_disagreement")
        diff = max(abs(y-float(r[k])) for k,y in zip(names,vals))
        replay.append(dict(world=r["world"],method=method,bytes=len(payload),sha256=digest(payload),
                     hash_match=digest(payload)==r["payload_sha256"],max_abs_difference=diff,
                     disagreement=vals[-1],nll=vals[0]))
    assert len(replay)==12
    return dict(rows=len(replay),hash_matches=sum(x["hash_match"] for x in replay),
                max_abs_difference=max(x["max_abs_difference"] for x in replay),records=replay)


def temporal(root):
    run = module(root,"experiment.py")
    rows = read_table(root/"RESULTS_CORE.csv")
    differences = []
    for r in rows:
        seed,kind = r["world"].split("-")
        _,mrr,h1,size,sha,n,_,_,steps = run.train_one(
            r["method"],int(seed),kind=="aligned",eval_times=[10,11])
        assert (n,size,steps)==tuple(int(r[k]) for k in ("train_examples","serialized_bytes","updates"))
        differences.append((abs(float(r["filtered_mrr"])-mrr),abs(float(r["hits1"])-h1),
                            sha==r["notes"].split("=")[1]))
    assert len(rows)==30
    return dict(rows=len(rows),sizes_all_match=True,hash_matches=sum(x[2] for x in differences),
                metric_max_difference=max(max(d[:2]) for d in differences))


def kv(root):
    run = module(root,"run.py")
    rows = read_table(root/"RESULTS_CORE.csv")
    replay = [r for s in run.SEEDS for r in run.run(s)]
    assert len(rows)==len(replay)
    worst = 0.
    for r,x in zip(rows,replay):
        assert (r["method"],int(r["world"]))==(x["method"],x["world"])
        assert int(r["serialized_bytes"])==x["serialized_bytes"]
        key = "heldout_nmse" if "heldout_nmse" in x else "attention_output_nmse"
        worst = max(worst,abs(float(r[key])-float(x[key])))
    return dict(rows=len(rows),metric_max_difference=worst,sizes_all_match=True,
                limit="Compares the recorded scorer, which can use higher precision than serialized tensors.")


def load(path,n,sha):
    import torch
    assert path.stat().st_size==n and digest(path.read_bytes())==sha
    return torch.load(path,weights_only=True,map_location="cpu")


def gate_group(root):
    """Keep the original 1e-10 criterion and count every violation instead of stopping at the first."""
    import torch
    sys.path.insert(0,str(root/"source"))
    import model
    import run_experiment
    raw = json.loads((root/"source/development_raw.json").read_text())
    libraries = {}
    for x in raw["libraries"]:
        obj = load(root/x["path"],x["bytes"],x["sha256"])
        libraries[x["seed"],x["rho"],x["method"],x["rank"]] = obj
    diffs, drift = [], []
    for r in raw["rows"]:
        s,rho,method,rank,task = [r[k] for k in ("seed","rho","method","rank","task_id")]
        filename = f"cond_seed{s}_rho{rho}_{method}_r{rank}_task{task}.pt"
        condition = load(root/"source/artifacts"/filename,r["condition_state_bytes"],r["condition_state_sha256"])
        assert condition["task_id"]==task
        pred = run_experiment.predict(libraries[s,rho,method,rank],method,task)
        direct = libraries[s,rho,"independent",0]["angles"][task]
        target = model.make_tasks(s,rho)[0][task]
        drift.append(float((direct-target).abs().max()))
        u = model.unitary(pred.double().numpy())
        score,_ = model.unitary_metrics(model.unitary(target.numpy()),u)
        diffs.append(abs(score-r["process_fidelity"]))
    assert len(diffs)==204 and len(libraries)==102
    return dict(rows=len(diffs),verified_artifacts=len(diffs)+len(libraries),
                max_target_error=max(drift),metric_max_difference=max(diffs),
                original_tolerance=1e-10,violations=sum(x>1e-10 for x in diffs))


def unet_residual(root):
    """Only the saved residual control problem. The external UNet forward is outside this check."""
    import torch
    from torch.nn.functional import avg_pool2d, conv2d
    d = json.loads((root/"source/development_raw.json").read_text())
    library = {}
    for x in d["libraries"]:
        m = load(root/x["artifact"],x["adapter_payload_bytes"],x["adapter_sha256"])
        assert m["base_unet_sha256"]==d["base_unet_sha256"] and m["base_unet_bytes"]==d["base_unet_bytes"]
        library[x["seed"],x["rho"],x["method"],x["rank"]] = m
    def conv(x,k):
        return conv2d(x,k,padding=1)
    errors = []
    for r in d["results"]:
        seed,rho,m,rank,i = [r[k] for k in ("world_or_seed","rho","method","rank","condition_id")]
        obj = library[seed,rho,m,rank]
        path = root/"source/artifacts"/f"tmp_condition_seed{seed}_rho{rho}_{m}_r{rank}_c{i}.pt"
        condition = load(path,r["marginal_condition_payload_bytes"],r["condition_payload_sha256"])
        assert condition["condition_id"]==i
        g = torch.Generator().manual_seed(seed+int(rho*10000))
        base = torch.randn(4,3,3,3,generator=g)*.10
        shared = torch.randn(3,4,3,3,3,generator=g)*.07
        private = torch.randn(8,4,3,3,3,generator=g)*.07
        coeff = torch.randn(8,3,generator=g)
        k = base+rho*(torch.einsum("r,roihw->oihw",coeff[i],shared)+private[i])
        g = torch.Generator().manual_seed(seed*1000000+int(rho*100000)+i)
        z = torch.randn(128,3,8,8,generator=g)
        yy,xx = torch.meshgrid(torch.linspace(-1,1,8),torch.linspace(-1,1,8),indexing="ij")
        coords = torch.stack([xx,yy,torch.sin(3*xx+yy)]).unsqueeze(0)
        x = (.55*avg_pool2d(z,3,1,1)+.25*z+.2*coords).contiguous()
        target = conv(x,k)
        if m=="no_control":
            got = torch.zeros_like(target)
        elif m in ("hard_shared","independent"):
            got = conv(x,obj["kernel"] if m=="hard_shared" else obj["kernels"][i])
        else:
            got = conv(x,obj["mean"])
            for a,b in zip(obj["codes"][i],obj["basis"]):
                got = got+float(a)*conv(x,b)
            if m=="mirror_private":
                resid = torch.zeros(108)
                resid[obj["private_indices"][i]] = obj["private_values"][i]
                got = got+conv(x,resid.reshape(4,3,3,3))
        errors.append(abs(float((got-target).square().mean())-r["primary_value"]))
    assert len(errors)==180 and len(library)==90
    return dict(rows=len(errors),verified_artifacts=len(library)+len(errors),
                metric_max_difference=max(errors),original_tolerance=1e-8,
                violations=sum(x>1e-8 for x in errors),external_base_replayed=False)


CHECKS = {350:posterior,352:mimo,583:kv,585:kv,586:kv,760:unet_residual,1018:gate_group,1120:temporal}

if __name__=="__main__":
    key = int(sys.argv[1])
    folder = Path(sys.argv[2]).resolve()
    assert folder.name.startswith(f"ma-{key}-")
    outcome = CHECKS[key](folder)
    print(json.dumps(dict(id=f"MA-{key}",numpy=np.__version__,**outcome),sort_keys=True,indent=2))
