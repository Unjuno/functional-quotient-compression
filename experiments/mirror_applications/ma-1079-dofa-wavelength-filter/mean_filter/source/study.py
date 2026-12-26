"""Paired two-spectrum run on new sites. Immutable, single-use after freeze."""
from time import perf_counter, perf_counter_ns
import csv
import gc
import numpy as np
import torch

from common import get, check, write, setup, read, dump
from shared import DEST as HEAD_FILES, LISTS, load_pair, SPEC as MAT
from fresh import reserve
from moment import (LOG, HERE, TARGET, NAMES, matched, load_models, sealed,
                    coefficient, spatial_direction)
from outcome import paired, summary
from spatial import pixels, standardize
from probe import metrics, scores
from model import features
from factors import relative
from timing import macs, trunk_macs


def generator_macs(name, k):
    if name=="rank9":
        return macs("rank_r",9,k)
    ref = {"rank8":"rank_r","rank11":"rank_equal","free":"ls_map"}
    key = name.split("_")[0]
    return macs(ref.get(key,key),8,k) + (128*768*k if "_" in name else 0)


def load_heads():
    a = matched()
    result = {}
    for k in "CD":
        result[k] = {}
        for s, h in a["heads"].items():
            row=h[k]
            result[k][s]=read(check(HEAD_FILES/row["file"], row["sha256"]))[0]
    d = a["instructions"]["matched"]
    mapping = get(check(HEAD_FILES/d["file"],d["sha256"]))
    assert mapping["lists_nm"] == LISTS
    return result,a["overhead"]["matched"] + a["trunk"]["bytes"]


def timings(gens, nm, trunk, x, head, seed):
    base = np.random.default_rng(seed).permutation(NAMES).tolist()
    out = {m:{} for m in NAMES}
    for tag,n in [("generator",21),("batch16",9)]:
        traces={m:[] for m in NAMES}
        for rep in range(-3,n):
            for i in range(len(base)):
                key=base[(i+rep)%len(base)]
                gen=gens[key]
                t=perf_counter_ns()
                kernel=gen(nm)
                if tag=="batch16":
                    y=scores(trunk(x,*kernel),head)
                dt=perf_counter_ns()-t
                del kernel
                if tag=="batch16":
                    del y
                if rep>=0:
                    traces[key].append(dt)
        for m,times in traces.items():
            ms=np.array(times)*1e-6
            out[m][tag] = dict(median_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),
                                ns=times)
    return out, base


def core(result):
    fields=("condition,world_or_seed,method,serialized_bytes,train_tokens_or_examples,"
            "optimizer_updates,active_compute_proxy,wall_time_s,primary_metric,primary_value,"
            "secondary_metric,secondary_value,status_note")
    with (HERE/"RESULTS_CORE.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(fields.split(","))
        for k,v in result["lists"].items():
            for name,r in v["methods"].items():
                for s,quality in r["scores"].items():
                    w.writerow(["E."+k,s,name,r["bytes"],0,0,r["mac_batch16"],r["sweep_s"],
                                "accuracy",quality["accuracy"],"macro_f1",quality["macro_f1"],
                                "Both heads charged. Paired new locations. Frozen heads inherited from AM-02."])


def collect(k, raw, panel, stats, gens, trunk, heads, files, shared):
    nm=LISTS[k]
    x=standardize(raw,MAT["data"][k],stats)
    y=torch.from_numpy(panel.labels)
    part=dict(nm=nm,methods={},max_moment_error=0.)
    correct={}
    for m in NAMES:
        g=gens[m]
        weight,b=g(nm)
        z,sec=features(trunk,x,(weight,b))
        assert torch.isfinite(z).all()
        if m=="native":
            ref,ref_weight,ref_b=z,weight,b
        if m=="compiled":
            assert torch.equal(z,ref)
        assert torch.equal(b,ref_b)
        error=None
        if "_" in m:
            sign=spatial_direction(g.spec["direction"]).double()
            def moment(a):
                return coefficient(a.double().reshape(len(nm),256,768),sign)
            error=float((moment(weight)-moment(ref_weight)).abs().max())
            part["max_moment_error"]=max(part["max_moment_error"],error)
        predictions={}
        hits=[]
        for s,h in heads.items():
            v=scores(z,h)
            p=v.argmax(1)
            r=metrics(v,y)
            r["agreement"]=float((p==scores(ref,h).argmax(1)).double().mean())
            hits.append((p==y).numpy())
            predictions[s]=r
        correct[m]=np.stack(hits)
        artifact=dump(TARGET/f"E-{k}-{m}.st",dict(z=z,y=y),list_id=k,generator=m)
        cost=generator_macs(m,len(nm))
        part["methods"][m]=dict(scores=predictions,kernel=relative(weight,ref_weight),
            feature=relative(z,ref),moment_error=error,sweep_s=sec,bytes=files[m]["bytes"]+shared,
            mac_batch16=cost+16*trunk_macs(len(nm)),generator_mac=cost,artifact=artifact,
            scratch_filter_bias_bytes=(weight.numel()+b.numel())*4)
        print(k,m,round(sec,2),"s",flush=True)
    part["intervals"]=paired(correct,panel.cells,107991)
    gc.collect()
    part["timing"],part["clock_order"]=timings(gens,nm,trunk,x[:16],next(iter(heads.values())),107992+int(k=="D"))
    return part


@torch.inference_mode()
def run():
    t=perf_counter()
    state=get(LOG/"PREPARED.json")
    models=load_models(state["files"],TARGET)
    (trunk,stats,_),_=load_pair()
    heads,shared=load_heads()
    marker=sealed(open_now=True)
    p,dist=reserve()
    print(p.facts(),dist,flush=True)
    result=dict(experiment_id="MA-1079",amendment="AM-04",marker=marker,sites=p.facts(),extra=dist,
                files=state["files"],shared=shared,lists={})
    raw=pixels(p)
    for k in "CD":
        a=collect(k,raw,p,stats,models,trunk,heads[k],state["files"],shared)
        write(TARGET/("measured-"+k+".json"),a)
        result["lists"][k]=a
    result["wall_s"]=perf_counter()-t
    decision=summary(result)
    core(result)
    write(LOG/"AUDIT.json",result)
    write(LOG/"DECISION.json",decision)
    print(decision["decision"],decision["orthogonal_decision"])
    for k,v in decision["lists"].items():
        print(k,v["primary"],v["secondary"])


if __name__=="__main__":
    setup()
    run()
