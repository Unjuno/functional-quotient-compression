"""Descriptive filter interventions on C. No retraining or fresh observations."""
from time import perf_counter
import csv
import numpy as np
import torch

from common import dump, read, get, check, write, setup
from factors import relative
from shared import load_pair, SPEC, LISTS, DEST
from holdout import sample
from spatial import pixels, standardize
from model import features
from probe import scores, metrics
from timing import macs, trunk_macs
from correction import (OUT, CACHE, BASES, MODES, manifests, matched_heads, baseline,
                        correction, restore, interval)


def stats(z, heads, y, ref):
    res, hits = {}, []
    for s,h in heads.items():
        t = scores(z,h)
        a = metrics(t,y)
        hits.append((t.argmax(1)==y).numpy())
        res[s] = dict(accuracy=a["accuracy"],macro_f1=a["macro_f1"],
                      agreement=float((t.argmax(1)==scores(ref,h).argmax(1)).double().mean()))
    avg = {k:float(np.mean([v[k] for v in res.values()])) for k in ("accuracy","macro_f1","agreement")}
    return res,avg,np.stack(hits)


def original_features(row):
    f = row["artifact"]
    return read(check(DEST/f["file"], f["sha256"]))[0]["features"]


def summary_table(result):
    fields = ("condition,world_or_seed,method,serialized_bytes,train_tokens_or_examples,"
              "optimizer_updates,active_compute_proxy,wall_time_s,primary_metric,primary_value,"
              "secondary_metric,secondary_value,status_note")
    with (OUT/"RESULTS_CORE.csv").open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(fields.split(","))
        for m, variants in result["methods"].items():
            for name,v in variants.items():
                for seed,row in v["heads"].items():
                    w.writerow(["C."+name,seed,m,v["bytes"],0,0,v["macs"],v["sweep_s"],
                                "accuracy",row["accuracy"],"macro_f1",row["macro_f1"],
                                "Descriptive. Unmodified features and clocks reused from AM-02."])


@torch.inference_mode()
def main():
    tic = perf_counter()
    report = manifests()
    panel = sample()[0]["C"]
    assert panel.facts()==report["panels"]["C"]["sites"]
    CACHE.mkdir(parents=True,exist_ok=True)
    heads = matched_heads(report)
    (trunk, preprocessing, _), native = load_pair()
    x = standardize(pixels(panel),SPEC["data"]["C"],preprocessing)
    y = torch.from_numpy(panel.labels)
    nm = LISTS["C"]
    prior = report["panels"]["C"]["methods"]
    truth = original_features(prior["native"])
    accuracy = stats(truth,heads,y,truth)[1]["accuracy"]
    target,b = native(nm)
    results = dict(experiment_id="MA-1079",amendment="AM-03",sites=panel.facts(),methods={})
    for name in ["native","compiled"]+BASES:
        parent = prior[name]
        gen = baseline(name, report)
        bank,bias = gen(nm)
        assert torch.equal(b,bias)
        D = gen(LISTS["D"])[0]
        z = original_features(parent)
        seedrows,avg,hit = stats(z,heads,y,truth)
        total = parent["bytes"]["matched"]
        proxy = macs(name,8,len(nm)) + len(x)*trunk_macs(len(nm))
        result = dict(original=dict(bytes=total, heads=seedrows, means=avg, macs=proxy, added_bytes=0,
            kernel_error=relative(bank,target), feature_error=relative(z,truth),
            sweep_s=parent["sweep_s"], feature_file=parent["artifact"]))
        if name in BASES:
            for mode in MODES:
                start = perf_counter()
                location = CACHE/(name+"-"+mode+".st")
                extra = correction(location,name,mode,target,bank,nm)
                materialize_s = perf_counter()-start
                paid = read(check(location, extra["sha256"]))
                # A C-specific exception must never modify D.
                assert torch.equal(restore(D,LISTS["D"],paid),D)
                start = perf_counter()
                raw, bias = gen(nm)
                kernel = restore(raw, nm, paid)
                generate_s = perf_counter()-start
                f, sec = features(trunk,x,(kernel,bias))
                artifact = dump(CACHE/(name+"-"+mode+"-features.st"),dict(features=f),
                                base=name,method=mode)
                rows, means, pairs = stats(f,heads,y,truth)
                gain = means["accuracy"]-avg["accuracy"]
                gap = accuracy-avg["accuracy"]
                ratio = gain/gap if gap >= .03 else None
                extra_mac = 256*768*int(mode[4:]) if mode.startswith("rank") else 0
                result[mode] = dict(heads=rows,means=means,macs=proxy+extra_mac,added_bytes=extra["bytes"],
                                    bytes=total+extra["bytes"],correction=extra,feature_file=artifact,
                                    gain=gain,gap_fraction=ratio,ci95=interval(pairs,hit,panel.cells),
                                    materialize_s=materialize_s,generation_s=generate_s,sweep_s=sec,
                                    kernel_error=relative(kernel,target),feature_error=relative(f,truth))
                print(name,mode,extra["bytes"],round(means["accuracy"],6),flush=True)
        results["methods"][name]=result
        write(CACHE/(name+".json"),result)
    results["wall_s"]=perf_counter()-tic
    write(OUT/"runs"/"SUMMARY.json",results)
    summary_table(results)


if __name__ == "__main__":
    setup()
    main()
