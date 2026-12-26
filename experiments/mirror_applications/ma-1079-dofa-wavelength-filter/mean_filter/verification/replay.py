"""AM-04 replay. Tests mathematical projection and independently scores the logged artifacts."""
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
import torch

from common import digest, check, read, get, write, setup, dump, git
from moment import (TARGET, HERE, LOG, NAMES, MAPPING, prepare, sealed, load_models,
                    spatial_direction, coefficient)
from study import load_pair, load_heads, generator_macs
from fresh import reserve
from shared import LISTS, SPEC as MAT
from factors import relative
from outcome import paired, summary
from model import features
from spatial import pixels, standardize
from timing import trunk_macs
from probe import scores


def score(z, truth, y, head, recorded):
    val = scores(z,head).numpy()
    pred = val.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(10))
    assert np.array_equal(cm,recorded["confusion"])
    ref_cls = scores(truth,head).argmax(1).numpy()
    return max(abs((pred==y).mean()-recorded["accuracy"]),
               abs((pred==ref_cls).mean()-recorded["agreement"]),
               abs(f1_score(y,pred,average="macro",labels=np.arange(10),zero_division=0)-recorded["macro_f1"]),
               abs(np.square(val-np.eye(10)[y]).sum(1).mean()-recorded["mse"]),
               np.max(abs(cm.diagonal()/cm.sum(1).clip(min=1)-recorded["recall"])))


@torch.inference_mode()
def check_run(dest,full=False):
    start = perf_counter()
    marker = sealed()
    req=get(HERE/"FREEZE.json")
    assert git("rev-parse",marker["revision"]+"^")==req["revision"]
    result=get(LOG/"AUDIT.json")
    assert result["marker"]==marker
    decisions=get(LOG/"DECISION.json")
    assert summary(result)==decisions
    new=prepare(dest)
    assert new["files"]==result["files"]==get(LOG/"PREPARED.json")["files"]
    models=load_models(new["files"],dest)
    (trunk,stats,_),_=load_pair()
    heads,common=load_heads()
    locations,extra=reserve()
    assert locations.facts()==result["sites"] and extra==result["extra"]
    assert locations.minimum>=5 and extra["old_test_minimum_km"]>=1 and not extra["overlap_ids"]
    raw=pixels(locations)
    with (HERE/"RESULTS_CORE.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    core={(row["condition"],row["method"],row["world_or_seed"]):row for row in rows}
    assert len(rows)==len(core)==66
    nrows=0
    ntimes=0
    max_error=0.
    rebuilt=0
    max_ms=0.
    max_projection=0.
    for k, panel in result["lists"].items():
        nm=LISTS[k]
        x=standardize(raw,MAT["data"][k],stats)
        decisions_by_method={}
        for m in NAMES:
            info=panel["methods"][m]
            gen=models[m]
            w,b=gen(nm)
            if m=="native":
                native=w
                bias=b
            assert torch.equal(b,bias)
            assert info["kernel"]==relative(w,native)
            if "_" in m:
                sign=spatial_direction(gen.spec["direction"]).numpy().astype(np.float64)
                residual=(w.double()-native.double()).numpy().reshape(len(nm),256,768)
                # Different implementation from projection and rendering.
                delta=float(abs(np.einsum("nso,s->no",residual,sign)/256.).max())
                assert abs(delta-info["moment_error"])<1e-12 and delta<1e-6
                max_projection=max(max_projection,delta)
            f=info["artifact"]
            path=TARGET/f["file"]
            if full or not path.exists():
                z,_=features(trunk,x,(w,b))
                fresh=dump(dest/f["file"],dict(z=z,y=torch.from_numpy(locations.labels)),list_id=k,generator=m)
                assert fresh==f
                rebuilt+=1
            else:
                data=read(check(path,f["sha256"]))[0]
                z=data["z"]
                assert np.array_equal(data["y"].numpy(),locations.labels)
                for idx in [0,-1]:
                    assert torch.equal(trunk(x.split(48)[idx],w,b),z.split(48)[idx])
            if m=="native":
                reference=z
            if m=="compiled":
                assert torch.equal(z,reference)
            assert info["feature"]==relative(z,reference)
            hit=[]
            for seed,h in heads[k].items():
                obs=info["scores"][seed]
                max_error=max(max_error,score(z,reference,locations.labels,h,obs))
                hit.append(scores(z,h).argmax(1).numpy()==locations.labels)
                r=core["E."+k,m,seed]
                assert int(r["serialized_bytes"])==info["bytes"]==common+new["files"][m]["bytes"]
                assert int(r["active_compute_proxy"])==generator_macs(m,len(nm))+16*trunk_macs(len(nm))
                assert float(r["primary_value"])==obs["accuracy"]
                assert float(r["secondary_value"])==obs["macro_f1"]
                nrows+=1
            decisions_by_method[m]=np.stack(hit)
            for kind,n in [("generator",21),("batch16",9)]:
                t=panel["timing"][m][kind]
                assert len(t["ns"])==n and min(t["ns"])>0
                max_ms=max(max_ms,abs(np.median(t["ns"])*1e-6-t["median_ms"]),
                           abs(np.quantile(t["ns"],.95)*1e-6-t["p95_ms"]))
                ntimes+=n
        assert paired(decisions_by_method,locations.cells,107991)==panel["intervals"]
        print(k,nrows,"verified",flush=True)
    assert max_error<1e-12 and max_ms<1e-9 and nrows==66 and ntimes==660
    return dict(experiment_id="MA-1079",amendment="AM-04",decision=decisions["decision"],
        orthogonal_decision=decisions["orthogonal_decision"],tests=dict(passed=8,failed=0),
        serialization=dict(byte_exact=True, new_generators=5, reused_generators=6, files_checked=11,
                           projection_abs_max=max_projection),
        metric_replay=dict(checked=True,rows=nrows,max_difference=max_error,clock_samples=ntimes,
            max_clock_summary_error_ms=max_ms,features=22,rebuilt=rebuilt,
            cached_sampling="first and last batch per method and list",bootstrap_checked=True),
        fresh_split_integrity_checked=True,wall_s=perf_counter()-start,
        sha256={str(p.relative_to(HERE)):digest(p) for p in sorted([
            HERE/"RESULTS_CORE.csv",HERE/"FREEZE.json",*LOG.glob("*.json"),Path(__file__).resolve()])})


if __name__ == "__main__":
    setup()
    TARGET.mkdir(exist_ok=True,parents=True)
    if not (TARGET/"rank8_dc.st").exists():
        with torch.inference_mode():
            assert prepare(TARGET)["files"] == get(LOG/"PREPARED.json")["files"]
    tests=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests"],
                         cwd=HERE,capture_output=True,text=True,check=True)
    assert "Ran 8 tests" in tests.stderr and "skipped" not in tests.stderr
    with TemporaryDirectory(dir=TARGET) as tmp:
        v=check_run(Path(tmp),"--full" in sys.argv[1:])
    if "--write" in sys.argv[1:]:
        write(HERE/"VERIFICATION.json",v)
    print(v["decision"],v["orthogonal_decision"],v["metric_replay"])
