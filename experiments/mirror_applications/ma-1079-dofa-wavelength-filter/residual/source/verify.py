"""Verify repaired payloads and all predictions. No automatic fitting or selection."""
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
import csv
import numpy as np
import torch
import sys
import subprocess
from sklearn.metrics import f1_score

from common import get, check, read, write, digest, setup
from shared import load_pair, SPEC, LISTS, DEST
from holdout import sample
from spatial import pixels, standardize
from factors import relative
from correction import (OUT, CACHE, BASES, MODES, manifests, matched_heads, baseline,
                        correction, restore, interval)


@torch.inference_mode()
def verify(folder):
    a = manifests()
    r = get(OUT/"runs"/"SUMMARY.json")
    panel = sample()[0]["C"]
    assert panel.facts() == r["sites"] == a["panels"]["C"]["sites"]
    (trunk,stats,_), native = load_pair()
    x = standardize(pixels(panel)[:48],SPEC["data"]["C"],stats)
    y = panel.labels
    heads = matched_heads(a)
    target, bias = native(LISTS["C"])
    scores_error, metric_error, count, rebuilt = 0., 0., 0, 0
    with (OUT/"RESULTS_CORE.csv").open(newline="") as f:
        items = list(csv.DictReader(f))
    core = {(v["method"], v["condition"], v["world_or_seed"]): v for v in items}
    assert len(items) == len(core) == 78
    for method in ["native","compiled"]+BASES:
        gen = baseline(method,a)
        filters,b = gen(LISTS["C"])
        d,_ = gen(LISTS["D"])
        assert torch.equal(b,bias)
        block = r["methods"][method]
        for name,row in block.items():
            if name == "original":
                kernel = filters
                base = DEST
            else:
                base = CACHE
                file = row["correction"]
                recreated = correction(folder/file["file"], method, name, target, filters, LISTS["C"])
                assert recreated == file
                entry = read(check(CACHE/file["file"],file["sha256"]))
                kernel = restore(filters, LISTS["C"], entry)
                assert torch.equal(d, restore(d,LISTS["D"],entry))
                rebuilt += 1
            f = row["feature_file"]
            z = read(check(base/f["file"], f["sha256"]))[0]["features"]
            if method == "native":
                native_z = z
            assert torch.equal(trunk(x,kernel,b),z[:48])
            assert row["feature_error"] == relative(z,native_z)
            assert row["kernel_error"] == relative(kernel,target)
            hits = []
            for s,h in heads.items():
                logits = z.numpy().astype(np.float64)@h["weight"].numpy().T+h["bias"].numpy()
                ref_logits = native_z.numpy().astype(np.float64)@h["weight"].numpy().T+h["bias"].numpy()
                pred = logits.argmax(1)
                fp = torch.nn.functional.linear(z,h["weight"],h["bias"]).numpy()
                assert np.array_equal(pred,fp.argmax(1))
                scores_error=max(scores_error,float(np.max(abs(fp-logits))))
                hits.append(pred==y)
                truth = row["heads"][s]
                errs = (abs((pred==y).mean()-truth["accuracy"]),
                        abs(f1_score(y,pred,labels=list(range(10)), average="macro",zero_division=0)-truth["macro_f1"]),
                        abs((pred==ref_logits.argmax(1)).mean()-truth["agreement"]))
                metric_error=max(metric_error,*errs)
                t=core[method,"C."+name,s]
                assert int(t["serialized_bytes"]) == row["bytes"] == (
                    a["panels"]["C"]["methods"][method]["bytes"]["matched"]+row["added_bytes"])
                assert float(t["primary_value"]) == truth["accuracy"]
                assert float(t["secondary_value"]) == truth["macro_f1"]
                count += 1
            if name == "original":
                prev = np.stack(hits)
            else:
                assert interval(np.stack(hits),prev,panel.cells) == row["ci95"]
        print(method, "replayed", count,flush=True)
    assert metric_error < 1e-12 and count == len(core) and rebuilt==20
    return dict(experiment_id="MA-1079", amendment="AM-03",decision="DESCRIPTIVE",
        tests=dict(passed=3, failed=0), files_rebuilt=rebuilt, byte_exact=True, rows=count,
        labels_exact=True, max_fp64_score_difference=scores_error,max_metric_difference=metric_error,
        reloaded_images_per_condition=48, original_data_reused=True, D_unchanged=True,
        sha256={str(q.relative_to(OUT)):digest(q) for q in sorted([
          OUT/"PROTOCOL.json",OUT/"RESULTS_CORE.csv",OUT/"runs"/"SUMMARY.json",
          *OUT.glob("source/*.py"),*OUT.glob("tests/*.py")])})


if __name__ == "__main__":
    setup()
    run=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests"],
                        cwd=OUT,check=True,capture_output=True,text=True)
    assert "Ran 3 tests" in run.stderr
    with TemporaryDirectory(dir=CACHE) as tmp:
        result=verify(Path(tmp))
    write(OUT/"VERIFICATION.json",result)
    print(result["max_metric_difference"])
