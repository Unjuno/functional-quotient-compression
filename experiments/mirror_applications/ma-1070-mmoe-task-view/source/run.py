"""AM-01 development, freeze, and one-time evaluation. Run from the experiment directory."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F

import events
from inputs import FILES, sha
from model import METHODS, MMoE, payload, restore, cost

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DEV = RUNS / "development.json"
FREEZE = ROOT / "FRESH_FREEZE.json"
AUDIT = RUNS / "audit.json"
P = json.loads((ROOT / "PROTOCOL.json").read_text())
TARGETS = P["data"]["labels"]
BATCH = P["training"]["batch"]


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def environment():
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                cpu=next((s.split(":", 1)[1].strip() for s in
                          Path("/proc/cpuinfo").read_text().splitlines()
                          if s.startswith("model name")), platform.machine()),
                threads=torch.get_num_threads())


def train_epoch(model, optimizer, tr, seed, epoch):
    order = torch.randperm(len(tr), generator=torch.Generator().manual_seed(seed + epoch * 313))
    model.train()
    start = time.perf_counter()
    for idx in order.split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(tr.x[idx]), tr.y[idx])
        loss.backward()
        optimizer.step()
    return time.perf_counter() - start


@torch.no_grad()
def predict(model, rows, mode="normal"):
    model.eval()
    out, sums = [], torch.zeros(2, dtype=torch.float64)
    for x in rows.x.split(4096):
        scores, routing = model(x, intervention=mode, return_gate=True)
        out.append(scores)
        sums += (-routing * routing.clamp_min(1e-30).log()).sum((0, 2)).double()
    return torch.cat(out), (sums / len(rows)).tolist()


def quality(y, logits):
    labels = y.numpy().astype("float64")
    pred = logits.numpy().astype("float64")
    answer = {}
    for j, target in enumerate(TARGETS):
        t, z = labels[:, j], pred[:, j]
        mixed = 0 < t.sum() < len(t)
        answer[target] = dict(auc=float(roc_auc_score(t, z)) if mixed else None,
                              ap=float(average_precision_score(t, z)) if mixed else None,
                              logloss=float(np.mean(np.logaddexp(0, z) - t * z)) if len(t) else None,
                              positives=int(t.sum()), n=len(t))
    return answer


def fit(method, seed, epochs, tr, dev=None):
    torch.manual_seed(seed)
    m = MMoE(method)
    opt = torch.optim.Adam(m.parameters(), lr=P["training"]["lr"])
    elapsed, history = 0., []
    for epoch in range(1, epochs + 1):
        elapsed += train_epoch(m, opt, tr, seed, epoch)
        if dev is not None:
            t = time.perf_counter()
            pred, _ = predict(m, dev)
            metrics = quality(dev.y, pred)
            history.append(dict(epoch=epoch, metrics=metrics, fit_s=elapsed,
                                eval_s=time.perf_counter() - t))
    summary = dict(method=method, seed=seed, history=history, fit_s=elapsed,
                   epochs=epochs, updates=epochs * math.ceil(len(tr) / BATCH),
                   examples=epochs * len(tr), cost=cost(method))
    return m.eval(), summary


def choose(records, tr):
    p = tr.y.double().mean(0).numpy()
    entropy = -p * np.log(p) - (1-p) * np.log(1-p)
    def loss(method, ep):
        terms = [r["history"][ep-1]["metrics"][k]["logloss"] / entropy[j]
                 for r in records if r["method"] == method for j,k in enumerate(TARGETS)]
        return float(np.mean(terms))
    return {m: min(P["development"]["epochs"], key=lambda e: (loss(m,e), e))
            for m in METHODS}


def fingerprint():
    paths = ["PROTOCOL.json", "source/inputs.py", "source/events.py", "source/model.py",
             "source/run.py"]
    return {s: sha(ROOT / s) for s in paths}


def development():
    if FREEZE.exists():
        raise ValueError("frozen development evidence is read-only")
    tr, dv = events.early()
    status = dict(experiment_id="MA-1070", env=environment(), audit_opened=False,
                  train=tr.summary(), dev=dv.summary(), fingerprints=fingerprint(),
                  train_file_hash=FILES["early"][2], records=[])
    print("development", status["train"], status["dev"], flush=True)
    for seed in P["development"]["seeds"]:
        for method in METHODS:
            m, record = fit(method, seed, max(P["development"]["epochs"]), tr, dv)
            blob = payload(m)
            rebuilt = restore(blob)
            with torch.no_grad():
                assert torch.equal(m(dv.x[:2048]), rebuilt(dv.x[:2048]))
            record.update(payload_bytes=len(blob), payload_sha256=hashlib.sha256(blob).hexdigest())
            status["records"].append(record)
            save(DEV, status)
            print(seed, method, round(record["fit_s"], 2), "s", flush=True)
    status["selection"] = choose(status["records"], tr)
    save(DEV, status)
    print("selection", status["selection"], flush=True)


def freeze():
    dev = json.loads(DEV.read_text())
    assert dev["fingerprints"] == fingerprint() and not dev["audit_opened"]
    assert {(r["seed"],r["method"]) for r in dev["records"]} == {
        (s,m) for s in P["development"]["seeds"] for m in METHODS}
    epoch = dev["selection"]["native"]
    native = [r["history"][epoch-1]["metrics"] for r in dev["records"]
              if r["method"] == "native"]
    assert all(np.mean([r[k]["auc"] for r in native]) > .55 for k in TARGETS)
    if FREEZE.exists() or AUDIT.exists():
        raise ValueError("existing freeze or audit")
    save(FREEZE, dict(experiment_id="MA-1070", selection=dev["selection"], late_opened=False,
                      fresh_seeds=P["fresh"]["seeds"], hashes={**fingerprint(),
                      "runs/development.json":sha(DEV)}, env=environment(),
                      source_commit=subprocess.check_output(["git", "rev-parse","HEAD"],text=True).strip()))


def check_freeze():
    freeze_spec = json.loads(FREEZE.read_text())
    if freeze_spec["hashes"] != {**fingerprint(), "runs/development.json":sha(DEV)}:
        raise ValueError("frozen evidence mismatch")
    if freeze_spec["selection"] != json.loads(DEV.read_text())["selection"]:
        raise ValueError("selection changed")
    if freeze_spec["fresh_seeds"] != P["fresh"]["seeds"]:
        raise ValueError("seeds changed")
    committed = subprocess.check_output(["git","show","HEAD:experiments/mirror_applications/"
                                         "ma-1070-mmoe-task-view/FRESH_FREEZE.json"])
    assert committed == FREEZE.read_bytes()
    return freeze_spec


@torch.inference_mode()
def timed(model, x):
    assert len(x) == 1024
    for _ in range(7):
        model(x)
    seconds = []
    for _ in range(50):
        t = time.perf_counter()
        model(x)
        seconds.append(time.perf_counter() - t)
    return dict(batch=len(x), repeats=len(seconds), qps=float(len(x) / np.mean(seconds)),
                p50_ms=float(1000 * np.median(seconds)), p95_ms=float(1000 * np.quantile(seconds,.95)))


def conflict(model, tr):
    if model.method == "private":
        return None
    values = []
    for x, y in zip(tr.x[:16*BATCH].split(BATCH), tr.y[:16*BATCH].split(BATCH)):
        losses = F.binary_cross_entropy_with_logits(model(x), y, reduction="none").mean(0)
        gs = [torch.autograd.grad(l, model.experts.weight, retain_graph=(j == 0))[0]
              for j, l in enumerate(losses)]
        values.append(F.cosine_similarity(gs[0].flatten(), gs[1].flatten(), dim=0).item())
    return dict(mean_cosine=float(np.mean(values)), negatives=sum(v < 0 for v in values),
                batches=len(values))


def measure(model, record, tr, test, repeated, savedir):
    blob = payload(model)
    stem = f"{record['seed']}_{record['method']}"
    (savedir / (stem + ".bin")).write_bytes(blob)
    replay = restore((savedir / (stem + ".bin")).read_bytes())
    t = time.perf_counter()
    logits, entropy = predict(replay, test)
    eval_s = time.perf_counter() - t
    raw, _ = predict(model, test)
    assert torch.equal(logits, raw)
    np.save(savedir / (stem + ".npy"), logits.numpy(), allow_pickle=False)
    record.update(metrics=quality(test.y,logits), bytes=len(blob),
                  sha256=hashlib.sha256(blob).hexdigest(),
                  logit_sha256=sha(savedir / (stem + ".npy")),
                  eval_s=eval_s, latency=timed(replay, test.x[:1024]),
                  gate_entropy=entropy, conflict=conflict(replay, tr),
                  max_replay_error=float((logits-raw).abs().max()),
                  slices={key:quality(test.y[mask],logits[mask])
                          for key,mask in [("repeated",repeated),("new_pair",~repeated)]})
    if record["method"] == "mirror":
        record["interventions"] = {}
        for mode in ("zero", "swap"):
            alt, _ = predict(replay, test, mode)
            record["interventions"][mode] = dict(metrics=quality(test.y,alt),
                mean_abs_probability_change=(logits.sigmoid()-alt.sigmoid()).abs().mean(0).tolist())
    return record


def assess(records):
    rows = []
    for seed in P["fresh"]["seeds"]:
        by = {r["method"]:r for r in records if r["seed"] == seed}
        a, n, pr = (by[name] for name in ["mirror","native","private"])
        per_task = {}
        gates = {}
        for k in TARGETS:
            candidate = a["metrics"][k]
            control = max((r for r in by.values() if r["method"] not in ("mirror","private")),
                          key=lambda r:r["metrics"][k]["auc"])
            gain = candidate["auc"] - control["metrics"][k]["auc"]
            loss = candidate["logloss"] - n["metrics"][k]["logloss"]
            private_gap = candidate["auc"] - pr["metrics"][k]["auc"]
            causal = candidate["auc"] - a["interventions"]["zero"]["metrics"][k]["auc"]
            per_task[k] = dict(best=control["method"],auc_gain=gain,loss_delta=loss,
                               private_auc_gap=private_gap,zero_auc_gain=causal)
            gates.update({k+"_gain":gain >= .002,k+"_loss":loss <= .002,
                          k+"_private":private_gap >= -.005,k+"_zero":causal > 0})
        qps = a["latency"]["qps"] / n["latency"]["qps"]
        gates.update(native_bytes=a["bytes"] <= 1.05*n["bytes"],
                     private_bytes=a["bytes"] <= .8*pr["bytes"],throughput=qps >= .8)
        rows.append(dict(seed=seed,by_task=per_task,qps_ratio=qps,gates=gates))
    return {"seeds":rows,"decision":"PROMISING" if all(all(r["gates"].values()) for r in rows)
            else "FAIL"}


def audit(savedir):
    frozen = check_freeze()
    if AUDIT.exists():
        raise ValueError("existing fresh records, use verify.py for replay")
    savedir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if savedir.resolve().is_relative_to(ROOT.parents[2]):
        raise ValueError("artifacts must stay outside Git")
    tr, dv = events.early()
    test = events.encode(events.partition(events.sampled("late"),"audit"))
    assert tr.time.max() < dv.time.min() and dv.time.max() < test.time.min()
    repeated = torch.from_numpy(np.isin(test.pairs, tr.pairs))
    out = dict(experiment_id="MA-1070", env=environment(), freeze_sha256=sha(FREEZE),
               audit_file_sha256=FILES["late"][2], train=tr.summary(),dev=dv.summary(),
               audit=test.summary(), audit_opened=True, records=[])
    for j, seed in enumerate(frozen["fresh_seeds"]):
        for method in METHODS[j:]+METHODS[:j]:
            m, record = fit(method,seed,frozen["selection"][method],tr)
            out["records"].append(measure(m,record,tr,test,repeated,savedir))
            save(AUDIT,out)
            print(seed, method, "completed", flush=True)
    out["assessment"] = assess(out["records"])
    save(AUDIT,out)
    print(out["assessment"]["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev","freeze","audit"])
    parser.add_argument("--artifacts", type=Path, default=Path("/tmp/ma1070-artifacts"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.phase == "dev":
        development()
    elif args.phase == "freeze":
        freeze()
    else:
        audit(args.artifacts)
