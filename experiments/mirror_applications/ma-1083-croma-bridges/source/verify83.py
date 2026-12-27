"""Independent prediction, paired uncertainty and deployed parameter checks."""

import argparse
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from audit83 import csv_data, outcome, payloads, tensor_sha
from bridge83 import install, layer, verify_native, weight
from data83 import assemble, distance, perturb
from io83 import (
    CONDS,
    LOCK,
    LOG,
    OPEN,
    ROOT,
    TAGS,
    WORK,
    allowed,
    digest,
    git,
    load,
    read,
    save,
    verify_lock,
    write,
)
from train83 import encode, fit, fused


def stripped(doc):
    if isinstance(doc, dict):
        return {k: stripped(v) for k, v in doc.items() if k not in ("seconds", "wall")}
    return doc


def independent_cm(y, p):
    z = p.reshape(-1, 8, 8).repeat_interleave(8, 1).repeat_interleave(8, 2)
    return torch.stack(
        [
            torch.bincount((2 * a[b] + x[b].long()), minlength=4).reshape(2, 2)
            for a, x, b in zip(y, z, y >= 0, strict=True)
        ]
    )


def alternative(f, h):
    x = f.double() - h["mean"].double()
    return x @ h["w"].double() >= (
        h["threshold"].double() - h["bias"].double()
    ) * x.norm(dim=-1).clamp_min(1e-12)


def miou(x):
    a, b, c, d = x.reshape(-1, 4).T
    return 0.5 * (a / np.maximum(1, a + b + c) + d / np.maximum(1, b + c + d))


def intervals(cm, events, ci):
    e = np.asarray(events)
    rng = np.random.default_rng(108310)
    w = np.zeros((2000, len(events)), dtype=np.int64)
    for group in sorted(set(events)):
        i = np.flatnonzero(e == group)
        w[:, i] = rng.multinomial(len(i), np.ones(len(i)) / len(i), size=2000)
    scores = {k: miou(w @ x[0].numpy().reshape(len(e), 4)) for k, x in cm.items()}
    for key, rec in ci.items():
        a, b = ("private", "rank60") if key == "private_minus_rank60" else ("view", key)
        np.testing.assert_allclose(
            np.percentile(scores[a] - scores[b], [2.5, 97.5]),
            rec["ci"],
            atol=1e-12,
            rtol=0,
        )
        for event, d in rec["omit"].items():
            vals = [miou(cm[m][0].numpy()[e != event].sum(0))[0] for m in [a, b]]
            assert abs(vals[0] - vals[1] - d) < 1e-12


def ranks(st):
    x, y = [st[k].double().numpy() for k in ("sar", "opt")]
    s = x @ y.T / np.outer(np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1))
    return [((v > v.diagonal()[:, None]).sum(1) + 1).tolist() for v in (s, s.T)]


def check_clocks(t):
    for k, n in [("bridge", 41), ("joint", 31), ("full", 9)]:
        for tag in TAGS:
            d = t[k][tag]
            v = d["ns"]
            assert len(v) == n and min(v) > 0
            assert d["ms"] == statistics.median(v) / 1e6
            assert d["images_s"] == 4e9 / statistics.median(v)
            assert abs(d["p95"] - np.percentile(v, 95) / 1e6) < 1e-8


@torch.inference_mode()
def verify(record, rebuild):
    verify_lock()
    allowed("test")
    lock = read(OPEN)["commit"]
    assert git("show", lock + ":./FREEZE.json") == LOCK.read_text().strip()
    assert not git(
        "ls-tree", lock, "--", "runs/OPENED.json", "runs/TEST.json", "runs/AUDIT.json"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Ran 15 tests" in result.stderr
    doc = read(LOG / "FIT.json")
    initial = read(ROOT / "incident/runs/FIT.json")
    assert initial["banks"] == doc["banks"] and initial["common"] == doc["common"]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        rerun = fit(WORK if rebuild else Path(tmp))
        assert stripped(rerun) == stripped(doc)
    print("reproduced all training", flush=True)
    net, cal, banks, heads = payloads(doc)
    restored = {}
    for k, r in initial["records"].items():
        f = WORK.parent / "work-1083" / r["head"]["file"]
        if not f.exists():
            from train83 import solve

            raw, _ = assemble("train")
            a, b = perturb(raw, doc["media"]["train"]["events"], "clean")
            install(
                net,
                banks["view" if k == "transpose" else k],
                "view" if k == "transpose" else k,
            )
            feat = fused(net, encode(net, a, b, cal))
            legacy = solve(feat, raw["y"], initial["selection"]["reg"])
            legacy["threshold"] = torch.tensor(initial["selection"]["threshold"])
            f.parent.mkdir(exist_ok=True)
            assert save(f, legacy, {"op": "center_l2_ridge_ge"}) == r["head"]
        restored[k] = load(r["head"], f.parent)[0]
    reports = {}
    for panel in ("confirm", "test"):
        reports[panel] = verify_panel(
            panel, doc, net, cal, banks, heads, rebuild, restored
        )
    decision = reports["confirm"]["decision"]
    result = {
        "experiment_id": "MA-1083",
        "decision": decision["decision"],
        "verification_passed": True,
        "tests": {"passed": 15, "failed": 0},
        "freeze": lock,
        "rows": 54,
        "panels": reports,
        "site_confusions": sum(p["sites"] for p in reports.values()),
        "connector_max": max(p["error"] for p in reports.values()),
        "training_rebuilt": True,
        "all_features_recomputed": True,
        "fp64_combined_prediction_hashes": 108,
        "incident_replayed": True,
        "retrieval_rank_lists": 24,
        "paired_intervals": 18,
        "hashes": {
            str(f.relative_to(ROOT)): digest(f)
            for f in [
                LOCK,
                ROOT / "RESULTS_CORE.csv",
                ROOT / "REPLAY.csv",
                *LOG.rglob("*.json"),
            ]
        },
    }
    if record:
        write(ROOT / "VERIFICATION.json", result)
    else:
        assert result == read(ROOT / "VERIFICATION.json")
    print("verified", decision["decision"], result["site_confusions"], flush=True)


def verify_panel(panel, doc, net, cal, banks, heads, rebuild, legacy):
    log = LOG if panel == "confirm" else LOG / "replay"
    target = ROOT / "RESULTS_CORE.csv" if panel == "confirm" else ROOT / "REPLAY.csv"
    raw, media = assemble("test", panel)
    test = read(log / "TEST.json")
    assert media == test["media"]
    gaps = {
        s: distance(media["centers"], v["centers"]) for s, v in doc["media"].items()
    }
    assert gaps == test["distances"]
    install(net, banks["native"], "native")
    a, b = perturb(raw, media["events"], "clean")
    assert verify_native(net, cal, a[:2], b[:2]) == test["parity"]
    trace = read(log / "AUDIT.json")
    archived = read(log / "CONFUSIONS.json")
    cm = {}
    total = 0
    largest = 0
    for cond in CONDS:
        a, b = perturb(raw, media["events"], cond)
        st = encode(net, a, b, cal)
        info = trace["traces"][cond]
        if not rebuild:
            cached, _ = load(info["file"])
            assert all(torch.equal(z, cached[key]) for key, z in st.items())
        rc = trace["retrieval"][cond]
        for s, rank in zip(["sar", "opt"], ranks(st), strict=True):
            assert rank == rc[s + "_ranks"]
            for k in (1, 5):
                assert sum(i <= k for i in rank) / len(rank) == rc[s + "_r" + str(k)]
        cm[cond] = {}
        data = {}
        for k in TAGS:
            install(net, banks[k], k)
            z = fused(net, st)
            data[k] = z
            if panel == "test":
                old = read(ROOT / "incident/runs/AUDIT.json")["traces"][cond][
                    "records"
                ][k]
                assert old["features"] == tensor_sha(z)
                wrong = []
                for label in [k, "native"]:
                    h = legacy[label]
                    bad = (
                        torch.nn.functional.normalize(z - h["mean"], dim=1) @ h["w"]
                        + h["bias"]
                        >= h["threshold"]
                    )
                    wrong.append(bad)
                assert tensor_sha(torch.stack(wrong)) == old["pred"]
                if cond == "clean" and k == "native":
                    assert (
                        sum(int((p != alternative(z, legacy[k])).sum()) for p in wrong)
                        == 1144
                    )
            assert tensor_sha(z) == info["records"][k]["features"]
            preds = torch.stack([alternative(z, heads[tag]) for tag in [k, "native"]])
            assert tensor_sha(preds) == info["records"][k]["pred"]
            v = torch.stack([independent_cm(raw["y"], p) for p in preds])
            assert v.tolist() == archived[cond][k]
            cm[cond][k] = v
            total += v.shape[0] * len(a)
            if cond == "clean":
                for j, (_, cross, _) in enumerate(net.cross_encoder.layers):
                    d = layer(banks[k], j)
                    for i, op in enumerate([cross.to_q, cross.to_k]):
                        t = st["x" if i == 0 else "y"][:2]
                        error = (op(t) - t @ weight(d, i, k).T).abs().max().item()
                        largest = max(largest, error)
                        assert error < 2e-4
        if rebuild:
            assert (
                save(WORK / info["file"]["file"], {**data, **st}, {"condition": cond})
                == info["file"]
            )
        print("replayed", cond, flush=True)
    t = read(log / "TIMING.json")
    check_clocks(t)
    rows, ci, decision = outcome(cm, media, doc, trace["retrieval"], t, gaps)
    assert trace["ci"] == ci and decision == trace["decision"]
    intervals(cm["clean"], media["events"], ci)
    assert csv_data(rows) == (target).read_text()
    return {"decision": decision, "sites": total, "error": largest, "rows": len(rows)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    verify(a.record, a.rebuild)
