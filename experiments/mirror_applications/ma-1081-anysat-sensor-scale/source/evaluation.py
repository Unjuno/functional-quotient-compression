"""Aggregate within paired geography, cell and seed. No pooling across tasks."""

import csv
import io
from time import perf_counter

import numpy as np
import torch
from clockwork import calculations
from contract import (
    ALL,
    HOME,
    LOG,
    SEEDS,
    TRAIN,
    VIEWS,
    WORK,
    D,
    check,
    read,
    require_open,
    write,
)
from encode import cached, cells
from heads import ALT, restore_head
from sampling import truth
from score import facts, predict, summarize


def panel(s, r):
    return (
        ("KNOWN" if r in D["known"] else "GSD")
        if s in TRAIN
        else ("SENSOR" if r in D["known"] else "BOTH")
    )


GROUPS = ["KNOWN", "GSD", "SENSOR", "BOTH"]
SIMPLE = ["native", "gate", "rank1", "scalar", "common", "spatial"]
STRONG = ["private", "interpolate", "free"]
INTERVENTIONS = ["zero", "swap", "fixed"]


def latency(times, k, s, r):
    b = times["sensors"][s]
    head = b["head"].get(str(r), {}).get(k, {})
    full = b["full"][k] if r == 4 else {}
    return {
        f"{name}_{stat}": row.get(stat, "")
        for name, row in [("head", head), ("batch", full)]
        for stat in ["ms", "p95", "images_s"]
    }


@torch.inference_mode()
def score(times):
    require_open()
    y, tiles = truth("test")
    regions = read(LOG / "DATA_TEST.json")["facts"]["areas"]
    fit = read(LOG / "FIT.json")
    encoder = read(LOG / "BACKBONE.json")["reduced"]
    check(WORK / encoder["file"], encoder["sha256"], encoder["bytes"])
    data = []
    cm = np.empty((len(VIEWS), len(SEEDS), len(cells("test")), len(y), 5, 5), dtype=np.int64)
    for j, (s, r) in enumerate(cells("test")):
        features = cached("test", s, r)
        for h, seed in enumerate(SEEDS):
            fitted = fit["final"][str(seed)]
            for i, k in enumerate(VIEWS):
                obj = fitted["artifacts"][k]
                model, policy = restore_head(obj)
                assert policy == k
                stored, digest = predict(model, k, s, r, features, y)
                cm[i, h, j] = stored
                metrics = facts(stored.sum(0))
                training = fitted["training"][ALT.get(k, k)]
                data.append(
                    dict(
                        experiment_id="MA-1081",
                        sensor=s,
                        ratio=r,
                        gsd_m=r * D["sensors"][s]["nominal_m"],
                        group=panel(s, r),
                        method=k,
                        seed=seed,
                        miou=metrics["miou"],
                        macro_f1=metrics["macro_f1"],
                        valid_pixels=metrics["support"],
                        **{f"iou_{i}": num for i, num in enumerate(metrics["iou"])},
                        **{
                            region: facts(stored[tiles.numpy() == t].sum(0))["miou"]
                            for t, region in enumerate(regions)
                        },
                        head_bytes=obj["bytes"],
                        encoder_bytes=encoder["bytes"],
                        total_bytes=obj["bytes"] + encoder["bytes"],
                        train_images=training["images"],
                        train_steps=training["steps"],
                        train_valid_tokens=training["valid_token_exposures"],
                        train_seconds=training["optimization_s"],
                        **calculations(s, k, r),
                        **latency(times, k, s, r),
                        prediction_sha256=digest,
                        head_sha256=obj["sha256"],
                    )
                )
    assert len(data) == 468
    return data, cm, tiles.numpy()


def bootstrap(areas):
    gen = np.random.default_rng(1081030)
    draws = np.concatenate(
        [gen.choice(np.flatnonzero(areas == i), (2000, 32), replace=True) for i in (0, 1)], axis=1
    )
    weights = (np.arange(64) == draws[:, :, None]).sum(1)
    assert np.all(weights.sum(1) == 64)
    return weights


def metrics(cm, areas):
    # Batch all confusion sums on independent, uncoarsened site weights.
    records = {}
    weights = bootstrap(areas)
    for group in GROUPS:
        index = [j for j, cell in enumerate(cells("test")) if panel(*cell) == group]
        scores = {}
        by_seed = {}
        macro = {}
        dist = {}
        for i, method in enumerate(VIEWS):
            obs = cm[i][:, index]
            m, f, _ = summarize(obs.sum(-3))
            scores[method] = float(m.mean())
            by_seed[method] = m.mean(1).tolist()
            macro[method] = float(f.mean())
            # integer confusion sums. Slice to limit peak memory.
            resampled = (weights @ obs.reshape(len(SEEDS), len(index), 64, 25)).reshape(
                len(SEEDS), len(index), 2000, 5, 5
            )
            dist[method] = summarize(resampled)[0].mean((0, 1))
        contrasts = {}
        for name in VIEWS:
            if name == "view":
                continue
            contrast = dist["view"] - dist[name]
            contrasts[name] = {
                "delta": scores["view"] - scores[name],
                "ci": np.quantile(contrast, [0.025, 0.975]).tolist(),
            }
        records[group] = {
            "scores": scores,
            "macro_f1": macro,
            "by_seed": by_seed,
            "simple": max(SIMPLE, key=scores.get),
            "strong": max(STRONG, key=scores.get),
            "view_minus": contrasts,
        }
    return records


def judge(stats, by_site, rows):
    support = (
        len(by_site["ids"]) == 64
        and by_site["counts"] == [32, 32]
        and sum(by_site["class_counts"]) >= 10000
        and sum(i > 0 for i in by_site["class_counts"]) >= 4
        and stats["KNOWN"]["scores"]["native"] >= 0.28
        and stats["GSD"]["scores"]["native"] >= 0.22
    )
    eligible = {
        "KNOWN": support,
        "GSD": support,
        **{g: support and stats[g]["scores"]["native"] >= 0.15 for g in ["SENSOR", "BOTH"]},
    }
    checks, intervals = {}, {}
    for g in GROUPS:
        table = stats[g]
        v = table["scores"]["view"]
        tests = {}
        if g in ["GSD", "BOTH"]:
            tests["simple"] = v - table["scores"][table["simple"]] >= 0.005
            tests["strong"] = v - table["scores"][table["strong"]] >= -0.01
            tests["uses_coordinates"] = all(
                table["view_minus"][t]["delta"] >= 0.002 for t in INTERVENTIONS
            )
            intervals[g] = all(table["view_minus"][t]["ci"][0] > 0 for t in SIMPLE)
        else:
            tests["preservation"] = table["view_minus"]["native"]["delta"] >= -0.01
        checks[g] = tests
    sizes = {}
    for t in VIEWS:
        values = {(r["head_bytes"], r["total_bytes"]) for r in rows if r["method"] == t}
        assert len(values) == 1
        sizes[t] = values.pop()
    storage = {
        "saves_private_head": sizes["view"][0] <= 0.55 * sizes["private"][0],
        "gate_budget": sizes["view"][0] <= 1.05 * sizes["gate"][0],
        "saves_total": sizes["view"][1] < sizes["private"][1],
    }
    runtime = {}
    for s in ALL:
        b = {r["method"]: r for r in rows if r["sensor"] == s and r["ratio"] == 4}
        runtime[s] = {
            "batch": b["view"]["batch_ms"] <= 1.15 * b["native"]["batch_ms"],
            "head": b["view"]["head_ms"] <= 1.5 * b["common"]["head_ms"],
        }
    failed = not all(storage.values()) or any(
        eligible[g] and not all(checks[g].values()) for g in GROUPS
    )
    if not support:
        result = "NOT ESTABLISHED"
    elif failed:
        result = "FAIL"
    elif not all(eligible.values()):
        result = "NOT ESTABLISHED"
    elif not all(intervals.values()) or not all(all(v.values()) for v in runtime.values()):
        result = "PROMISING"
    else:
        result = "PASS"
    return {
        "decision": result,
        "eligible": eligible,
        "points": checks,
        "storage": storage,
        "uncertainty": intervals,
        "timing": runtime,
    }


def as_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def finish(times):
    from contract import atomic, digest

    t = perf_counter()
    rows, cm, geo = score(times)
    # Aggregate sufficient statistics only. A single cell contains at most 576 pixels.
    assert 0 <= cm.min() <= cm.max() <= 576
    path = LOG / "SITES.npz"
    content = io.BytesIO()
    np.savez_compressed(
        content,
        counts=cm.astype("<u2"),
        areas=geo.astype(np.uint8),
        methods=VIEWS,
        seeds=SEEDS,
        sensor=[s for s, _ in cells("test")],
        ratio=[r for _, r in cells("test")],
        site=read(LOG / "DATA_TEST.json")["facts"]["ids"],
        layout="method,seed,cell,site,true,prediction",
    )
    atomic(path, content.getvalue())
    record = {"file": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}
    stat = metrics(cm, geo)
    dec = judge(stat, read(LOG / "DATA_TEST.json")["facts"], rows)
    (HOME / "RESULTS_CORE.csv").write_text(as_csv(rows))
    write(LOG / "METRICS.json", stat)
    write(LOG / "DECISION.json", dec)
    write(LOG / "SCORE.json", {"site_file": record, "wall_s": perf_counter() - t})
    print(dec, flush=True)
    for g, v in stat.items():
        print(g, {k: round(x, 5) for k, x in v["scores"].items()}, flush=True)
